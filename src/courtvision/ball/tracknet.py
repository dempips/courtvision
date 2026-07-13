"""TrackNet 3-frame temporal heatmap model wrapper."""

from __future__ import annotations

import logging
from collections import deque

import cv2
import numpy as np
import numpy.typing as npt

from courtvision.ball.heatmap import decode_model_output
from courtvision.ball.tracknet_arch import BallTrackerNet
from courtvision.config import CourtVisionConfig, resolve_weights_path
from courtvision.device import resolve_device
from courtvision.models import BallObservation, Point2D

logger = logging.getLogger(__name__)


class TrackNetModel:
    """3-frame temporal ball tracking model wrapper."""

    def __init__(self, config: CourtVisionConfig) -> None:
        self.config = config
        self.device = resolve_device()
        self._frame_buffer: deque[npt.NDArray[np.uint8]] = deque(maxlen=3)
        self._model: BallTrackerNet | None = None
        self._available = False
        self._prev_pos: Point2D | None = None
        self._try_load()

    def _try_load(self) -> None:
        weights_path = resolve_weights_path(self.config.models.ball_tracknet.weights)
        if not weights_path.exists():
            logger.warning(
                "TrackNet weights missing at %s — ball tracking uses motion heuristic. %s",
                weights_path,
                "Run: make download-models",
            )
            return
        try:
            import torch

            model = BallTrackerNet()
            state = torch.load(str(weights_path), map_location=self.device, weights_only=True)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()
            self._model = model
            self._available = True
            logger.info("Loaded TrackNet weights from %s", weights_path)
        except Exception as exc:
            logger.warning("Failed to load TrackNet: %s", exc)

    @property
    def is_available(self) -> bool:
        return self._available

    def predict(
        self,
        frame: npt.NDArray[np.uint8],
        frame_index: int,
    ) -> BallObservation:
        self._frame_buffer.append(frame.copy())
        conf_threshold = self.config.models.ball_tracknet.confidence

        if self._available and self._model is not None and len(self._frame_buffer) == 3:
            pos, conf = self._infer_model()
            if conf >= conf_threshold and pos is not None:
                if self._prev_pos is not None:
                    jump = float(np.hypot(pos.x - self._prev_pos.x, pos.y - self._prev_pos.y))
                    if jump > 120:
                        conf *= 0.3
                if conf >= conf_threshold:
                    display = self._apply_display_lead(pos)
                    self._prev_pos = pos
                    return BallObservation(
                        frame_index=frame_index,
                        pixel_position=display,
                        court_position=None,
                        confidence=conf,
                    )

        pos, conf = self._motion_heuristic(frame)
        if pos is not None and conf >= conf_threshold:
            self._prev_pos = pos
        return BallObservation(
            frame_index=frame_index,
            pixel_position=pos if conf >= conf_threshold else None,
            court_position=None,
            confidence=conf,
        )

    def _infer_model(self) -> tuple[Point2D | None, float]:
        import torch

        assert self._model is not None
        iw, ih = self.config.models.ball_tracknet.input_size
        frames = list(self._frame_buffer)
        src_h, src_w = frames[-1].shape[:2]
        # Training order: current, previous, pre-previous (yastrebksv/TrackNet).
        ordered = [frames[-1], frames[-2], frames[-3]]
        resized = [cv2.resize(f, (iw, ih)) for f in ordered]
        stacked = np.concatenate(resized, axis=2).astype(np.float32) / 255.0
        tensor = torch.from_numpy(np.rollaxis(stacked, 2, 0)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out = self._model(tensor.float())
            output = out.argmax(dim=1).detach().cpu().numpy()[0]

        x, y, conf = decode_model_output(
            output,
            input_width=iw,
            input_height=ih,
            scale_x=src_w / iw,
            scale_y=src_h / ih,
        )
        if x is None or y is None:
            return None, conf
        return Point2D(x=x, y=y), conf

    def _apply_display_lead(self, pos: Point2D) -> Point2D:
        lead = self.config.ball.display_lead
        if lead <= 0 or self._prev_pos is None:
            return pos
        vx = pos.x - self._prev_pos.x
        vy = pos.y - self._prev_pos.y
        if float(np.hypot(vx, vy)) < 2.0:
            return pos
        return Point2D(x=pos.x + vx * lead, y=pos.y + vy * lead)

    def _motion_heuristic(
        self,
        frame: npt.NDArray[np.uint8],
    ) -> tuple[Point2D | None, float]:
        """Detect small fast-moving blobs as ball candidates."""
        if len(self._frame_buffer) < 2:
            return None, 0.0

        prev = self._frame_buffer[-2]
        diff = cv2.absdiff(frame, prev)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: Point2D | None = None
        best_score = 0.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 5 or area > 500:
                continue
            m = cv2.moments(cnt)
            if m["m00"] == 0:
                continue
            cx = m["m10"] / m["m00"]
            cy = m["m01"] / m["m00"]
            score = min(1.0, area / 100.0)
            if score > best_score:
                best_score = score
                best = Point2D(x=float(cx), y=float(cy))

        return best, best_score * 0.5