"""TrackNet heatmap post-processing utilities."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt


def decode_heatmap(
    feature_map: npt.NDArray[np.floating],
    input_width: int = 640,
    input_height: int = 360,
    scale: float = 2.0,
) -> tuple[float | None, float | None, float]:
    """Convert model output logits/indices to ball pixel coordinates in source frame space."""
    flat = np.asarray(feature_map).reshape(-1)
    if flat.size == input_width * input_height:
        hm = flat.reshape((input_height, input_width))
    else:
        hm = flat.reshape((input_height, input_width))

    hm = hm * 255.0
    hm = hm.astype(np.uint8)
    _, heatmap = cv2.threshold(hm, 127, 255, cv2.THRESH_BINARY)
    circles = cv2.HoughCircles(
        heatmap,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=1,
        param1=50,
        param2=2,
        minRadius=2,
        maxRadius=7,
    )
    peak_conf = float(hm.max()) / 255.0 if hm.size else 0.0
    if circles is None or len(circles) != 1:
        return None, None, peak_conf

    x = float(circles[0][0][0] * scale)
    y = float(circles[0][0][1] * scale)
    return x, y, peak_conf


def decode_model_output(
    output: npt.NDArray[np.integer | np.floating],
    input_width: int = 640,
    input_height: int = 360,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> tuple[float | None, float | None, float]:
    """Decode argmax class index output from TrackNet."""
    x, y, conf = decode_heatmap(output, input_width, input_height, scale=1.0)
    if x is None or y is None:
        return None, None, conf
    return x * scale_x, y * scale_y, conf