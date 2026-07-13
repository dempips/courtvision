"""TrackNet heatmap decode tests."""

from __future__ import annotations

import cv2
import numpy as np

from courtvision.ball.heatmap import decode_heatmap, decode_model_output


def test_decode_heatmap_no_ball() -> None:
    flat = np.zeros(640 * 360, dtype=np.float32)
    x, y, conf = decode_heatmap(flat)
    assert x is None and y is None
    assert conf == 0.0


def test_decode_heatmap_finds_blob() -> None:
    hm = np.zeros((360, 640), dtype=np.float32)
    cv2.circle(hm, (320, 180), 4, 1.0, -1)
    x, y, conf = decode_heatmap(hm.reshape(-1), scale=1.0)
    assert x is not None and y is not None
    assert abs(x - 320) < 20
    assert abs(y - 180) < 20
    assert conf > 0.5


def test_decode_model_output_scales_to_source_resolution() -> None:
    hm = np.zeros((360, 640), dtype=np.float32)
    cv2.circle(hm, (320, 180), 4, 1.0, -1)
    x, y, _ = decode_model_output(hm.reshape(-1), scale_x=1280 / 640, scale_y=720 / 360)
    assert x is not None and y is not None
    assert abs(x - 640) < 30
    assert abs(y - 360) < 30