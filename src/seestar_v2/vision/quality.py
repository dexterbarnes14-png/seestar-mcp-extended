"""C++-accelerated OpenCV frame quality & parallel batch scoring (with NumPy fallback)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None


def score_frame(frame: np.ndarray, *, min_brightness: float = 12.0, cloud_mean_max: float = 195.0) -> dict[str, Any]:
    """Score a single BGR or grayscale frame quickly using OpenCV C++ Laplacian (NumPy fallback)."""
    if frame is None or frame.size == 0:
        return {"keep": False, "reason": "empty_frame", "sharpness": 0.0, "mean_luma": 0.0}

    if _cv2 is not None:
        if frame.ndim == 2:
            gray = frame
        elif frame.ndim == 3 and frame.shape[2] == 4:
            gray = _cv2.cvtColor(frame, _cv2.COLOR_BGRA2GRAY)
        else:
            gray = _cv2.cvtColor(frame, _cv2.COLOR_BGR2GRAY)
        mean_luma = float(_cv2.mean(gray)[0])
        if mean_luma < min_brightness:
            return {"keep": False, "reason": "too_dark", "sharpness": 0.0, "mean_luma": round(mean_luma, 2)}
        if mean_luma > cloud_mean_max:
            return {"keep": False, "reason": "bright_cloud_washout", "sharpness": 0.0, "mean_luma": round(mean_luma, 2)}
        lap = _cv2.Laplacian(gray, _cv2.CV_32F)
        _, std = _cv2.meanStdDev(lap)
        sharpness = float(std[0][0] ** 2)
        return {"keep": True, "reason": "ok", "sharpness": round(sharpness, 2), "mean_luma": round(mean_luma, 2)}

    gray = frame if frame.ndim == 2 else (0.114 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.299 * frame[:, :, 2])
    mean_luma = float(np.mean(gray))
    if mean_luma < min_brightness:
        return {"keep": False, "reason": "too_dark", "sharpness": 0.0, "mean_luma": round(mean_luma, 2)}
    if mean_luma > cloud_mean_max:
        return {"keep": False, "reason": "bright_cloud_washout", "sharpness": 0.0, "mean_luma": round(mean_luma, 2)}
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    sharpness = float(np.var(gx) + np.var(gy))
    return {"keep": True, "reason": "ok", "sharpness": round(sharpness, 2), "mean_luma": round(mean_luma, 2)}


def batch_score_frames(frames: list[np.ndarray], *, max_workers: int = 4) -> list[dict[str, Any]]:
    """Score many frames in parallel across CPU cores."""
    if not frames:
        return []
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(frames)))) as ex:
        return list(ex.map(score_frame, frames))
