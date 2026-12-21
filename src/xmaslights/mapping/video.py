"""Reading video files frame by frame, with real timestamps and a sensible working size."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["VideoInfo", "probe", "read_frames", "read_frame", "shrink"]


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frames: int

    @property
    def seconds(self) -> float:
        return self.frames / self.fps if self.fps > 0 else 0.0


def _open(path):
    import cv2

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"no such video: {p}")
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {p} as a video (unsupported format?)")
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)  # honour the phone's portrait/landscape flag
    return cap


def probe(path) -> VideoInfo:
    import cv2

    cap = _open(path)
    try:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"{path} has no readable frames")
        h, w = frame.shape[:2]
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return VideoInfo(str(path), w, h, fps if 1.0 <= fps <= 1000.0 else 30.0, count)
    finally:
        cap.release()


def shrink(frame: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Downscale so the longer side is at most max_side.  Returns (image, scale) with small = full * scale."""
    import cv2

    h, w = frame.shape[:2]
    scale = min(1.0, float(max_side) / max(h, w))
    if scale >= 1.0:
        return frame, 1.0
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA), size[0] / w


def read_frames(path, max_side: int = 1600):
    """Yield (index, time_s, frame_bgr, scale) for every frame, shrunk to the working size.

    Times come from the file's own timestamps when they look sane (phones often
    record at a variable frame rate), otherwise from the nominal frame rate.
    """
    import cv2

    cap = _open(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = fps if 1.0 <= fps <= 1000.0 else 30.0
    try:
        index = 0
        last_t = -1.0
        use_stamps = True
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
            if use_stamps and (t <= last_t or (index > 3 and t == 0.0)):
                use_stamps = False  # timestamps are missing or going backwards: fall back to counting frames
            if not use_stamps:
                t = index / fps
            last_t = t
            small, scale = shrink(frame, max_side)
            yield index, t, small, scale
            index += 1
    finally:
        cap.release()


def read_frame(path, index: int) -> np.ndarray | None:
    """One full-resolution frame by number (reads from the start: reliable with every codec)."""

    cap = _open(path)
    try:
        frame = None
        for _ in range(index + 1):
            ok, frame = cap.read()
            if not ok:
                return None
        return frame
    finally:
        cap.release()
