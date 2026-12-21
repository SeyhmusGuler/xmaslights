"""Rendering a pattern into a fixed set of frames that repeats without a visible join."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..engine import sanitize
from ..layout import Layout
from ..patterns import Pattern

__all__ = ["Baked", "render_loop", "snap_fps", "GIF_FRAME_RATES"]

# A GIF stores frame delays in hundredths of a second, so only these rates exist.
GIF_FRAME_RATES = (50.0, 100 / 3, 25.0, 20.0, 100 / 6, 100 / 7, 12.5, 100 / 9, 10.0)


def snap_fps(fps: float) -> tuple[float, int]:
    """Nearest frame rate a GIF can express.  Returns (fps, delay in hundredths of a second)."""
    delay = int(min(max(round(100.0 / max(fps, 1.0)), 2), 10))
    return 100.0 / delay, delay


@dataclass
class Baked:
    frames: np.ndarray  # (F, N, 3) float32, display colours 0..1 before brightness
    fps: float
    delay_cs: int
    pattern: str
    join: str  # "exact": the pattern itself repeats; "crossfade": the end is blended into the start

    @property
    def seconds(self) -> float:
        return len(self.frames) * self.delay_cs / 100.0


def render_loop(pattern: Pattern, layout: Layout, *, seconds: float | None = None, fps: float = 25.0,
                crossfade: float = 1.5, max_seconds: float = 90.0, warmup: float = 3.0) -> Baked:
    """Render one loop of 'pattern'.

    A pattern that repeats by itself (it declares a period) is rendered for a whole number of periods, so
    the join is exact.  'seconds' then picks how many periods (the nearest whole number, at least one).
    Any other pattern is rendered for 'seconds' (default 20) and its last 'crossfade' seconds are blended
    into its first, which hides the join.
    """
    fps, delay = snap_fps(fps)
    step = delay / 100.0
    n = layout.n
    period = pattern.loop_seconds()
    pattern.setup(layout)

    if period is not None and period <= max_seconds:
        want = period if seconds is None else max(period, round(seconds / period) * period)
        want = min(want, max(period, np.floor(max_seconds / period) * period))
        count = max(2, int(round(want / step)))
        dt = want / count  # stretch time by a hair so the last frame meets the first exactly
        frames = np.empty((count, n, 3), np.float32)
        for k in range(count):
            frames[k] = sanitize(pattern.render(layout, k * dt, dt), n)
        return Baked(frames, fps, delay, pattern.name, "exact")

    want = float(min(seconds if seconds is not None else 20.0, max_seconds))
    count = max(2, int(round(want / step)))
    fade = int(min(max(round(crossfade / step), 1), count // 2))
    t = 0.0
    for _ in range(int(round(warmup / step))):  # let stateful patterns settle before recording
        pattern.render(layout, t, step)
        t += step
    raw = np.empty((count + fade, n, 3), np.float32)
    for k in range(count + fade):
        raw[k] = sanitize(pattern.render(layout, t, step), n)
        t += step
    frames = raw[:count].copy()
    w = (np.arange(fade, dtype=np.float32) / fade)[:, None, None]
    frames[:fade] = raw[count : count + fade] * (1.0 - w) + raw[:fade] * w  # start as the continuation of the end
    return Baked(frames, fps, delay, pattern.name, "crossfade")
