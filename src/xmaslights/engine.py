"""The render loop: ask the current pattern for a frame, show it, repeat.

One frame takes this path:

    pattern.render()  ->  display colours, floats 0..1   (what the preview shows)
        x brightness, then ** gamma                      (LEDs are linear, eyes are not)
    ->  duty cycles, uint8                               (what goes to the controller)
"""

from __future__ import annotations

import threading
import time
import traceback

import numpy as np

from . import patterns as _patterns
from .color import to_u8
from .layout import Layout
from .patterns import Pattern

__all__ = ["Engine", "sanitize", "to_duty"]


def sanitize(frame, n: int) -> np.ndarray:
    """Whatever a pattern returned -> clean (N, 3) float32 in 0..1."""
    a = np.asarray(frame)
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    else:
        a = a.astype(np.float32, copy=False)
    if a.shape == (3,):
        a = np.tile(a, (n, 1))
    elif a.shape == (n,):
        a = np.repeat(a[:, None], 3, axis=1)
    elif a.shape != (n, 3):
        raise ValueError(f"pattern returned shape {a.shape}; expected ({n}, 3)")
    return np.clip(np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def to_duty(display: np.ndarray, brightness: float = 1.0, gamma: float = 2.2) -> np.ndarray:
    """Display colours (0..1) -> LED duty cycles (uint8)."""
    lin = np.clip(display * float(brightness), 0.0, 1.0) ** float(gamma)
    return np.rint(lin * 255.0).astype(np.uint8)


class Engine:
    """Owns the current pattern and (optionally) a controller to send frames to.

    Use step() to pull frames yourself, or start() to run a background loop.
    Listeners added with add_listener() get every preview frame as (N, 3) uint8.
    """

    def __init__(
        self,
        layout: Layout,
        controller=None,
        *,
        fps: float = 30.0,
        brightness: float = 0.5,
        gamma: float = 2.2,
        fade_seconds: float = 0.5,
    ):
        self.layout = layout
        self.controller = controller
        self.fps = float(fps)
        self.brightness = float(brightness)
        self.gamma = float(gamma)
        self.speed = 1.0
        self.fade_seconds = float(fade_seconds)
        self.live = False
        self.t = 0.0
        self.error: str | None = None
        self.stats = {"fps": 0.0, "render_ms": 0.0, "frames": 0, "send_failures": 0}

        self._lock = threading.RLock()
        self._pattern: Pattern | None = None
        self._old: Pattern | None = None
        self._old_t = 0.0
        self._fade_left = 0.0
        self._override = None  # callable(now) -> duty frame, bypassing pattern, brightness and gamma
        self._override_fps: float | None = None
        self._listeners: list = []
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._last_display = np.zeros((layout.n, 3), np.float32)

    # ------------------------------------------------------------- patterns
    @property
    def pattern(self) -> Pattern | None:
        return self._pattern

    def set_pattern(self, what, **params) -> Pattern:
        """Switch pattern.  'what' is a name, a Pattern class or a ready instance."""
        if isinstance(what, Pattern):
            inst = what
            inst.set_many(params)
        else:
            cls = _patterns.get(what) if isinstance(what, str) else what
            inst = cls(**params)
        with self._lock:
            try:
                inst.setup(self.layout)
                self.error = None
            except Exception:  # noqa: BLE001
                self.error = traceback.format_exc(limit=4)
            if self._pattern is not None and self.fade_seconds > 0:
                self._old, self._old_t, self._fade_left = self._pattern, self.t, self.fade_seconds
            self._pattern = inst
            self.t = 0.0
        return inst

    def set_param(self, name: str, value) -> None:
        with self._lock:
            if self._pattern is not None:
                self._pattern.set(name, value)

    def set_layout(self, layout: Layout) -> None:
        with self._lock:
            self.layout = layout
            self._old = None
            self._last_display = np.zeros((layout.n, 3), np.float32)
            if self._pattern is not None:
                try:
                    self._pattern.setup(layout)
                    self.error = None
                except Exception:  # noqa: BLE001
                    self.error = traceback.format_exc(limit=4)

    def set_override(self, fn, fps: float | None = None) -> None:
        """Send fn(seconds) -> (N, 3) uint8 duty cycles as-is instead of the pattern.  None clears it."""
        with self._lock:
            self._override = fn
            self._override_fps = fps if fn is not None else None

    # --------------------------------------------------------------- frames
    def step(self, dt: float) -> np.ndarray:
        """Advance time by dt seconds and return the new display frame, (N, 3) float32."""
        with self._lock:
            n = self.layout.n
            self.t += dt * self.speed
            pat = self._pattern
            if pat is None:
                frame = np.zeros((n, 3), np.float32)
            else:
                try:
                    frame = sanitize(pat.render(self.layout, self.t, dt * self.speed), n)
                    self.error = None
                except Exception:  # noqa: BLE001 - a broken pattern must not kill the loop
                    self.error = traceback.format_exc(limit=4)
                    frame = self._last_display * 0.9
            if self._old is not None:
                self._fade_left -= dt
                if self._fade_left <= 0:
                    self._old = None
                else:
                    self._old_t += dt * self.speed
                    try:
                        old = sanitize(self._old.render(self.layout, self._old_t, dt * self.speed), n)
                        k = self._fade_left / self.fade_seconds
                        frame = frame * (1.0 - k) + old * k
                    except Exception:  # noqa: BLE001
                        self._old = None
            self._last_display = frame
            return frame

    def duty(self, display: np.ndarray) -> np.ndarray:
        return to_duty(display, self.brightness, self.gamma)

    # ----------------------------------------------------------------- loop
    def add_listener(self, fn) -> None:
        self._listeners.append(fn)

    def remove_listener(self, fn) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    def set_live(self, on: bool) -> None:
        """Start or stop sending frames to the controller."""
        was = self.live
        self.live = bool(on)
        if was and not on and self.controller is not None:
            threading.Thread(target=self.controller.release, daemon=True).start()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="xmaslights-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def tick(self, dt: float, now: float | None = None) -> np.ndarray:
        """One full loop iteration: render, send if live, notify listeners.  Returns the preview frame."""
        t0 = time.perf_counter()
        override = self._override
        if override is not None:
            duty = np.ascontiguousarray(override(time.monotonic() if now is None else now), np.uint8)
            preview = duty
        else:
            display = self.step(dt)
            duty = self.duty(display) if self.live else None
            preview = to_u8(display)
        self.stats["render_ms"] = 0.9 * self.stats["render_ms"] + 0.1 * (time.perf_counter() - t0) * 1000.0
        if self.live and self.controller is not None and duty is not None:
            ok = self.controller.show(duty)
            if ok is False:
                self.stats["send_failures"] += 1
        self.stats["frames"] += 1
        for fn in list(self._listeners):
            try:
                fn(preview)
            except Exception:  # noqa: BLE001 - one bad listener must not stop the others
                pass
        return preview

    def _run(self) -> None:
        last = time.perf_counter()
        nxt = last
        ema_dt = 1.0 / max(self._override_fps or self.fps, 1.0)
        while not self._stop.is_set():
            now = time.perf_counter()
            dt = min(now - last, 0.25)
            last = now
            self.tick(dt)
            ema_dt = 0.9 * ema_dt + 0.1 * dt
            self.stats["fps"] = 1.0 / max(ema_dt, 1e-6)
            fps = self._override_fps or self.fps
            nxt += 1.0 / max(fps, 1.0)
            delay = nxt - time.perf_counter()
            if delay < -0.2:
                nxt = time.perf_counter()
            elif delay > 0:
                self._stop.wait(delay)
