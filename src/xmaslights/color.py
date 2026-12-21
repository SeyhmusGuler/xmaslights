"""Colour helpers.

Patterns work in *display-referred* RGB: floats in 0..1 that mean what they
would mean on a monitor.  The engine converts those to LED duty cycles
(gamma) right before sending, so a pattern never has to think about it.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "hsv",
    "parse_color",
    "lerp",
    "gradient",
    "palette",
    "PALETTES",
    "to_u8",
    "gamma_lut",
    "srgb_from_duty_lut",
]

_NAMED = {
    "black": "#000000",
    "white": "#ffffff",
    "warm": "#ffb46b",
    "red": "#ff0000",
    "green": "#00ff00",
    "blue": "#0000ff",
    "yellow": "#ffd000",
    "orange": "#ff6a00",
    "purple": "#8a2be2",
    "pink": "#ff3fa4",
    "cyan": "#00e5ff",
    "gold": "#ffc233",
    "forest": "#0b6b2a",
    "ice": "#bfe9ff",
}


def hsv(h, s=1.0, v=1.0) -> np.ndarray:
    """HSV to RGB.  `h` is in turns (1.0 is a full circle and it wraps)."""
    h, s, v = np.broadcast_arrays(
        np.asarray(h, np.float32), np.asarray(s, np.float32), np.asarray(v, np.float32)
    )
    k = (np.array([5.0, 3.0, 1.0], np.float32) + (h[..., None] % 1.0) * 6.0) % 6.0
    a = np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0)
    return (v[..., None] * (1.0 - s[..., None] * a)).astype(np.float32)


def parse_color(c) -> np.ndarray:
    """Accept '#rrggbb', '#rgb', a colour name, or an (r, g, b) triple.

    Triples may be 0..1 floats or 0..255 integers.  Returns float32[3] in 0..1.
    """
    if isinstance(c, str):
        s = _NAMED.get(c.strip().lower(), c.strip())
        if not s.startswith("#"):
            raise ValueError(f"unknown colour {c!r}")
        s = s[1:]
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) != 6:
            raise ValueError(f"bad colour {c!r}")
        return np.array([int(s[i : i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0
    a = np.asarray(c, np.float32).reshape(-1)
    if a.size != 3:
        raise ValueError(f"bad colour {c!r}")
    if a.max(initial=0.0) > 1.0:
        a = a / 255.0
    return np.clip(a, 0.0, 1.0).astype(np.float32)


def to_hex(c) -> str:
    a = np.clip(np.round(parse_color(c) * 255.0), 0, 255).astype(int)
    return "#{:02x}{:02x}{:02x}".format(*a)


def lerp(a, b, t):
    """Linear blend from `a` to `b`.  `t` may be per-LED (N,) for (N,3) colours."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    t = np.asarray(t, np.float32)
    top = max(a.ndim, b.ndim)
    if t.ndim == top - 1 or (t.ndim == 1 and top == 1):
        t = t[..., None]  # one blend amount per LED, applied to all three channels
    return a + (b - a) * t


def gradient(stops, t, wrap: bool = False) -> np.ndarray:
    """Sample evenly spaced colour `stops` at `t`.

    With `wrap` the gradient is a loop (last stop blends back into the first)
    and `t` wraps; otherwise `t` is clamped to 0..1.
    """
    cols = np.stack([parse_color(c) for c in stops])
    t = np.asarray(t, np.float32)
    k = len(cols)
    if wrap:
        x = (t % 1.0) * k
        i0 = np.floor(x).astype(int) % k
        i1 = (i0 + 1) % k
    else:
        x = np.clip(t, 0.0, 1.0) * (k - 1)
        i0 = np.minimum(np.floor(x).astype(int), max(k - 2, 0))
        i1 = np.minimum(i0 + 1, k - 1)
    f = (x - np.floor(x) if wrap else x - i0)[..., None]
    return (cols[i0] * (1.0 - f) + cols[i1] * f).astype(np.float32)


PALETTES: dict[str, list[str]] = {
    "rainbow": ["#ff0000", "#ffd000", "#00ff00", "#00e5ff", "#0000ff", "#ff00ff"],
    "christmas": ["#ff1a1a", "#0c8a2e", "#ffffff", "#0c8a2e"],
    "candy": ["#ff1a2b", "#ffffff"],
    "fire": ["#000000", "#5a0500", "#d42a00", "#ff8a00", "#ffe27a"],
    "ice": ["#001a33", "#0b5fa5", "#5fd0ff", "#eaffff"],
    "aurora": ["#00121a", "#00a878", "#35e0c0", "#6a4cff", "#00121a"],
    "sunset": ["#2b0a3d", "#b3125b", "#ff5a1f", "#ffc233"],
    "forest": ["#03260f", "#0b6b2a", "#56b146", "#d8f26a"],
    "warm": ["#ff9a3c", "#ffc98a", "#fff0d6"],
    "ocean": ["#020b2e", "#0747a6", "#18b6d9", "#a8f0e6"],
}


def palette(name, t, wrap: bool = True) -> np.ndarray:
    """Sample a named palette (see PALETTES) or a list of colours at `t`."""
    stops = PALETTES[name] if isinstance(name, str) else list(name)
    return gradient(stops, t, wrap=wrap)


def to_u8(rgb) -> np.ndarray:
    """Float 0..1 (or anything array-like) to uint8, with NaN/inf made safe."""
    a = np.asarray(rgb)
    if a.dtype == np.uint8:
        return a
    a = np.nan_to_num(a.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8)


def gamma_lut(gamma: float) -> np.ndarray:
    """256-entry table from display value to LED duty cycle (v ** gamma)."""
    x = np.arange(256, dtype=np.float64) / 255.0
    return np.clip(np.rint((x ** float(gamma)) * 255.0), 0, 255).astype(np.uint8)


def srgb_from_duty_lut(gamma: float) -> np.ndarray:
    """Inverse of gamma_lut: LED duty cycle to the display value that looks like it."""
    x = np.arange(256, dtype=np.float64) / 255.0
    return np.clip(np.rint((x ** (1.0 / float(gamma))) * 255.0), 0, 255).astype(np.uint8)
