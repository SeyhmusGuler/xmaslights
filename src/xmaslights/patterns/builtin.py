"""The starter pack.  Read these as examples for writing your own.

Most of them repeat exactly after 'period' seconds, which lets them be baked
into a seamless loop for the controller to replay on its own.
"""

from __future__ import annotations

import numpy as np

from ..color import PALETTES, hsv, lerp, palette
from ..fx import TAU, bump, fbm, fract, hash01, noise, smoothstep, tri
from . import Bool, Choice, Color, Float, Int, pattern

_PALETTE_NAMES = list(PALETTES)
_WHITE = np.ones(3, np.float32)


def _tint(level, colour) -> np.ndarray:
    """(N,) brightness times one colour -> (N, 3)."""
    return np.asarray(level, np.float32)[:, None] * np.asarray(colour, np.float32)


def _inv(x: float, fallback: float = 8.0) -> float:
    """1/|x| for period maths; a harmless value when the speed is zero."""
    return 1.0 / abs(x) if abs(x) > 1e-6 else fallback


# ------------------------------------------------------------------ the basics
@pattern("Solid", color=Color("#ffb46b"), breathe=Float(0.0, 0.0, 1.0), period=6.0)
def solid(tree, t, color, breathe):
    """One colour everywhere, optionally breathing."""
    level = 1.0 - breathe * (0.5 - 0.5 * np.cos(TAU * t / 6.0))
    return np.tile(color * level, (tree.n, 1))


@pattern(
    "Rainbow rise",
    speed=Float(0.2, 0.02, 1.5),
    bands=Float(1.0, 0.25, 4.0),
    saturation=Float(1.0, 0.0, 1.0),
    period=lambda p: _inv(p["speed"]),
)
def rainbow_rise(tree, t, speed, bands, saturation):
    """Colour depends on height; the bands climb the tree."""
    return hsv(tree.h * bands - t * speed, saturation, 1.0)


@pattern(
    "Rainbow spin",
    speed=Float(0.15, -1.0, 1.0),
    twist=Float(1.0, -3.0, 3.0),
    period=lambda p: _inv(p["speed"]),
)
def rainbow_spin(tree, t, speed, twist):
    """Colour depends on the angle around the trunk; twist makes it a barber pole."""
    return hsv(tree.angle + tree.h * twist - t * speed)


@pattern(
    "Candy cane",
    speed=Float(0.12, -1.0, 1.0),
    stripes=Int(3, 1, 8),
    twist=Float(1.5, -4.0, 4.0),
    first=Color("#ff1a2b"),
    second=Color("#ffffff"),
    period=lambda p: _inv(p["speed"] * p["stripes"]),
)
def candy_cane(tree, t, speed, stripes, twist, first, second):
    """Two-colour stripes winding around the tree."""
    phase = (tree.angle + tree.h * twist - t * speed) * stripes
    return lerp(first, second, smoothstep(0.42, 0.58, tri(phase)))


@pattern(
    "Bands",
    colours=Choice("christmas", _PALETTE_NAMES),
    bands=Float(2.0, 0.5, 8.0),
    speed=Float(0.1, -1.0, 1.0),
    period=lambda p: _inv(p["speed"]),
)
def bands(tree, t, colours, bands, speed):
    """Horizontal layers of a palette, drifting up or down."""
    return palette(colours, tree.h * bands - t * speed)


# ------------------------------------------------------------- moving shapes
_SWEEP_PASSES = 8


def _sweep_direction(k: int, direction: str) -> np.ndarray:
    if direction == "up":
        return np.array([0.0, 0.0, 1.0], np.float32)
    a = TAU * float(hash01(np.array(k), 41))
    if direction == "sideways":
        return np.array([np.cos(a), np.sin(a), 0.0], np.float32)
    z = 2.0 * float(hash01(np.array(k), 42)) - 1.0
    s = float(np.sqrt(max(1.0 - z * z, 0.0)))
    return np.array([s * np.cos(a), s * np.sin(a), z], np.float32)


@pattern(
    "Sweep",
    speed=Float(0.35, 0.05, 2.0),
    width=Float(0.18, 0.03, 0.8),
    direction=Choice("tumbling", ["up", "sideways", "tumbling"]),
    glow=Float(0.05, 0.0, 0.4),
    period=lambda p: _SWEEP_PASSES / p["speed"],
)
def sweep(tree, t, speed, width, direction, glow):
    """A sheet of light passes through the tree, from a new side each time."""
    s = t * speed
    k = int(np.floor(s)) % _SWEEP_PASSES
    f = s - np.floor(s)
    pos = tree.along(_sweep_direction(k, direction))
    pos = pos / max(float(np.abs(pos).max(initial=0.0)), 1e-6)
    colour = hsv(float(hash01(np.array(k), 43)), 0.9, 1.0)
    sheet = bump(pos, -1.0 - 2.0 * width + f * (2.0 + 4.0 * width), width)
    return _tint(glow + (1.0 - glow) * sheet, colour)


_FILL_COLOURS = 6


@pattern(
    "Fill",
    speed=Float(0.25, 0.05, 2.0),
    softness=Float(0.08, 0.01, 0.5),
    colours=Choice("rainbow", _PALETTE_NAMES),
    period=lambda p: _FILL_COLOURS / p["speed"],
)
def fill(tree, t, speed, softness, colours):
    """A new colour pours in from the bottom, again and again."""
    s = t * speed
    k = int(np.floor(s))
    f = s - np.floor(s)
    new = palette(colours, (k % _FILL_COLOURS) / _FILL_COLOURS)
    old = palette(colours, ((k - 1) % _FILL_COLOURS) / _FILL_COLOURS)
    edge = f * (1.0 + softness)
    return lerp(new, old, smoothstep(edge - softness, edge, tree.h))


_RIPPLE_HUES = 6


@pattern(
    "Ripples",
    speed=Float(0.5, 0.05, 2.0),
    rings=Float(2.0, 0.5, 6.0),
    width=Float(0.22, 0.05, 0.5),
    origin=Choice("centre", ["centre", "base", "top"]),
    period=lambda p: _RIPPLE_HUES / p["speed"],
)
def ripples(tree, t, speed, rings, width, origin):
    """Shells of colour expanding from a point."""
    c = tree.center.copy()
    if origin == "base":
        c = np.array([0.0, 0.0, 0.0], np.float32)
    elif origin == "top":
        c = np.array([0.0, 0.0, tree.height], np.float32)
    d = tree.dist(c)
    phase = d / max(float(d.max(initial=0.0)), 1e-6) * rings - t * speed
    ring = np.floor(phase)
    shell = bump(fract(phase), 0.5, width)
    return hsv((ring % _RIPPLE_HUES) / _RIPPLE_HUES + 0.55, 0.85, shell)


@pattern(
    "Spiral",
    arms=Int(2, 1, 6),
    turns=Float(2.5, -6.0, 6.0),
    speed=Float(0.25, -2.0, 2.0),
    width=Float(0.3, 0.05, 0.9),
    rainbow=Bool(True),
    colour=Color("#ffd27a"),
    period=lambda p: _inv(p["speed"]),
)
def spiral(tree, t, arms, turns, speed, width, rainbow, colour):
    """Bands of light winding up the tree like a helter-skelter."""
    phase = (tree.angle + tree.h * turns - t * speed) * arms
    band = smoothstep(1.0 - width, 1.0, tri(phase))
    if rainbow:
        return hsv((np.floor(phase) % arms) / arms + tree.h * 0.25, 0.9, band)
    return _tint(band, colour)


@pattern(
    "Lighthouse",
    speed=Float(0.2, -1.5, 1.5),
    beams=Int(1, 1, 4),
    width=Float(0.12, 0.03, 0.5),
    colour=Color("#fff2c2"),
    background=Color("#08122e"),
    period=lambda p: _inv(p["speed"] * p["beams"]),
)
def lighthouse(tree, t, speed, beams, width, colour, background):
    """A beam sweeping round and round the trunk."""
    phase = (tree.angle - t * speed) * beams
    off = np.abs(fract(phase + 0.5) - 0.5)
    return lerp(background, colour, bump(off, 0.0, width))


@pattern(
    "Comets",
    count=Int(3, 1, 12),
    speed=Float(0.2, 0.02, 2.0),
    tail=Float(0.35, 0.05, 1.0),
    period=lambda p: _inv(p["speed"]),
)
def comets(tree, t, count, speed, tail):
    """Comets running along the wire, in the order the LEDs are connected."""
    phase = (t * speed - tree.u) * count
    behind = fract(phase)
    hue = (np.floor(phase) % count) / count
    return hsv(hue + 0.05, 0.8, np.exp(-behind / tail * 4.0))


# -------------------------------------------------------------------- sparkle
_TWINKLE_PERIOD = 20.0


@pattern(
    "Twinkle",
    density=Float(0.5, 0.05, 1.0),
    speed=Float(1.0, 0.2, 3.0),
    colours=Choice("warm", _PALETTE_NAMES),
    background=Float(0.06, 0.0, 0.5),
    period=lambda p: _TWINKLE_PERIOD / p["speed"],
)
def twinkle(tree, t, density, speed, colours, background):
    """Every LED fades in and out on its own schedule."""
    idx = np.arange(tree.n)
    cycles = 2 + np.floor(hash01(idx, 1) * 6)
    wave = 0.5 + 0.5 * np.sin(TAU * (cycles * t * speed / _TWINKLE_PERIOD + hash01(idx, 2)))
    level = wave ** (1.0 + (1.0 - density) * 14.0)
    return palette(colours, hash01(idx, 3)) * (background + (1.0 - background) * level)[:, None]


_GLITTER_PERIOD = 8.0


@pattern(
    "Glitter",
    base=Color("#b8601c"),
    amount=Float(0.06, 0.0, 0.5),
    rate=Float(8.0, 1.0, 30.0),
    period=_GLITTER_PERIOD,
)
def glitter(tree, t, base, amount, rate):
    """A steady warm glow with white glints popping across it."""
    slots = max(1, int(round(_GLITTER_PERIOD * rate)))
    s = (t / _GLITTER_PERIOD) * slots
    k = int(np.floor(s)) % slots
    f = s - np.floor(s)
    idx = np.arange(tree.n)
    now = hash01(idx * slots + k, 5) < amount
    before = hash01(idx * slots + (k - 1) % slots, 5) < amount
    flash = np.maximum(now * (1.0 - 0.5 * f), before * 0.5 * (1.0 - f))
    return np.tile(base, (tree.n, 1)) * (1.0 - flash)[:, None] + _tint(flash, _WHITE)


_SNOW_PERIOD = 12.0


@pattern(
    "Snow",
    flakes=Int(40, 5, 150),
    speed=Float(0.35, 0.05, 1.5),
    size=Float(0.16, 0.05, 0.5),
    background=Color("#020a1c"),
    period=lambda p: _SNOW_PERIOD / p["speed"],
)
def snow(tree, t, flakes, speed, size, background):
    """Soft white flakes drifting down through the tree."""
    k = np.arange(flakes)
    span = tree.height + 4.0 * size
    falls = 1 + np.floor(hash01(k, 11) * 3)
    u = t * speed / _SNOW_PERIOD
    z = tree.height + 2.0 * size - ((hash01(k, 12) + falls * u) % 1.0) * span
    ang = TAU * (hash01(k, 13) + 0.08 * np.sin(TAU * (u * falls + hash01(k, 15))))
    rad = np.sqrt(hash01(k, 14)) * tree.radius * 1.05
    centres = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), z]).astype(np.float32)
    d2 = ((tree.xyz[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    level = np.clip(np.exp(-d2 / (size * size)).sum(axis=1), 0.0, 1.0)
    return np.tile(background, (tree.n, 1)) * (1.0 - level)[:, None] + _tint(level, _WHITE)


@pattern(
    "Rain",
    columns=Int(16, 4, 48),
    speed=Float(0.5, 0.1, 2.0),
    length=Float(0.35, 0.1, 1.0),
    colour=Color("#39ff7a"),
    period=lambda p: 6.0 / p["speed"],
)
def rain(tree, t, columns, speed, length, colour):
    """Streaks falling down the tree, each column on its own timing."""
    col = np.floor(tree.angle * columns).astype(np.int64)
    falls = 1 + np.floor(hash01(col, 31) * 3)
    head = 1.0 + length - fract(falls * t * speed / 6.0 + hash01(col, 32)) * (1.0 + 2.0 * length)
    above = tree.h - head
    streak = np.where(above >= 0.0, np.exp(-above / length * 3.0), 0.0)
    return np.clip(_tint(streak, colour) + _tint(bump(above, 0.0, 0.03) * 0.7, _WHITE), 0.0, 1.0)


_FIREWORK_BURSTS = 12
_FIREWORK_LIFE = 1.7


@pattern(
    "Fireworks",
    rate=Float(0.8, 0.2, 3.0),
    size=Float(1.0, 0.4, 2.0),
    period=lambda p: _FIREWORK_BURSTS / p["rate"],
)
def fireworks(tree, t, rate, size):
    """Bursts of colour that bloom outward and fade."""
    s = t * rate
    out = np.zeros((tree.n, 3), np.float32)
    idx = np.arange(tree.n)
    loop_seconds = _FIREWORK_BURSTS / rate
    flick_cycles = np.round(loop_seconds * (5.0 + 5.0 * hash01(idx, 64)))
    flicker = 0.7 + 0.3 * np.sin(TAU * (flick_cycles * t / loop_seconds + hash01(idx, 65)))
    for j in (int(np.floor(s)), int(np.floor(s)) - 1):
        age = (s - j) / _FIREWORK_LIFE
        if not 0.0 <= age < 1.0:
            continue
        b = np.array(j % _FIREWORK_BURSTS)
        hc = 0.3 + 0.6 * float(hash01(b, 61))
        ang = TAU * float(hash01(b, 62))
        rc = 0.45 * tree.radius * (1.0 - 0.7 * hc)
        centre = np.array([rc * np.cos(ang), rc * np.sin(ang), hc * tree.height], np.float32)
        d = tree.dist(centre)
        reach = size * 1.2 * tree.radius * (1.0 - (1.0 - age) ** 3)
        shell = bump(d, reach, 0.12 + 0.18 * age) + 0.6 * smoothstep(reach, 0.0, d) * (1.0 - age) ** 2
        colour = hsv(float(hash01(b, 63)), 0.85, 1.0)
        out += _tint(shell * (1.0 - age) ** 1.5 * flicker, colour)
        out += _tint(bump(d, 0.0, 0.25 * size) * max(0.0, 1.0 - age * 8.0), _WHITE)
    return np.clip(out, 0.0, 1.0)


# ------------------------------------------------------------------- textures
@pattern(
    "Fire",
    speed=Float(1.0, 0.2, 3.0),
    height=Float(0.75, 0.2, 1.5),
    colours=Choice("fire", _PALETTE_NAMES),
)
def fire(tree, t, speed, height, colours):
    """Flames licking up from the base.  Never repeats."""
    p = np.column_stack(
        [tree.x * 1.6, tree.y * 1.6, tree.z * 1.2 - t * speed * 1.4, np.full(tree.n, t * speed * 0.35)]
    )
    heat = fbm(p, 3) * 1.25 - tree.h / height * 0.9 + 0.35 * (1.0 - tree.h)
    return palette(colours, np.clip(heat, 0.0, 1.0), wrap=False)


_AURORA_PERIOD = 24.0


@pattern(
    "Aurora",
    speed=Float(1.0, 0.2, 3.0),
    scale=Float(1.2, 0.4, 3.0),
    colours=Choice("aurora", _PALETTE_NAMES),
    period=lambda p: _AURORA_PERIOD / p["speed"],
)
def aurora(tree, t, speed, scale, colours):
    """Slow drifting clouds of colour."""
    a = TAU * t * speed / _AURORA_PERIOD
    n = tree.n
    hue = fbm(
        np.column_stack(
            [tree.x * scale, tree.y * scale, tree.z * scale * 0.7 + 1.5 * np.cos(a), np.full(n, 1.5 * np.sin(a))]
        ),
        2,
    )
    veil = noise(
        np.column_stack(
            [tree.x * scale * 0.5 + 7.0, tree.y * scale * 0.5, tree.z * scale * 0.3 + 1.5 * np.sin(a), np.full(n, 1.5 * np.cos(a))]
        )
    )
    return palette(colours, hue * 1.6) * (0.15 + 0.85 * smoothstep(0.25, 0.75, veil))[:, None]


_ORNAMENT_COLOURS = np.array(
    [[1.0, 0.08, 0.08], [1.0, 0.76, 0.2], [0.15, 0.35, 1.0], [1.0, 1.0, 1.0], [1.0, 0.25, 0.64]], np.float32
)


@pattern(
    "Ornaments",
    baubles=Int(14, 3, 40),
    size=Float(0.22, 0.08, 0.5),
    tree_colour=Color("#0a5c1e"),
    shimmer=Float(0.3, 0.0, 1.0),
    period=8.0,
)
def ornaments(tree, t, baubles, size, tree_colour, shimmer):
    """A green tree hung with coloured baubles and a gold star on top."""
    idx = np.arange(tree.n)
    k = np.arange(baubles)
    centres = tree.xyz[np.minimum((hash01(k, 21) * tree.n).astype(int), tree.n - 1)]
    d = np.linalg.norm(tree.xyz[:, None, :] - centres[None, :, :], axis=2)
    nearest = np.argmin(d, axis=1)
    inside = smoothstep(size, size * 0.6, d[idx, nearest])
    cycles = 1 + np.floor(hash01(idx, 22) * 4)
    green = 1.0 - shimmer * 0.5 * (1.0 + np.sin(TAU * (cycles * t / 8.0 + hash01(idx, 23)))) * 0.6
    out = lerp(_tint(green, tree_colour), _ORNAMENT_COLOURS[nearest % len(_ORNAMENT_COLOURS)], inside)
    star = smoothstep(0.93, 0.97, tree.h)
    gold = np.array([1.0, 0.8, 0.25], np.float32) * (0.75 + 0.25 * np.sin(TAU * t / 2.0))
    return lerp(out, gold, star)


# ---------------------------------------------------------------- diagnostics


# ------------------------------------------------------------------ heartbeat
def _heart_centres(tree, count: int) -> np.ndarray:
    """The 'count' places where the LEDs are bunched most tightly, as (count, 3) positions.

    On a tree that is wherever the wire doubles back; on lights lying in a heap it is the clumps.
    """
    cache = tree.__dict__.setdefault("_heart_cache", {})
    if count in cache:
        return cache[count]
    from scipy.spatial import cKDTree

    xyz = np.asarray(tree.xyz, np.float64)
    kd = cKDTree(xyz)
    # How little room a run of 17 LEDs in a row on the wire takes up: tiny where the wire is bunched.
    # (Counting near neighbours alone would also pick places where separate stretches of wire merely cross.)
    half = 8
    reach = np.full(len(xyz), np.inf)
    for start, stop in tree.strand_bounds:
        for i in range(start, stop):
            a, b = max(start, i - half), min(stop, i + half + 1)
            if b - a >= 5:
                run = xyz[a:b]
                reach[i] = float(np.sqrt(((run - run.mean(axis=0)) ** 2).sum(axis=1).mean())) * np.sqrt((2 * half + 1) / (b - a))
    if not np.isfinite(reach).any():
        reach[:] = 1.0
    reach = np.where(np.isfinite(reach), reach, np.nanmax(np.where(np.isfinite(reach), reach, np.nan)))
    crowd = 1.0 / np.maximum(reach, 1e-6)
    span = float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0))) or 1.0
    apart = 0.06 * span  # two hearts are never closer than this
    centres: list[np.ndarray] = []
    score = crowd.copy()
    for _ in range(count):
        if not np.isfinite(score).any() or score.max() <= 0:
            break
        i = int(np.argmax(score))
        near = kd.query_ball_point(xyz[i], float(reach[i]))
        centres.append(xyz[near].mean(axis=0))
        score[np.linalg.norm(xyz - centres[-1], axis=1) < apart] = 0.0
    out = np.asarray(centres, np.float32).reshape(-1, 3)
    cache[count] = out
    return out


def _thump(tau):
    """One beat of a pulse: fast up, slower down.  tau in beats, 0 before it starts."""
    x = np.clip(tau, 0.0, None) / 0.055
    return x * np.exp(1.0 - x)


@pattern(
    "Heartbeat",
    hearts=Int(3, 1, 8),
    bpm=Float(60.0, 30.0, 140.0),
    spread=Float(0.55, 0.0, 1.5),
    color=Color("#ff1a3c"),
    glow=Float(0.05, 0.0, 0.4),
    period=lambda p: 60.0 / p["bpm"],
)
def heartbeat(tree, t, hearts, bpm, spread, color, glow):
    """Lub-dub pulses that start in the densest clumps of LEDs and wash outwards."""
    centres = _heart_centres(tree, int(hearts))
    if len(centres) == 0:
        return np.zeros((tree.n, 3), np.float32)
    d = np.min(np.linalg.norm(tree.xyz[:, None, :] - centres[None, :, :], axis=2), axis=1)
    far = d / max(float(d.max(initial=0.0)), 1e-6)  # 0 at a heart, 1 at the LED farthest from any
    beat = t * bpm / 60.0
    phase = beat - np.floor(beat)
    delay = far * spread  # beats until the pulse arrives
    level = np.zeros(tree.n, np.float32)
    for back in range(3):  # this beat and the two before it, still travelling
        tau = phase + back - delay
        level += _thump(tau) + 0.6 * _thump(tau - 0.3)
    level *= 1.0 - 0.65 * far  # fades as it travels
    return _tint(np.clip(glow + (1.0 - glow) * level, 0.0, 1.0), color)


@pattern("Axes check", sweep=Bool(True), period=6.0)
def axes_check(tree, t, sweep):
    """Red grows to the viewer's right, green away from the viewer, blue upward; a white level line rises."""
    out = np.column_stack(
        [
            np.clip(tree.x / tree.radius * 0.5 + 0.5, 0.0, 1.0),
            np.clip(tree.y / tree.radius * 0.5 + 0.5, 0.0, 1.0),
            tree.h,
        ]
    ).astype(np.float32) * 0.6
    if sweep:
        out = np.clip(out + _tint(bump(tree.h, fract(t / 6.0), 0.03), _WHITE), 0.0, 1.0)
    return out


@pattern("Strands", speed=Float(0.25, 0.0, 2.0), period=lambda p: _inv(p["speed"], 4.0))
def strands(tree, t, speed):
    """Each controller output in its own colour, dim at its first LED and bright at its last, with a marker running along."""
    count = len(tree.strands)
    hue = tree.strand / max(count, 1) * 0.85
    pos = np.concatenate([np.arange(s) / max(s - 1, 1) for s in tree.strands]).astype(np.float32)
    marker = bump(fract(pos - t * speed + 0.5), 0.5, 0.02)
    return np.clip(hsv(hue, 1.0, 0.12 + 0.6 * pos) + _tint(marker, _WHITE), 0.0, 1.0)
