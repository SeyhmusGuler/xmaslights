"""Small maths helpers for writing patterns.  Everything is vectorised."""

from __future__ import annotations

import numpy as np

__all__ = [
    "smoothstep",
    "bump",
    "tri",
    "fract",
    "hash01",
    "noise",
    "fbm",
    "rotation",
    "unit",
]

TAU = float(2.0 * np.pi)


def fract(x):
    x = np.asarray(x, np.float32)
    return x - np.floor(x)


def smoothstep(e0, e1, x):
    """0 below e0, 1 above e1, smooth in between."""
    x = np.asarray(x, np.float32)
    t = np.clip((x - e0) / (e1 - e0 if e1 != e0 else 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bump(x, center=0.0, width=1.0):
    """Smooth bump: 1 at `center`, falling to ~0 a couple of `width`s away."""
    d = (np.asarray(x, np.float32) - center) / max(float(width), 1e-9)
    return np.exp(-d * d)


def tri(x):
    """Triangle wave with period 1: 0 at integers, 1 halfway."""
    f = fract(x)
    return 1.0 - np.abs(2.0 * f - 1.0)


def unit(v) -> np.ndarray:
    v = np.asarray(v, np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def rotation(axis, angle: float) -> np.ndarray:
    """3x3 rotation matrix about `axis` by `angle` radians (right-handed)."""
    x, y, z = unit(axis)
    c, s = float(np.cos(angle)), float(np.sin(angle))
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        np.float32,
    )


def _hash_u32(*ints) -> np.ndarray:
    """Mix integer arrays into well-scrambled uint32 values."""
    primes = (0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1)
    h = np.zeros(np.broadcast(*ints).shape, np.uint32) + np.uint32(0x811C9DC5)
    with np.errstate(over="ignore"):
        for k, a in enumerate(ints):
            h = (h ^ (np.asarray(a).astype(np.int64) & 0xFFFFFFFF).astype(np.uint32)) * np.uint32(
                primes[k % len(primes)]
            )
            h ^= h >> np.uint32(15)
        h *= np.uint32(0x2C1B3C6D)
        h ^= h >> np.uint32(12)
        h *= np.uint32(0x297A2D39)
        h ^= h >> np.uint32(15)
    return h


def hash01(i, seed: int = 0) -> np.ndarray:
    """Deterministic pseudo-random float in [0, 1) for each integer in `i`."""
    i = np.asarray(i)
    return (_hash_u32(i, np.full(i.shape, seed)) >> np.uint32(8)).astype(np.float32) / np.float32(1 << 24)


def noise(p, seed: int = 0) -> np.ndarray:
    """Smooth value noise in 0..1.

    `p` has shape (..., D) with D from 1 to 4: use the extra dimension for
    time, e.g. `noise(np.column_stack([tree.xyz * 2, np.full(tree.n, t)]))`.
    Features are about one unit across.
    """
    p = np.asarray(p, np.float32)
    d = p.shape[-1]
    if not 1 <= d <= 4:
        raise ValueError("noise() needs 1 to 4 coordinates per point")
    base = np.floor(p)
    f = p - base
    w = f * f * (3.0 - 2.0 * f)
    base = base.astype(np.int64)
    out = np.zeros(p.shape[:-1], np.float32)
    seed_arr = np.full(p.shape[:-1], seed)
    for corner in range(1 << d):
        weight = np.ones(p.shape[:-1], np.float32)
        coords = []
        for axis in range(d):
            bit = (corner >> axis) & 1
            coords.append(base[..., axis] + bit)
            weight = weight * (w[..., axis] if bit else 1.0 - w[..., axis])
        val = (_hash_u32(*coords, seed_arr) >> np.uint32(8)).astype(np.float32) / np.float32(1 << 24)
        out += weight * val
    return out


def fbm(p, octaves: int = 3, seed: int = 0) -> np.ndarray:
    """A few octaves of noise() summed: more detail, still 0..1."""
    p = np.asarray(p, np.float32)
    total = np.zeros(p.shape[:-1], np.float32)
    amp, norm, freq = 1.0, 0.0, 1.0
    for o in range(max(1, int(octaves))):
        total += amp * noise(p * freq, seed + o * 101)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm
