"""Placing the LEDs the cameras did not pin down, using the one thing we know about them:
they are on a wire, a fixed distance from their neighbours.

* Mapped LEDs that sit impossibly far from both wire neighbours are thrown out first
  (a wrong 3D position usually betrays itself this way).
* An LED seen from only one viewpoint lies somewhere along that line of sight; it is put
  at the point on the line nearest to where its neighbours say it should be.
* A run of unseen LEDs between two mapped ones is spread along a path between them.  If the
  wire between them is much longer than the straight distance, the path goes round the
  back of the tree at the same height and radius, because that is where unseen LEDs are.
* Unseen LEDs at the end of a strand continue the spiral the strand was following.

Positions are never carried across from one strand to another.
"""

from __future__ import annotations

import numpy as np

from ..layout import Status

__all__ = ["fill", "wire_spacing"]


def wire_spacing(known: dict[int, np.ndarray], bounds: list[tuple[int, int]], percentile: float = 85.0) -> float | None:
    """Straight-line distance between adjacent LEDs on the wire, from mapped neighbours.

    The 85th percentile is close to the wire's real length between LEDs (it cannot stretch);
    the 50th is how far apart neighbours typically end up once the wire is draped."""
    d: list[float] = []
    for gap in (1, 2, 3):  # direct neighbours first; wider pairs only if there are too few of those
        for start, stop in bounds:
            for i in range(start, stop - gap):
                if i in known and i + gap in known:
                    d.append(float(np.linalg.norm(known[i + gap] - known[i])) / gap)
        if len(d) >= 12:
            break
    if len(d) < 3:
        return None
    # a few wildly wrong positions must not stretch the estimate: cap it relative to the middle value
    return float(min(np.percentile(d, percentile), 2.5 * np.median(d)))


def _drop_outliers(known: dict[int, np.ndarray], bounds, spacing: float) -> list[int]:
    """Remove mapped positions that the wire could not reach.

    Two LEDs g places apart on the string cannot be more than g wire-lengths apart in space.  Per strand,
    the longest run of mapped LEDs (in wiring order) in which every step obeys that is kept; anything left
    out is physically impossible given the rest.  This catches single wrong positions and also whole runs
    of them, such as LEDs that were only seen as reflections in a window and so landed behind the glass.
    """
    removed = []
    for start, stop in bounds:
        idx = [i for i in range(start, stop) if i in known]
        if len(idx) < 3:
            continue
        P = np.array([known[i] for i in idx])
        ii = np.array(idx)
        dist = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
        allowed = 1.9 * spacing * np.abs(ii[:, None] - ii[None, :]) + 0.5 * spacing
        ok = dist <= allowed
        best = np.ones(len(idx), np.int64)
        prev = np.full(len(idx), -1, np.int64)
        for k in range(1, len(idx)):
            cand = np.flatnonzero(ok[:k, k])
            if len(cand):
                j = cand[np.argmax(best[cand])]
                best[k] = best[j] + 1
                prev[k] = j
        keep = set()
        k = int(np.argmax(best))
        while k >= 0:
            keep.add(idx[k])
            k = int(prev[k])
        for i in idx:
            if i not in keep:
                known.pop(i, None)
                removed.append(i)
    return removed


def _cyl(p: np.ndarray) -> tuple[float, float, float]:
    return float(np.hypot(p[0], p[1])), float(np.arctan2(p[1], p[0])), float(p[2])


def _path(a: np.ndarray, b: np.ndarray, steps: int, mode: str) -> np.ndarray:
    """steps+1 points from a to b inclusive: straight, or round the trunk the short or the long way."""
    u = np.linspace(0.0, 1.0, steps + 1)[:, None]
    if mode == "straight":
        return a + (b - a) * u
    ra, ta, za = _cyl(a)
    rb, tb, zb = _cyl(b)
    dt = (tb - ta + np.pi) % (2 * np.pi) - np.pi
    if mode == "long":
        dt = dt - np.sign(dt if dt != 0 else 1.0) * 2 * np.pi
    r = ra + (rb - ra) * u[:, 0]
    th = ta + dt * u[:, 0]
    z = za + (zb - za) * u[:, 0]
    return np.column_stack([r * np.cos(th), r * np.sin(th), z])


def _length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def _bridge(a: np.ndarray, b: np.ndarray, gap: int, spacing: float, typical: float, tree_like: bool) -> np.ndarray:
    """Positions for the gap-1 unseen LEDs between mapped LEDs a and b.

    Of the candidate routes (straight, round the trunk the short way, round it the long way) take the one
    whose length best matches how much wire there usually is between LEDs that far apart on the string,
    never one that needs more wire than exists.
    """
    budget = gap * spacing * 1.15
    expected = gap * typical
    options = [_path(a, b, gap, "straight")]
    if tree_like and min(np.hypot(a[0], a[1]), np.hypot(b[0], b[1])) > 0.08:
        options += [_path(a, b, gap, "short"), _path(a, b, gap, "long")]
    feasible = [p for p in options if _length(p) <= budget] or options[:1]
    best = min(feasible, key=lambda p: abs(_length(p) - expected))
    return best[1:-1]


def _extend(idx: list[int], known: dict[int, np.ndarray], targets: list[int], spacing: float, z_top: float, tree_like: bool) -> dict[int, np.ndarray]:
    """Continue past the last mapped LED of a strand (targets are consecutive indexes beyond idx[-1] or before idx[0])."""
    forward = targets[0] > idx[-1]
    anchor_i = idx[-1] if forward else idx[0]
    anchor = known[anchor_i]
    recent = idx[-10:] if forward else idx[:10]
    out = {}
    if len(recent) >= 3 and tree_like:
        ii = np.array(recent, float)
        cyl = np.array([_cyl(known[i]) for i in recent])
        th = np.unwrap(cyl[:, 1])
        A = np.column_stack([ii, np.ones(len(ii))])
        d_th = float(np.linalg.lstsq(A, th, rcond=None)[0][0])
        d_z = float(np.linalg.lstsq(A, cyl[:, 2], rcond=None)[0][0])
        r0, t0, z0 = _cyl(anchor)
        # never faster than the wire allows
        step = float(np.hypot(r0 * d_th, d_z))
        if step > spacing > 0:
            d_th, d_z = d_th * spacing / step, d_z * spacing / step
        for j in targets:
            n = j - anchor_i
            z = float(np.clip(z0 + d_z * n * 0.6, 0.0, z_top))
            r = r0 * max(0.15, 1.0 - 0.9 * z / max(z_top, 1e-6)) / max(0.15, 1.0 - 0.9 * z0 / max(z_top, 1e-6))
            out[j] = np.array([r * np.cos(t0 + d_th * n), r * np.sin(t0 + d_th * n), z])
        return out
    direction = np.zeros(3)
    if len(recent) >= 2:
        direction = (known[recent[-1]] - known[recent[0]]) / max(recent[-1] - recent[0], 1)
        norm = float(np.linalg.norm(direction))
        if norm > spacing > 0:
            direction *= spacing / norm
    for j in targets:
        out[j] = anchor + direction * (j - anchor_i) * 0.5
    return out


def fill(n: int, strands: list[int], known: dict[int, np.ndarray], single: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
         quality: dict[int, float] | None = None, tree_like: bool = True):
    """Complete a layout.

    known:   LED -> position (tree coordinates, trunk on the z axis)
    single:  LED -> (camera position, unit direction) for LEDs seen from one viewpoint only
    quality: LED -> 0..1 confidence for the mapped LEDs

    Returns (xyz (n, 3), status (n,), confidence (n,), notes).
    """
    known = {int(k): np.asarray(v, np.float64) for k, v in known.items() if 0 <= int(k) < n}
    single = single or {}
    quality = quality or {}
    notes: list[str] = []
    bounds, start = [], 0
    for s in strands:
        bounds.append((start, start + s))
        start += s
    xyz = np.zeros((n, 3))
    status = np.full(n, int(Status.EXTRAPOLATED), np.uint8)
    conf = np.zeros(n, np.float32)
    if not known:
        raise ValueError("no mapped LEDs to build on")

    spacing = wire_spacing(known, bounds)
    if spacing is None:
        pts = np.array(list(known.values()))
        spacing = float(np.median(np.linalg.norm(pts - pts.mean(axis=0), axis=1))) * 0.2 if len(pts) > 1 else 0.1
        notes.append("too few neighbouring LEDs were mapped to measure the wire spacing; gap filling is rough")
    typical = wire_spacing(known, bounds, 50.0) or spacing * 0.7
    removed = _drop_outliers(known, bounds, spacing)
    if removed:
        notes.append(f"{len(removed)} mapped positions were inconsistent with their neighbours on the wire and were re-estimated")
    z_top = float(max(p[2] for p in known.values()))

    for i, p in known.items():
        xyz[i] = p
        status[i] = int(Status.TRIANGULATED)
        conf[i] = float(np.clip(quality.get(i, 0.8), 0.5, 1.0))

    for si, (start, stop) in enumerate(bounds):
        idx = [i for i in range(start, stop) if i in known]
        if not idx:
            # nothing on this strand was mapped: lay it out as a plain spiral in its share of the height
            count = stop - start
            u = np.arange(count) / max(count - 1, 1)
            z = z_top * (si + u) / len(bounds)
            r = np.maximum(0.15, 1.0 - 0.9 * z / max(z_top, 1e-6))
            th = 2 * np.pi * 8.0 * u
            xyz[start:stop] = np.column_stack([r * np.cos(th), r * np.sin(th), z])
            notes.append(f"strand {si + 1} was not seen at all; its LEDs are placed on a made-up spiral")
            continue
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a > 1:
                mid = _bridge(known[a], known[b], b - a, spacing, typical, tree_like)
                for k, j in enumerate(range(a + 1, b)):
                    xyz[j] = mid[k]
                    status[j] = int(Status.INTERPOLATED)
                    conf[j] = 0.35 if b - a <= 4 else 0.2
        tail = list(range(idx[-1] + 1, stop))
        head = list(range(idx[0] - 1, start - 1, -1))
        for targets in (tail, head):
            if targets:
                for j, p in _extend(idx, known, targets, spacing, z_top, tree_like).items():
                    xyz[j] = p
                    status[j] = int(Status.EXTRAPOLATED)
                    conf[j] = 0.1

    # LEDs seen once: slide the estimate onto the line of sight
    used = 0
    for led, (centre, direction) in single.items():
        led = int(led)
        if led in known or not 0 <= led < n:
            continue
        d = np.asarray(direction, np.float64)
        d = d / max(float(np.linalg.norm(d)), 1e-12)
        c = np.asarray(centre, np.float64)
        along = float((xyz[led] - c) @ d)
        if along <= 0:
            continue
        on_ray = c + along * d
        # the wire keeps an LED within a couple of spacings of where its neighbours put it; a line of sight
        # that passes further away than that is a misread, not a better position
        if np.linalg.norm(on_ray - xyz[led]) <= 2.5 * spacing:
            xyz[led] = on_ray
            status[led] = int(Status.SINGLE_VIEW)
            conf[led] = 0.45
            used += 1
    return xyz, status, conf, notes
