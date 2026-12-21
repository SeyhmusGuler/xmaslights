"""Turning the reconstruction (arbitrary frame, arbitrary scale) into tree coordinates.

No marker or gadget is needed: the cameras themselves say which way is up.

* Up.  People hold a phone level left-to-right even when they tilt it up or
  down to frame the tree.  So each camera's "right" direction is horizontal,
  and up is the one direction perpendicular to all of them.
* Trunk.  A cone is fitted to the LEDs.  If too little of the tree was seen
  for that, the point the cameras were aimed at is used instead.
* Front.  The side the cameras were on becomes -y (where the viewer stands).
* Scale.  The widest part of the tree becomes radius 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .solve import Reconstruction

__all__ = ["TreeFrame", "orient", "fit_cone"]


@dataclass
class TreeFrame:
    """X_tree = scale * (R @ X) + offset."""

    R: np.ndarray
    scale: float
    offset: np.ndarray
    notes: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    def apply(self, X) -> np.ndarray:
        return self.scale * (np.asarray(X, np.float64) @ self.R.T) + self.offset

    def direction(self, d) -> np.ndarray:
        return np.asarray(d, np.float64) @ self.R.T


def _rotation_to_z(u: np.ndarray) -> np.ndarray:
    """A rotation that takes unit vector u to +z."""
    u = u / np.linalg.norm(u)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(u, z)
    s = float(np.linalg.norm(v))
    c = float(u @ z)
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1.0 - c) / (s * s))


def fit_cone(P: np.ndarray, start_xy=None) -> dict | None:
    """Fit an upright cone (axis parallel to z) to points.  Returns its axis position and quality, or None."""
    from scipy.optimize import least_squares

    P = np.asarray(P, np.float64)
    if len(P) < 12:
        return None
    zmin, zmax = float(P[:, 2].min()), float(P[:, 2].max())
    height = zmax - zmin
    if height < 1e-6:
        return None
    c0 = np.median(P[:, :2], axis=0) if start_xy is None else np.asarray(start_xy, np.float64)
    r0 = float(np.percentile(np.linalg.norm(P[:, :2] - c0, axis=1), 80))
    scale = max(r0, 1e-6)

    def fun(p):
        x0, y0, apex, k = p
        r = np.hypot(P[:, 0] - x0, P[:, 1] - y0)
        return r - k * np.clip(apex - P[:, 2], 0.0, None)

    best = None
    for apex0 in (zmax + 0.05 * height, zmax + 0.4 * height):
        x0 = np.array([c0[0], c0[1], apex0, r0 / max(apex0 - zmin, 1e-6)])
        try:
            sol = least_squares(fun, x0, loss="soft_l1", f_scale=0.15 * scale, max_nfev=200)
        except ValueError:
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        return None
    x0, y0, apex, k = best.x
    res = fun(best.x)
    ang = np.sort(np.arctan2(P[:, 1] - y0, P[:, 0] - x0))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]]))
    coverage = float(360.0 - np.degrees(gaps.max()))
    base_radius = float(k * (apex - zmin))
    return {
        "xy": np.array([x0, y0]),
        "apex": float(apex),
        "slope": float(k),
        "base_radius": base_radius,
        "rms": float(np.sqrt(np.mean(res**2))),
        "coverage_deg": coverage,
        "ok": bool(k > 0 and apex > zmax - 0.1 * height and base_radius > 0 and np.sqrt(np.median(res**2)) < 0.35 * base_radius),
    }


def _axis_from_outlines(rec: Reconstruction, views, R1: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Where the trunk is, from the tree's outline in each view.

    Seen from any side, a tree's left and right edges are the same distance from its trunk, so the trunk
    lies along the middle of the outline.  Each viewpoint therefore gives a vertical plane containing
    the trunk; where the planes from different viewpoints cross is the trunk.  This needs no LED on the
    far side to have been seen, which is exactly the situation when the tree stands against a wall.

    Returns (xy in the up-aligned frame, spread of the bearings in degrees) or None.
    """
    lines = []
    for v in sorted(rec.cams):
        if views is None or v >= len(views) or len(views[v].leds) < 12:
            continue
        Rv, _tv = rec.cams[v]
        view = views[v]
        f = rec.focal * max(view.size) / rec.long_side
        centre = np.array([(view.size[0] - 1) / 2.0, (view.size[1] - 1) / 2.0])
        xn = (np.asarray(view.xy, np.float64) - centre) / f
        rays = np.column_stack([xn, np.ones(len(xn))]) @ Rv @ R1.T  # camera -> world -> up-aligned
        fwd = R1 @ (Rv.T @ np.array([0.0, 0.0, 1.0]))
        base = float(np.arctan2(fwd[1], fwd[0]))
        az = (np.arctan2(rays[:, 1], rays[:, 0]) - base + np.pi) % (2 * np.pi) - np.pi
        elev = rays[:, 2] / np.maximum(np.hypot(rays[:, 0], rays[:, 1]), 1e-9)
        mids, weights = [], []
        edges = np.quantile(elev, np.linspace(0.0, 1.0, 5))
        for lo, hi in zip(edges[:-1], edges[1:]):
            band = az[(elev >= lo) & (elev <= hi)]
            if len(band) < 6:
                continue
            left, right = np.percentile(band, [4.0, 96.0])
            mids.append((left + right) / 2.0)
            weights.append(right - left)  # wide bands (low on the tree) say most about where the middle is
        if not mids:
            continue
        bearing = base + float(np.average(mids, weights=weights))
        c = R1 @ rec.camera_center(v)
        lines.append((c[:2], np.array([np.cos(bearing), np.sin(bearing)])))
    if len(lines) < 2:
        return None
    A = np.zeros((2, 2))
    b = np.zeros(2)
    for c, u in lines:
        M = np.eye(2) - np.outer(u, u)
        A += M
        b += M @ c
    angles = np.array([np.arctan2(u[1], u[0]) for _, u in lines])
    spread = float(np.degrees(np.ptp(np.unwrap(np.sort(angles)))))
    if np.linalg.cond(A) > 1e4:
        return None
    return np.linalg.solve(A, b), spread


def orient(rec: Reconstruction, views=None) -> TreeFrame:
    """Work out the tree frame.  'views' (the decoded views the reconstruction came from) lets the trunk
    be located from the tree's outline, which is the most reliable method when only one side was filmed."""
    notes: list[str] = []
    info: dict = {}
    cam_ids = sorted(rec.cams)
    rights = np.array([rec.cams[v][0].T @ [1.0, 0.0, 0.0] for v in cam_ids])
    downs = np.array([rec.cams[v][0].T @ [0.0, 1.0, 0.0] for v in cam_ids])
    fwds = np.array([rec.cams[v][0].T @ [0.0, 0.0, 1.0] for v in cam_ids])
    centres = np.array([rec.camera_center(v) for v in cam_ids])

    # ---- up
    mean_up = -downs.sum(axis=0)
    mean_up /= np.linalg.norm(mean_up)
    up = mean_up
    _, sv, vt = np.linalg.svd(rights, full_matrices=True)
    spread = float(sv[1] / sv[0]) if len(sv) > 1 and sv[0] > 0 else 0.0
    if spread > 0.2:
        normal = vt[2]
        if normal @ mean_up < 0:
            normal = -normal
        tilt = float(np.degrees(np.arccos(np.clip(normal @ mean_up, -1, 1))))
        info["up_methods_differ_deg"] = round(tilt, 2)
        if tilt < 35.0:
            up = normal
        else:
            notes.append("the two estimates of 'up' disagree a lot; using the plain average of the cameras' up directions")
    else:
        notes.append("the viewpoints are too close together to work out 'up' precisely; check it with the Axes check pattern")
    info["up_spread"] = round(spread, 3)
    R1 = _rotation_to_z(up)

    leds = sorted(rec.points)
    P = np.array([rec.points[led] for led in leds]) @ R1.T
    C = centres @ R1.T
    F = fwds @ R1.T

    # ---- trunk axis
    centroid = np.median(P[:, :2], axis=0)
    # the point all the cameras were aimed at
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c, f in zip(C, F):
        M = np.eye(3) - np.outer(f, f)
        A += M
        b += M @ c
    aim = None
    if len(cam_ids) >= 2 and np.linalg.cond(A) < 1e6:
        aim = np.linalg.solve(A, b)
    away = centroid - C[:, :2].mean(axis=0)
    away = away / max(float(np.linalg.norm(away)), 1e-9)
    rough_r = float(np.percentile(np.linalg.norm(P[:, :2] - centroid, axis=1), 80))
    cone = fit_cone(P, centroid + 0.3 * rough_r * away)
    axis_xy = centroid
    method = "middle of the mapped LEDs"
    outline = _axis_from_outlines(rec, views, R1)
    if outline is not None:
        info["outline_bearing_spread_deg"] = round(outline[1], 1)
    if outline is not None and outline[1] >= 15.0 and np.linalg.norm(outline[0] - centroid) < 2.0 * rough_r:
        axis_xy = outline[0]
        method = "the tree's outline in each view"
    elif cone is not None and cone["ok"] and cone["coverage_deg"] >= 110.0:
        axis_xy = cone["xy"]
        method = "cone fitted to the LEDs"
    elif aim is not None and np.linalg.norm(aim[:2] - centroid) < 1.5 * rough_r:
        axis_xy = aim[:2]
        method = "where the cameras were aimed"
        notes.append("too little of the tree's surface was seen to fit its shape; the trunk position is an estimate")
    else:
        notes.append("the trunk position is a rough estimate (middle of the LEDs that were seen)")
    info["trunk_from"] = method
    if cone is not None:
        info["cone"] = {"coverage_deg": round(cone["coverage_deg"], 1), "rms": round(cone["rms"], 4), "ok": cone["ok"]}

    # ---- front: the side the cameras are on becomes -y
    rel = C[:, :2] - axis_xy
    units = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-9)
    g = units.mean(axis=0)
    if np.linalg.norm(g) < 0.5:
        # the cameras go most of the way round, so "the side they were on" means little: use the first one
        g = units[0]
        info["front_from"] = "first viewpoint"
    else:
        info["front_from"] = "middle of the viewpoints"
    turn = -np.pi / 2.0 - float(np.arctan2(g[1], g[0])) if np.linalg.norm(g) > 1e-9 else 0.0
    c, s = np.cos(turn), np.sin(turn)
    R2 = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    R = R2 @ R1

    # ---- scale and origin
    Q = np.array([rec.points[led] for led in leds]) @ R.T
    axis = R2[:2, :2] @ axis_xy
    radius = float(np.percentile(np.hypot(Q[:, 0] - axis[0], Q[:, 1] - axis[1]), 99.0))
    scale = 1.0 / max(radius, 1e-9)
    offset = -scale * np.array([axis[0], axis[1], float(Q[:, 2].min())])
    info["views"] = len(cam_ids)
    return TreeFrame(R, scale, offset, notes, info)
