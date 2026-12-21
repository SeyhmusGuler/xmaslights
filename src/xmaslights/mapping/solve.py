"""From per-viewpoint pixel sightings to 3D LED positions (in an arbitrary frame and scale).

Because every sighting already carries the LED's identity, there is no
matching problem: this is structure-from-motion with perfect correspondences.

1. Pick the two viewpoints that share the most LEDs with a healthy angle
   between them, and get their relative pose.
2. Add the other viewpoints one at a time from the LEDs already placed.
3. Bundle adjustment: nudge all camera poses, all LED positions and the
   focal length together until the predicted pixel positions fit the observed
   ones.  Sightings that refuse to fit (reflections, misreads) are dropped.

The camera is assumed to be the same one, at the same zoom, in every view.
Its focal length is not known exactly: it starts from a typical phone value
and is refined, with a gentle pull towards the starting value because footage
shot from a similar distance all round constrains it only weakly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import geometry as G
from .decode import View

__all__ = ["Reconstruction", "solve", "SolveError", "default_focal"]

TYPICAL_FOCAL_RATIO = 0.80  # focal length / longer image side for a phone's main camera shooting video


class SolveError(RuntimeError):
    """The sightings do not determine a 3D layout (too few views, too little overlap...)."""


def default_focal(size: tuple[int, int], fov_deg: float | None = None) -> float:
    long_side = float(max(size))
    if fov_deg:
        return (long_side / 2.0) / float(np.tan(np.radians(fov_deg) / 2.0))
    return TYPICAL_FOCAL_RATIO * long_side


@dataclass
class Reconstruction:
    focal: float  # pixels, for a picture whose longer side is 'long_side'
    long_side: float
    cams: dict[int, tuple[np.ndarray, np.ndarray]]  # view number -> (R, t), world to camera
    sizes: dict[int, tuple[int, int]]
    points: dict[int, np.ndarray]  # LED -> position
    seen_by: dict[int, list[int]]  # LED -> views whose sighting was used
    error_px: dict[int, float]  # LED -> RMS distance between predicted and observed pixel positions
    angle_deg: dict[int, float]  # LED -> widest angle between two of its viewing rays
    single: dict[int, tuple[int, np.ndarray]]  # LED seen from exactly one usable view -> (view, unit ray in world frame)
    view_rms: dict[int, float]
    skipped_views: dict[int, str]
    dropped: int = 0  # sightings rejected as inconsistent
    log: list[str] = field(default_factory=list)

    @property
    def fov_deg(self) -> float:
        return float(np.degrees(2.0 * np.arctan(self.long_side / 2.0 / self.focal)))

    def camera_center(self, v: int) -> np.ndarray:
        R, t = self.cams[v]
        return -R.T @ t


class _Problem:
    """Bookkeeping shared by the steps: sightings in centred pixels, per-view focal scale."""

    def __init__(self, views: list[View]):
        self.views = views
        self.long_side = float(max(max(v.size) for v in views))
        self.scale = {i: max(v.size) / self.long_side for i, v in enumerate(views)}
        self.obs: dict[int, dict[int, np.ndarray]] = {}
        for i, v in enumerate(views):
            c = np.array([(v.size[0] - 1) / 2.0, (v.size[1] - 1) / 2.0])
            self.obs[i] = {int(led): np.asarray(xy, np.float64) - c for led, xy in zip(v.leds, v.xy)}

    def norm(self, v: int, led: int, f: float) -> np.ndarray:
        return self.obs[v][led] / (f * self.scale[v])


def _bundle(prob: _Problem, cams: dict, points: dict, f: float, *, free_focal: bool, f_prior: float,
            prior_weight: float, loss_scale: float = 1.5, max_nfev: int = 60):
    """Joint refinement.  Returns (cams, points, f)."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    order = sorted(cams)
    fixed = order[0]
    free = order[1:]
    cam_pos = {v: k for k, v in enumerate(free)}
    leds = sorted(points)
    led_pos = {led: k for k, led in enumerate(leds)}
    rows = [(v, led) for v in order for led in prob.obs[v] if led in led_pos]
    if not rows:
        return cams, points, f
    ci = np.array([cam_pos.get(v, -1) for v, _ in rows])
    pi = np.array([led_pos[led] for _, led in rows])
    xy = np.array([prob.obs[v][led] for v, led in rows])
    sc = np.array([prob.scale[v] for v, _ in rows])
    n_cam, n_pt, m = len(free), len(leds), len(rows)
    off_pts = 6 * n_cam
    off_f = off_pts + 3 * n_pt
    x0 = np.zeros(off_f + (1 if free_focal else 0))
    for v, k in cam_pos.items():
        x0[6 * k : 6 * k + 3] = G.rotvec(cams[v][0])
        x0[6 * k + 3 : 6 * k + 6] = cams[v][1]
    for led, k in led_pos.items():
        x0[off_pts + 3 * k : off_pts + 3 * k + 3] = points[led]
    if free_focal:
        x0[off_f] = np.log(f)
    R_fixed, t_fixed = cams[fixed]

    def unpack(x):
        Rs = np.empty((n_cam + 1, 3, 3))
        ts = np.empty((n_cam + 1, 3))
        for k in range(n_cam):
            Rs[k] = G.rodrigues(x[6 * k : 6 * k + 3])
            ts[k] = x[6 * k + 3 : 6 * k + 6]
        Rs[n_cam], ts[n_cam] = R_fixed, t_fixed  # index -1 picks the fixed camera
        P = x[off_pts:off_f].reshape(n_pt, 3)
        ff = float(np.exp(x[off_f])) if free_focal else f
        return Rs, ts, P, ff

    def fun(x):
        Rs, ts, P, ff = unpack(x)
        pc = np.einsum("mij,mj->mi", Rs[ci], P[pi]) + ts[ci]
        z = np.where(np.abs(pc[:, 2]) < 1e-9, 1e-9, pc[:, 2])
        pred = pc[:, :2] / z[:, None] * (ff * sc)[:, None]
        res = (pred - xy).ravel()
        if free_focal:
            res = np.append(res, prior_weight * (x[off_f] - np.log(f_prior)))
        return res

    S = lil_matrix((2 * m + (1 if free_focal else 0), len(x0)), dtype=np.int8)
    r = np.arange(m)
    for d in range(6):
        ok = ci >= 0
        S[2 * r[ok], 6 * ci[ok] + d] = 1
        S[2 * r[ok] + 1, 6 * ci[ok] + d] = 1
    for d in range(3):
        S[2 * r, off_pts + 3 * pi + d] = 1
        S[2 * r + 1, off_pts + 3 * pi + d] = 1
    if free_focal:
        S[:, off_f] = 1
    sol = least_squares(fun, x0, jac_sparsity=S, method="trf", loss="soft_l1", f_scale=loss_scale,
                        x_scale="jac", max_nfev=max_nfev, ftol=1e-7, xtol=1e-9)
    Rs, ts, P, ff = unpack(sol.x)
    new_cams = {fixed: (R_fixed, t_fixed)}
    for v, k in cam_pos.items():
        new_cams[v] = (Rs[k], ts[k])
    return new_cams, {led: P[k].copy() for led, k in led_pos.items()}, ff


def _errors(prob: _Problem, cams: dict, points: dict, f: float) -> dict[tuple[int, int], float]:
    """Pixel distance between prediction and observation for every sighting of a placed LED."""
    out = {}
    for v, (R, t) in cams.items():
        leds = [led for led in prob.obs[v] if led in points]
        if not leds:
            continue
        X = np.array([points[led] for led in leds])
        pc = X @ R.T + t
        pred = pc[:, :2] / np.where(np.abs(pc[:, 2:3]) < 1e-9, 1e-9, pc[:, 2:3]) * f * prob.scale[v]
        err = np.linalg.norm(pred - np.array([prob.obs[v][led] for led in leds]), axis=1)
        err = np.where(pc[:, 2] > 0, err, 1e6)  # behind the camera: certainly wrong
        for led, e in zip(leds, err):
            out[(v, led)] = float(e)
    return out


def _triangulate_new(prob: _Problem, cams: dict, points: dict, f: float, max_err_px: float = 6.0, min_angle: float = 1.0) -> int:
    """Place every LED that at least two registered views saw and that has no position yet."""
    added = 0
    by_led: dict[int, list[int]] = {}
    for v in cams:
        for led in prob.obs[v]:
            if led not in points:
                by_led.setdefault(led, []).append(v)
    for led, vs in by_led.items():
        if len(vs) < 2:
            continue
        X = G.triangulate([cams[v] for v in vs], [prob.norm(v, led, f) for v in vs])
        if not np.all(np.isfinite(X)):
            continue
        ok = True
        for v in vs:
            R, t = cams[v]
            pc = R @ X + t
            if pc[2] <= 0:
                ok = False
                break
            if np.linalg.norm(pc[:2] / pc[2] * f * prob.scale[v] - prob.obs[v][led]) > max_err_px:
                ok = False
                break
        if not ok:
            continue
        centres = [-cams[v][0].T @ cams[v][1] for v in vs]
        rays = [(X - c) / max(np.linalg.norm(X - c), 1e-12) for c in centres]
        widest = max(np.degrees(np.arccos(np.clip(rays[a] @ rays[b], -1, 1))) for a in range(len(rays)) for b in range(a + 1, len(rays)))
        if widest < min_angle:
            continue
        points[led] = X
        added += 1
    return added


def _attempt(prob: _Problem, f0: float, rng, log, *, free_focal: bool, prior_weight: float):
    """One go at relating all the views, starting from focal length f0.  Returns (cams, points, f, skipped) or None."""
    views = prob.views
    usable = [i for i in range(len(views)) if len(prob.obs[i]) >= 8]
    skipped = {i: "fewer than 8 LEDs identified" for i in range(len(views)) if i not in usable}
    thr = 3.0 / f0
    pairs = sorted(((len(set(prob.obs[a]) & set(prob.obs[b])), a, b) for ai, a in enumerate(usable) for b in usable[ai + 1 :]), reverse=True)
    best = None
    for shared, a, b in pairs[:8]:
        if shared < 12:
            break
        common = sorted(set(prob.obs[a]) & set(prob.obs[b]))
        xa = np.array([prob.norm(a, led, f0) for led in common])
        xb = np.array([prob.norm(b, led, f0) for led in common])
        R, t, X, inl = G.relative_pose(xa, xb, thr, rng=rng)
        if R is None:
            continue
        angle = float(np.median(G.ray_angle(np.eye(3), np.zeros(3), R, t, X[inl])))
        score = inl.sum() * min(angle, 20.0)
        if angle >= 1.5 and (best is None or score > best[0]):
            best = (score, a, b, R, t, X, inl, common)
    if best is None:
        return None
    _score, a, b, R, t, X, inl, common = best
    f = f0
    cams = {a: (np.eye(3), np.zeros(3)), b: (R, t)}
    points = {led: X[k] for k, led in enumerate(common) if inl[k]}
    cams, points, _ = _bundle(prob, cams, points, f, free_focal=False, f_prior=f0, prior_weight=0.0, max_nfev=30)
    log(f"started from views {a} and {b}: {len(points)} LEDs placed")

    remaining = [v for v in usable if v not in cams]
    refined_for = len(cams)
    while remaining:
        counts = sorted(((sum(1 for led in prob.obs[v] if led in points), v) for v in remaining), reverse=True)
        progressed = False
        for known, v in counts:
            if known < 8:
                break
            leds = [led for led in prob.obs[v] if led in points]
            Xk = np.array([points[led] for led in leds])
            xk = np.array([prob.norm(v, led, f) for led in leds])
            # generous tolerance: the focal length is still a guess at this stage, which alone costs a few pixels
            Rv, tv, inl = G.ransac_pnp(Xk, xk, 8.0 / f, rng=rng)
            if Rv is None or inl.sum() < max(8, 0.4 * len(leds)):
                continue
            cams[v] = (Rv, tv)
            remaining.remove(v)
            added = _triangulate_new(prob, cams, points, f, max_err_px=10.0)
            # with three or more views the lens can be refined as we go, which makes the next view fit better
            cams, points, f = _bundle(prob, cams, points, f, free_focal=free_focal and len(cams) >= 3, f_prior=f0,
                                      prior_weight=prior_weight, max_nfev=30)
            log(f"added view {v}: fits {int(inl.sum())} of {len(leds)} known LEDs, {added} new LEDs placed")
            progressed = True
            break
        if not progressed:
            if free_focal and len(cams) > refined_for - 1 and len(cams) >= 2 and refined_for != -len(cams):
                # stuck: let the lens settle on what is registered so far and try the leftovers once more
                cams, points, f = _bundle(prob, cams, points, f, free_focal=True, f_prior=f0, prior_weight=prior_weight, max_nfev=40)
                refined_for = -len(cams)
                continue
            break
    for v in remaining:
        skipped[v] = "could not be tied to the other views (too few LEDs in common)"
    return cams, points, f, skipped


def solve(views: list[View], *, focal: float | None = None, fov_deg: float | None = None, seed: int = 0, log=None) -> Reconstruction:
    """Reconstruct LED positions from decoded views.

    focal:    focal length in pixels for the largest view, if you know it (it is then held fixed).
    fov_deg:  or the field of view along the longer image side (also held fixed).
    Otherwise a typical phone value is the starting point and it is refined.
    """
    messages: list[str] = []

    def say(msg: str) -> None:
        messages.append(msg)
        if log is not None:
            log(msg)

    if len(views) < 2:
        raise SolveError("need at least two viewpoints to work out depth; only %d decoded" % len(views))
    prob = _Problem(views)
    size0 = max((v.size for v in views), key=max)
    known_focal = focal is not None or fov_deg is not None
    f_start = float(focal) if focal is not None else default_focal(size0, fov_deg)
    rng = np.random.default_rng(seed)

    prior_weight = 0.0 if known_focal else 12.0
    candidates = [f_start] if known_focal else [f_start, f_start * 0.75, f_start * 1.3]
    best = None
    for f0 in candidates:
        res = _attempt(prob, f0, rng, say if f0 == candidates[0] else (lambda m: None),
                       free_focal=not known_focal, prior_weight=prior_weight)
        if res is None:
            continue
        cams, points, f, skipped = res
        if len(cams) < 2 or len(points) < 6:
            continue
        key = (len(cams), len(points))
        if best is None or key > best[0]:
            best = (key, cams, points, f, skipped)
        if len(cams) == sum(1 for i in range(len(views)) if len(prob.obs[i]) >= 8):
            break
    if best is None:
        raise SolveError(
            "could not relate any two viewpoints: they need at least a dozen LEDs in common, seen from "
            "noticeably different positions"
        )
    _key, cams, points, f, skipped = best

    # refine everything together, drop sightings that do not fit, repeat
    dropped = 0
    for _ in range(3):
        cams, points, f = _bundle(prob, cams, points, f, free_focal=not known_focal, f_prior=f_start,
                                  prior_weight=prior_weight, max_nfev=80)
        errs = _errors(prob, cams, points, f)
        vals = np.array(list(errs.values()))
        limit = max(3.0, 4.0 * float(np.median(vals))) if len(vals) else 3.0
        bad = [key for key, e in errs.items() if e > limit]
        for v, led in bad:
            # prefer a weaker sighting of the same LED in this view (the bright one may be a reflection)
            alt = [a for a in prob.views[v].alternates if int(a[0]) == led]
            swapped = False
            if led in points:
                R, t = cams[v]
                pc = R @ points[led] + t
                if pc[2] > 0:
                    pred = pc[:2] / pc[2] * f * prob.scale[v]
                    c = np.array([(prob.views[v].size[0] - 1) / 2.0, (prob.views[v].size[1] - 1) / 2.0])
                    for a in alt:
                        cand = np.array([a[1], a[2]]) - c
                        if np.linalg.norm(cand - pred) <= limit:
                            prob.obs[v][led] = cand
                            swapped = True
                            break
            if not swapped:
                del prob.obs[v][led]
                dropped += 1
        for led in list(points):
            if sum(1 for v in cams if led in prob.obs[v]) < 2:
                del points[led]
        added = _triangulate_new(prob, cams, points, f)
        if not bad and not added:
            break
    cams, points, f = _bundle(prob, cams, points, f, free_focal=not known_focal, f_prior=f_start,
                              prior_weight=prior_weight, max_nfev=80)

    errs = _errors(prob, cams, points, f)
    seen_by: dict[int, list[int]] = {led: [] for led in points}
    sq: dict[int, list[float]] = {led: [] for led in points}
    per_view: dict[int, list[float]] = {v: [] for v in cams}
    for (v, led), e in errs.items():
        seen_by[led].append(v)
        sq[led].append(e * e)
        per_view[v].append(e * e)
    angle = {}
    for led, vs in seen_by.items():
        X = points[led]
        rays = []
        for v in vs:
            c = -cams[v][0].T @ cams[v][1]
            rays.append((X - c) / max(np.linalg.norm(X - c), 1e-12))
        angle[led] = max(
            (float(np.degrees(np.arccos(np.clip(rays[a] @ rays[b], -1, 1)))) for a in range(len(rays)) for b in range(a + 1, len(rays))),
            default=0.0,
        )
    single = {}
    counts: dict[int, list[int]] = {}
    for v in cams:
        for led in prob.obs[v]:
            if led not in points:
                counts.setdefault(led, []).append(v)
    for led, vs in counts.items():
        if len(vs) == 1:
            v = vs[0]
            R, t = cams[v]
            d = R.T @ np.append(prob.norm(v, led, f), 1.0)
            single[led] = (v, d / np.linalg.norm(d))
    rec = Reconstruction(
        focal=float(f),
        long_side=prob.long_side,
        cams=cams,
        sizes={v: prob.views[v].size for v in cams},
        points=points,
        seen_by=seen_by,
        error_px={led: float(np.sqrt(np.mean(s))) if s else 0.0 for led, s in sq.items()},
        angle_deg=angle,
        single=single,
        view_rms={v: float(np.sqrt(np.mean(s))) if s else 0.0 for v, s in per_view.items()},
        skipped_views=skipped,
        dropped=dropped,
        log=messages,
    )
    say(f"{len(points)} LEDs placed from {len(cams)} viewpoints; lens field of view {rec.fov_deg:.0f} degrees; "
        f"typical fit {float(np.median(list(rec.error_px.values()) or [0])):.2f} px; {dropped} sightings dropped")
    return rec
