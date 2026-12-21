"""Multi-view geometry in plain NumPy: the pieces needed to turn 2D sightings into 3D positions.

Conventions: a camera is (R, t) with x_cam = R @ X + t, +z forward.  Image
points are "normalised": (pixel - principal point) / focal length.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "rodrigues",
    "rotvec",
    "triangulate",
    "triangulate_pairs",
    "relative_pose",
    "pose_from_essential",
    "ransac_pnp",
    "project_normalized",
    "ray_angle",
]


def rodrigues(r) -> np.ndarray:
    """Rotation vector (axis * angle) -> 3x3 matrix."""
    r = np.asarray(r, np.float64)
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        K = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
        return np.eye(3) + K
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def rotvec(R) -> np.ndarray:
    """3x3 rotation matrix -> rotation vector."""
    R = np.asarray(R, np.float64)
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = float(np.arccos(c))
    if th < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    if np.pi - th < 1e-6:  # near half a turn: read the axis off the symmetric part
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        i = int(np.argmax(axis))
        axis = A[i] / max(axis[i], 1e-12)
        return axis / np.linalg.norm(axis) * th
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * th / (2.0 * np.sin(th))


def project_normalized(R, t, X) -> np.ndarray:
    """3D points -> normalised image points, (N, 2).  Points behind the camera give meaningless values."""
    pc = np.asarray(X, np.float64) @ np.asarray(R).T + np.asarray(t)
    z = np.where(np.abs(pc[:, 2]) < 1e-12, 1e-12, pc[:, 2])
    return pc[:, :2] / z[:, None]


def triangulate(cams, pts) -> np.ndarray:
    """One 3D point from two or more views.  cams: [(R, t), ...]; pts: matching normalised points."""
    rows = []
    for (R, t), (x, y) in zip(cams, pts):
        P = np.column_stack([R, t])
        rows.append(x * P[2] - P[0])
        rows.append(y * P[2] - P[1])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    X = vt[-1]
    return X[:3] / X[3] if abs(X[3]) > 1e-12 else X[:3] * 1e12


def triangulate_pairs(R1, t1, R2, t2, x1, x2) -> np.ndarray:
    """Many points seen in the same two views, (N, 3)."""
    P1 = np.column_stack([R1, t1])
    P2 = np.column_stack([R2, t2])
    x1 = np.asarray(x1, np.float64)
    x2 = np.asarray(x2, np.float64)
    A = np.stack(
        [
            x1[:, 0:1] * P1[2][None, :] - P1[0][None, :],
            x1[:, 1:2] * P1[2][None, :] - P1[1][None, :],
            x2[:, 0:1] * P2[2][None, :] - P2[0][None, :],
            x2[:, 1:2] * P2[2][None, :] - P2[1][None, :],
        ],
        axis=1,
    )
    _, _, vt = np.linalg.svd(A)
    X = vt[:, -1, :]
    w = np.where(np.abs(X[:, 3:4]) < 1e-12, 1e-12, X[:, 3:4])
    return X[:, :3] / w


def ray_angle(R1, t1, R2, t2, X) -> np.ndarray:
    """Angle in degrees between the two viewing rays to each point: how well depth is pinned down."""
    c1 = -np.asarray(R1).T @ np.asarray(t1)
    c2 = -np.asarray(R2).T @ np.asarray(t2)
    a = X - c1
    b = X - c2
    cos = (a * b).sum(axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


# ------------------------------------------------------------------ essential
def _conditioner(p: np.ndarray) -> np.ndarray:
    """Similarity that centres points and gives them a mean distance of sqrt(2) (Hartley normalisation)."""
    m = p.mean(axis=0)
    s = np.sqrt(2.0) / max(float(np.sqrt(((p - m) ** 2).sum(axis=1)).mean()), 1e-12)
    return np.array([[s, 0.0, -s * m[0]], [0.0, s, -s * m[1]], [0.0, 0.0, 1.0]])


def _essential_8pt(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    T1, T2 = _conditioner(x1), _conditioner(x2)
    a = x1 * T1[0, 0] + T1[:2, 2]
    b = x2 * T2[0, 0] + T2[:2, 2]
    A = np.column_stack(
        [b[:, 0] * a[:, 0], b[:, 0] * a[:, 1], b[:, 0], b[:, 1] * a[:, 0], b[:, 1] * a[:, 1], b[:, 1],
         a[:, 0], a[:, 1], np.ones(len(a))]
    )
    _, _, vt = np.linalg.svd(A)
    E = T2.T @ vt[-1].reshape(3, 3) @ T1
    u, _s, v = np.linalg.svd(E)
    return u @ np.diag([1.0, 1.0, 0.0]) @ v


def _sampson(E: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    h1 = np.column_stack([x1, np.ones(len(x1))])
    h2 = np.column_stack([x2, np.ones(len(x2))])
    Ex1 = h1 @ E.T
    Etx2 = h2 @ E
    num = (h2 * Ex1).sum(axis=1) ** 2
    den = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return num / np.maximum(den, 1e-18)


def _skew(t: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]])


def _signed_sampson(R: np.ndarray, t: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Signed distance of each correspondence from the epipolar geometry of (R, t), in normalised units."""
    E = _skew(t / max(float(np.linalg.norm(t)), 1e-12)) @ R
    h1 = np.column_stack([x1, np.ones(len(x1))])
    h2 = np.column_stack([x2, np.ones(len(x2))])
    Ex1 = h1 @ E.T
    Etx2 = h2 @ E
    den = np.sqrt(Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2)
    return (h2 * Ex1).sum(axis=1) / np.maximum(den, 1e-12)


def _orbit_seeds(x1: np.ndarray, x2: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Plausible relative poses for two cameras that both look at the same object from different sides."""
    seeds = []
    for yaw in np.radians(np.arange(-100, 101, 10)):
        if abs(yaw) < 1e-6:
            continue
        for pitch in np.radians((-12.0, 0.0, 12.0)):
            R = rodrigues([pitch, 0.0, 0.0]) @ rodrigues([0.0, yaw, 0.0])
            t = (np.eye(3) - R) @ np.array([0.0, 0.0, 1.0])  # turning about a point straight ahead
            seeds.append((R, t / np.linalg.norm(t)))
    return seeds


def _opencv_seed(x1: np.ndarray, x2: np.ndarray, threshold: float):
    """Five-point estimate from OpenCV, if this build offers it in the form we expect.  Optional."""
    try:
        import cv2

        E, _mask = cv2.findEssentialMat(
            x1.astype(np.float64), x2.astype(np.float64), np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=float(threshold)
        )
        if E is None or np.asarray(E).shape[0] < 3:
            return []
        return [np.asarray(E, np.float64)[:3, :3]]
    except Exception:  # noqa: BLE001 - any failure here just means "no extra starting guess"
        return []


def relative_pose(x1, x2, threshold: float, rng=None, tries: int = 8):
    """Pose of a second camera relative to a first from matched normalised points, tolerant of wrong matches.

    Linear estimates are fragile with noise, so several starting guesses are gathered (the eight-point
    estimate on all points and on random subsets, OpenCV's five-point estimate when available, and a fan
    of "both cameras look at the same object" poses), the most promising are polished by minimising the
    distance to the epipolar lines with a robust loss, and the one that explains the most matches wins.
    threshold is the allowed distance in normalised units (pixels / focal).

    Returns (R, t, X, mask): t has unit length, X are the triangulated inliers' positions in the first
    camera's frame (rows for outliers are NaN), mask marks the inliers.  R is None if nothing fits.
    """
    from scipy.optimize import least_squares

    x1 = np.asarray(x1, np.float64)
    x2 = np.asarray(x2, np.float64)
    n = len(x1)
    none = (None, None, np.full((n, 3), np.nan), np.zeros(n, bool))
    if n < 8:
        return none
    rng = rng or np.random.default_rng(0)

    def polish(R, t, sel, loss):
        def fun(p):
            return _signed_sampson(rodrigues(p[:3]), p[3:], x1[sel], x2[sel])

        sol = least_squares(fun, np.concatenate([rotvec(R), t]), loss=loss, f_scale=threshold, max_nfev=60)
        t_new = sol.x[3:] / max(float(np.linalg.norm(sol.x[3:])), 1e-12)
        return rodrigues(sol.x[:3]), t_new

    def cost(R, t):
        d = _signed_sampson(R, t, x1, x2)
        return float(np.minimum(d * d, (3.0 * threshold) ** 2).sum())

    seeds: list[tuple[np.ndarray, np.ndarray]] = []
    essentials = _opencv_seed(x1, x2, threshold)
    essentials.append(_essential_8pt(x1, x2))
    for _ in range(tries):
        pick = rng.choice(n, min(n, 16), replace=False)
        essentials.append(_essential_8pt(x1[pick], x2[pick]))
    for E in essentials:
        R, t, _X, _front = pose_from_essential(E, x1, x2)
        seeds.append((R, t))
    seeds += _orbit_seeds(x1, x2)
    seeds.sort(key=lambda rt: cost(*rt))

    # Polish each promising guess on the matches it already explains, then recount; repeat.  Fitting only
    # the current inliers keeps wildly wrong matches from dragging the answer, which a robust loss alone
    # does not manage when the geometry is weak.
    best = None
    for R, t in seeds[:6]:
        d = np.abs(_signed_sampson(R, t, x1, x2))
        inl = d < threshold
        if inl.sum() < 8:
            inl = d < 3.0 * threshold
        if inl.sum() < 8:
            continue
        try:
            for _ in range(4):
                R, t = polish(R, t, inl, "linear")
                new = np.abs(_signed_sampson(R, t, x1, x2)) < threshold
                if new.sum() < 8 or (new == inl).all():
                    break
                inl = new
        except (ValueError, np.linalg.LinAlgError):
            continue
        inl = np.abs(_signed_sampson(R, t, x1, x2)) < threshold
        if best is None or inl.sum() > best[2].sum():
            best = (R, t, inl)
            if inl.sum() > 0.9 * n:
                break
    if best is None or best[2].sum() < 8:
        return none
    R, t, inl = best
    # the polish keeps the epipolar geometry but not which way the baseline points: settle that by depth
    X = triangulate_pairs(np.eye(3), np.zeros(3), R, t, x1, x2)
    front = (X[:, 2] > 0) & ((X @ R.T + t)[:, 2] > 0)
    if front[inl].mean() < 0.5:
        R, t, _X, _f = pose_from_essential(_skew(t) @ R, x1[inl], x2[inl])
        X = triangulate_pairs(np.eye(3), np.zeros(3), R, t, x1, x2)
        front = (X[:, 2] > 0) & ((X @ R.T + t)[:, 2] > 0)
    inl = inl & front
    if inl.sum() < 8:
        return none
    X = np.where(inl[:, None], X, np.nan)
    return R, t, X, inl


def pose_from_essential(E, x1, x2) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pick the one of the four (R, t) decompositions that puts the points in front of both cameras.

    Returns (R, t, X, mask): the second camera's pose relative to the first ([I | 0]), the
    triangulated points, and which of them are in front of both.
    """
    u, _, vt = np.linalg.svd(E)
    if np.linalg.det(u) < 0:
        u = -u
    if np.linalg.det(vt) < 0:
        vt = -vt
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    best = None
    I, z = np.eye(3), np.zeros(3)
    for R in (u @ W @ vt, u @ W.T @ vt):
        for t in (u[:, 2], -u[:, 2]):
            X = triangulate_pairs(I, z, R, t, x1, x2)
            front = (X[:, 2] > 0) & ((X @ R.T + t)[:, 2] > 0)
            if best is None or front.sum() > best[3].sum():
                best = (R, t, X, front)
    return best


# ------------------------------------------------------------------------ PnP
def _pnp_dlt(X: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    mean = X.mean(axis=0)
    scale = np.sqrt(3.0) / max(float(np.sqrt(((X - mean) ** 2).sum(axis=1)).mean()), 1e-12)
    Xn = (X - mean) * scale
    Xh = np.column_stack([Xn, np.ones(len(X))])
    zeros = np.zeros_like(Xh)
    A = np.vstack([
        np.column_stack([Xh, zeros, -x[:, 0:1] * Xh]),
        np.column_stack([zeros, Xh, -x[:, 1:2] * Xh]),
    ])
    _, _, vt = np.linalg.svd(A)
    P = vt[-1].reshape(3, 4)
    if np.linalg.det(P[:, :3]) < 0:
        P = -P
    u, s, v = np.linalg.svd(P[:, :3])
    if s[2] < 1e-12:
        return None
    R = u @ v
    tn = P[:, 3] / s.mean()
    # undo the normalisation of the 3D points: X_cam = R @ (scale * (X - mean)) + tn
    t = (tn - R @ (mean * scale)) / scale
    return R, t


def _refine_pose(R, t, X, x):
    from scipy.optimize import least_squares

    def fun(p):
        return (project_normalized(rodrigues(p[:3]), p[3:], X) - x).ravel()

    sol = least_squares(fun, np.concatenate([rotvec(R), t]), loss="soft_l1", f_scale=0.002, max_nfev=40)
    return rodrigues(sol.x[:3]), sol.x[3:]


def ransac_pnp(X, x, threshold: float, iterations: int = 300, rng=None):
    """Camera pose from known 3D points and their normalised image positions.

    Returns (R, t, inlier mask) or (None, None, mask of False) if no pose fits at least six points.
    """
    X = np.asarray(X, np.float64)
    x = np.asarray(x, np.float64)
    n = len(X)
    none = (None, None, np.zeros(n, bool))
    if n < 6:
        return none
    rng = rng or np.random.default_rng(0)
    best, best_count = None, 0
    for _ in range(iterations):
        pick = rng.choice(n, 6, replace=False)
        sol = _pnp_dlt(X[pick], x[pick])
        if sol is None:
            continue
        R, t = sol
        depth = (X @ R.T + t)[:, 2]
        err = np.linalg.norm(project_normalized(R, t, X) - x, axis=1)
        inl = (err < threshold) & (depth > 0)
        count = int(inl.sum())
        if count > best_count:
            best, best_count = inl, count
            if count > 0.9 * n:
                break
    if best is None or best_count < 6:
        return none
    sol = _pnp_dlt(X[best], x[best])
    if sol is None:
        return none
    R, t = _refine_pose(sol[0], sol[1], X[best], x[best])
    depth = (X @ R.T + t)[:, 2]
    err = np.linalg.norm(project_normalized(R, t, X) - x, axis=1)
    inl = (err < threshold) & (depth > 0)
    if inl.sum() < 6:
        return none
    return R, t, inl
