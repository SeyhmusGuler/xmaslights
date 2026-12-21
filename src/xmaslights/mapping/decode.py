"""From a video of the tree flashing its code to "LED 137 is at pixel (412.6, 980.2)".

Per stretch of video where the camera is held roughly still:

1. Find bright spots in every frame (detect.py).
2. Line the frames up.  Hand shake moves everything together, so each frame is
   registered against a growing map of spot positions; the map is in the pixel
   coordinates of the stretch's first frame.
3. Find the rhythm.  The all-off slot of each cycle is unmistakable (no spots),
   which pins down where every slot starts.
4. For every spot on the map, decide slot by slot whether it was lit, using
   both "was a spot detected here" and "how bright was this pixel" (the second
   still works when two neighbouring LEDs blur into one blob).
5. Look the on/off word up in the codebook.  Words that are not valid codes
   are dropped, which is what happens to reflections of two LEDs at once,
   ceiling lights, and anything half hidden.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .detect import detect_peaks, led_image
from .sequence import FIRST_CODE_SLOT, SLOT_OFF, SLOT_ON, Sequence

__all__ = ["View", "DecodeSettings", "decode_frames", "decode_video", "fit_transform", "apply_transform", "vote_shift"]


# ----------------------------------------------------------------- 2D helpers
def apply_transform(H: np.ndarray, xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    p = xy @ H[:2, :2].T + H[:2, 2]
    w = xy @ H[2, :2] + H[2, 2]
    return p / w[:, None]


def _fit_once(src: np.ndarray, dst: np.ndarray, kind: str) -> np.ndarray:
    n = len(src)
    H = np.eye(3)
    if kind == "translation" or n < 2:
        H[:2, 2] = (dst - src).mean(axis=0) if n else 0.0
        return H
    if kind == "similarity":
        ms, md = src.mean(axis=0), dst.mean(axis=0)
        a, b = src - ms, dst - md
        denom = float((a * a).sum())
        if denom < 1e-9:
            H[:2, 2] = md - ms
            return H
        c = float((a * b).sum()) / denom
        s = float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()) / denom
        H[:2, :2] = [[c, -s], [s, c]]
        H[:2, 2] = md - H[:2, :2] @ ms
        return H
    if kind == "affine":
        A = np.column_stack([src, np.ones(n)])
        sol, *_ = np.linalg.lstsq(A, dst, rcond=None)
        H[:2, :] = sol.T
        return H
    # homography: normalised direct linear transform
    def norm(p):
        m = p.mean(axis=0)
        s = np.sqrt(2.0) / max(float(np.sqrt(((p - m) ** 2).sum(axis=1)).mean()), 1e-9)
        T = np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1.0]])
        return (p - m) * s, T

    a, Ta = norm(src)
    b, Tb = norm(dst)
    rows = []
    for (x, y), (u, v) in zip(a, b):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Tb) @ Hn @ Ta
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else np.eye(3)


def fit_transform(src, dst, kind: str = "auto", reject_px: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares 2D transform taking src points to dst, with one round of outlier rejection.

    kind: translation, similarity, affine, homography, or auto (the richest model the data supports).
    Returns (3x3 matrix, inlier mask).
    """
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    n = len(src)
    if kind == "auto":
        spread = float(min(src.std(axis=0))) if n > 2 else 0.0
        if n >= 30 and spread > 25.0:
            kind = "homography"
        elif n >= 4:
            kind = "similarity"
        else:
            kind = "translation"
    H = _fit_once(src, dst, kind)
    err = np.linalg.norm(apply_transform(H, src) - dst, axis=1)
    keep = err <= max(reject_px, 2.5 * float(np.median(err)) if n else reject_px)
    need = {"translation": 1, "similarity": 2, "affine": 3, "homography": 4}[kind]
    if keep.sum() >= need * 2 and not keep.all():
        H = _fit_once(src[keep], dst[keep], kind)
        err = np.linalg.norm(apply_transform(H, src) - dst, axis=1)
        keep = err <= reject_px
    return H, keep


def vote_shift(src, dst, radius: float = 40.0, cell: float = 2.0) -> tuple[np.ndarray, int]:
    """The single shift that lays the most src points on dst points.  Returns (shift, votes)."""
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    if len(src) == 0 or len(dst) == 0:
        return np.zeros(2), 0
    d = (dst[None, :, :] - src[:, None, :]).reshape(-1, 2)
    d = d[(np.abs(d) <= radius).all(axis=1)]
    if len(d) == 0:
        return np.zeros(2), 0
    bins = int(np.ceil(2 * radius / cell))
    hist, xe, ye = np.histogram2d(d[:, 0], d[:, 1], bins=bins, range=[[-radius, radius], [-radius, radius]])
    # a true shift may straddle cell borders: sum each 2x2 block
    block = hist[:-1, :-1] + hist[1:, :-1] + hist[:-1, 1:] + hist[1:, 1:]
    ix, iy = np.unravel_index(int(np.argmax(block)), block.shape)
    centre = np.array([xe[ix + 1], ye[iy + 1]])
    near = d[(np.abs(d - centre) <= cell).all(axis=1)]
    if len(near) == 0:
        return centre, 0
    return near.mean(axis=0), int(len(near))


# -------------------------------------------------------------------- results
@dataclass
class View:
    """What one viewpoint saw: pixel positions of the LEDs it could identify."""

    source: str
    index: int  # which stretch of the source this is
    size: tuple[int, int]  # (width, height) of the full-resolution picture
    leds: np.ndarray  # (K,) LED indices
    xy: np.ndarray  # (K, 2) pixel coordinates in the reference frame, full resolution
    quality: np.ndarray  # (K,) 0..1, how clean the on/off evidence was
    brightness: np.ndarray  # (K,) how far above its dark level the LED rose, 8-bit counts
    ref_frame: int  # frame number in the source whose pixel coordinates are used
    time_range: tuple[float, float]
    stats: dict = field(default_factory=dict)
    alternates: list = field(default_factory=list)  # (led, x, y, brightness) of weaker sightings of the same LED

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "index": self.index,
            "size": list(self.size),
            "ref_frame": self.ref_frame,
            "time_range": [round(float(t), 3) for t in self.time_range],
            "stats": self.stats,
            "leds": [int(v) for v in self.leds],
            "xy": [[round(float(x), 2), round(float(y), 2)] for x, y in self.xy],
            "quality": [round(float(q), 3) for q in self.quality],
            "brightness": [round(float(b), 1) for b in self.brightness],
            "alternates": [[int(a[0]), round(float(a[1]), 2), round(float(a[2]), 2), round(float(a[3]), 1)] for a in self.alternates],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "View":
        return cls(
            source=d["source"],
            index=int(d["index"]),
            size=(int(d["size"][0]), int(d["size"][1])),
            leds=np.asarray(d["leds"], np.int64),
            xy=np.asarray(d["xy"], np.float64).reshape(-1, 2),
            quality=np.asarray(d["quality"], np.float64),
            brightness=np.asarray(d["brightness"], np.float64),
            ref_frame=int(d["ref_frame"]),
            time_range=(float(d["time_range"][0]), float(d["time_range"][1])),
            stats=dict(d.get("stats", {})),
            alternates=[tuple(a) for a in d.get("alternates", [])],
        )

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> "View":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class DecodeSettings:
    max_side: int = 1920  # working resolution: the longer side of each frame is shrunk to this (real LEDs are small)
    match_px: float = 3.0  # how far a spot may sit from its mapped position and still be "the same LED"
    search_px: float = 60.0  # largest jump between frames that registration will look for
    min_spots: int = 6  # fewer spots than this and a frame is treated as "everything off"
    max_lost_s: float = 0.6  # this long without a lock ends the stretch
    max_travel: float = 0.22  # the stretch also ends if the aim wanders by this share of the picture
    core: float = 0.6  # middle share of each slot that is trusted (the edges may straddle a change)
    min_lock: float = 0.6  # share of a frame's spots that must land on mapped positions for the frame to count
    min_amp: float = 14.0


@dataclass
class _Det:
    index: int
    t: float
    xy: np.ndarray
    amp: np.ndarray


class _Stretch:
    """Frames registered against one shared map of spot positions."""

    def __init__(self, settings: DecodeSettings, size: tuple[int, int]):
        self.s = settings
        self.size = size
        self.frames: list[_Det] = []
        self.H: list[np.ndarray | None] = []  # frame -> map; None when the frame could not be registered
        self.state: list[str] = []  # 'ok', 'blank' or 'lost'
        self.map_xy = np.zeros((0, 2))
        self.map_n = np.zeros(0, np.int64)
        self.map_born = np.zeros(0, np.int64)
        self.last_H = np.eye(3)
        self.lost_since: float | None = None

    def _match(self, q: np.ndarray, radius: float) -> np.ndarray:
        if len(self.map_xy) == 0 or len(q) == 0:
            return np.full(len(q), -1, np.int64)
        dist, idx = cKDTree(self.map_xy).query(q, distance_upper_bound=radius)
        idx = np.where(np.isfinite(dist), idx, -1).astype(np.int64)
        # one map point can only be one spot: keep the nearest claimant
        order = np.argsort(dist)
        seen: set[int] = set()
        for i in order:
            j = int(idx[i])
            if j < 0:
                continue
            if j in seen:
                idx[i] = -1
            else:
                seen.add(j)
        return idx

    def _register(self, det: _Det) -> tuple[np.ndarray | None, np.ndarray]:
        s = self.s
        q = apply_transform(self.last_H, det.xy)
        idx = self._match(q, s.match_px * 1.4)
        need = max(s.min_spots, int(0.25 * len(det.xy)))
        H0 = self.last_H
        if (idx >= 0).sum() < need:
            mature = self.map_n >= max(2, int(0.25 * self.map_n.max())) if len(self.map_n) else np.zeros(0, bool)
            shift, votes = vote_shift(q, self.map_xy[mature], s.search_px)
            if votes < need:
                return None, np.full(len(det.xy), -1, np.int64)
            T = np.eye(3)
            T[:2, 2] = shift
            H0 = T @ self.last_H
            idx = self._match(apply_transform(H0, det.xy), s.match_px * 1.4)
            if (idx >= 0).sum() < need:
                return None, np.full(len(det.xy), -1, np.int64)
        H = H0
        for _ in range(2):
            ok = idx >= 0
            H, _inl = fit_transform(det.xy[ok], self.map_xy[idx[ok]], "auto", reject_px=s.match_px)
            idx = self._match(apply_transform(H, det.xy), s.match_px)
            if (idx >= 0).sum() < need:
                return None, np.full(len(det.xy), -1, np.int64)
        return H, idx

    def _travel(self, H: np.ndarray) -> float:
        w, h = self.size
        centre = np.array([[w / 2.0, h / 2.0]])
        moved = float(np.linalg.norm(apply_transform(H, centre) - centre))
        return moved / float(min(w, h))

    def add(self, det: _Det) -> bool:
        """Take the next frame.  Returns False when this stretch is over (the frame was not consumed)."""
        s = self.s
        k = len(self.frames)
        if len(det.xy) < s.min_spots:
            self.frames.append(det)
            self.H.append(self.last_H.copy())
            self.state.append("blank")
            return True
        if len(self.map_xy) == 0:
            H, idx = np.eye(3), np.full(len(det.xy), -1, np.int64)
        else:
            H, idx = self._register(det)
            if H is None:
                if self.lost_since is None:
                    self.lost_since = det.t
                if det.t - self.lost_since > s.max_lost_s:
                    return False
                self.frames.append(det)
                self.H.append(None)
                self.state.append("lost")
                return True
            if self._travel(H) > s.max_travel:
                return False
        self.lost_since = None
        self.last_H = H
        q = apply_transform(H, det.xy)
        hit = idx >= 0
        if hit.any():
            j = idx[hit]
            n = self.map_n[j][:, None]
            self.map_xy[j] = (self.map_xy[j] * n + q[hit]) / (n + 1)
            self.map_n[j] += 1
        if (~hit).any():
            self.map_xy = np.vstack([self.map_xy, q[~hit]])
            self.map_n = np.concatenate([self.map_n, np.ones(int((~hit).sum()), np.int64)])
            self.map_born = np.concatenate([self.map_born, np.full(int((~hit).sum()), k, np.int64)])
        if k % 30 == 29:  # forget one-off spots (noise) so the map does not silt up
            keep = (self.map_n > 1) | (self.map_born > k - 30)
            self.map_xy, self.map_n, self.map_born = self.map_xy[keep], self.map_n[keep], self.map_born[keep]
        self.frames.append(det)
        self.H.append(H)
        self.state.append("ok")
        return True

    # ----------------------------------------------------------- finishing
    def finish(self) -> np.ndarray:
        """Settle the map, re-register every frame against it and return the spot/frame match table."""
        s = self.s
        n_ok = sum(1 for st in self.state if st == "ok")
        # a real LED is lit half the time, so it shows up in a large share of frames; points seen in only a
        # few are noise, or echoes of an LED from a frame that was lined up a little wrong
        keep = self.map_n >= max(4, int(0.10 * n_ok))
        pts, cnt = self.map_xy[keep], self.map_n[keep]
        if len(pts) > 1:  # merge points that are really the same spot
            order = np.argsort(-cnt)
            pts, cnt = pts[order], cnt[order]
            drop = np.zeros(len(pts), bool)
            tree = cKDTree(pts)
            for a in range(len(pts)):
                if drop[a]:
                    continue
                for b in tree.query_ball_point(pts[a], 1.6):
                    if b > a:
                        drop[b] = True
            pts = pts[~drop]
        self.map_xy = pts
        self.map_n = np.zeros(len(pts), np.int64)
        self.map_amp = np.zeros(len(pts))
        seen = np.zeros((len(pts), len(self.frames)), bool)
        if len(pts) == 0:
            return seen
        for _round in range(2):  # line frames up against the map, re-average the map, and once more
            pts = self.map_xy
            seen[:] = False
            sums = np.zeros((len(pts), 2))
            amp_sums = np.zeros(len(pts))
            nearest_H = None
            for k, det in enumerate(self.frames):
                if self.state[k] == "lost":
                    # second chance now that the map is complete: search around where the neighbouring frame was
                    prior = nearest_H if nearest_H is not None else np.eye(3)
                    q = apply_transform(prior, det.xy)
                    shift, votes = vote_shift(q, pts, s.search_px)
                    if votes < max(s.min_spots, int(0.25 * len(det.xy))):
                        continue
                    T = np.eye(3)
                    T[:2, 2] = shift
                    self.H[k] = T @ prior
                    self.state[k] = "ok"
                if self.state[k] != "ok":
                    continue
                H = self.H[k]
                idx = self._match(apply_transform(H, det.xy), s.match_px * 1.2)
                ok = idx >= 0
                if ok.sum() >= max(4, s.min_spots - 2):
                    H, _ = fit_transform(det.xy[ok], pts[idx[ok]], "auto", reject_px=s.match_px)
                    idx = self._match(apply_transform(H, det.xy), s.match_px)
                    ok = idx >= 0
                # With the map complete, a frame that is lined up correctly lands nearly all of its spots on
                # map points.  A frame that only lands a minority is lined up wrongly (or blurred): distrust it.
                if ok.sum() < max(4, s.min_spots - 2) or ok.mean() < s.min_lock:
                    self.state[k] = "lost"
                    self.H[k] = None
                    continue
                self.H[k] = H
                nearest_H = H
                seen[idx[ok], k] = True
                np.add.at(sums, idx[ok], apply_transform(H, det.xy[ok]))
                np.add.at(amp_sums, idx[ok], det.amp[ok])
            counts = seen.sum(axis=1)
            self.map_xy = np.where((counts > 0)[:, None], sums / np.maximum(counts, 1)[:, None], pts)
            self.map_n = counts
            self.map_amp = amp_sums / np.maximum(counts, 1)
        return seen


def _find_dark_slots(times: np.ndarray, counts: np.ndarray, min_spots: int, slot_s: float) -> list[float]:
    """Centre times of the stretches where (nearly) no LED was lit: the all-off slot of each cycle.

    Works from the raw number of spots per frame, so it does not depend on the frames being lined up.
    """
    busy = counts[counts >= min_spots]
    typical = float(np.median(busy)) if len(busy) else 0.0
    floor = float(counts.min()) if len(counts) else 0.0
    dark = (counts <= max(min_spots - 1, 0.35 * typical)) & (counts <= floor + 0.25 * (typical - floor))
    known = np.ones(len(counts), bool)
    centres = []
    k, n = 0, len(times)
    step = float(np.median(np.diff(times))) if n > 1 else slot_s
    while k < n:
        if not dark[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and (dark[j + 1] or not known[j + 1]):
            j += 1
        while j > k and not dark[j]:
            j -= 1
        start = (times[k] + times[k - 1]) / 2.0 if k > 0 else times[k] - step / 2.0
        end = (times[j] + times[j + 1]) / 2.0 if j + 1 < n else times[j] + step / 2.0
        if k > 0 and j + 1 < n and 0.45 * slot_s <= end - start <= 1.7 * slot_s:
            centres.append((start + end) / 2.0)
        k = j + 1
    return centres


def _sample(img: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinear samples of a 2D image at (x, y) positions; NaN outside the picture."""
    h, w = img.shape
    x, y = xy[:, 0], xy[:, 1]
    ok = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)
    x0 = np.clip(np.floor(x).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, h - 2)
    fx, fy = np.clip(x - x0, 0, 1), np.clip(y - y0, 0, 1)
    v = (
        img[y0, x0] * (1 - fx) * (1 - fy)
        + img[y0, x0 + 1] * fx * (1 - fy)
        + img[y0 + 1, x0] * (1 - fx) * fy
        + img[y0 + 1, x0 + 1] * fx * fy
    )
    return np.where(ok, v, np.nan)


def _decode_stretch(stretch: _Stretch, sequence: Sequence, frames_factory, scale: float, source: str, index: int,
                    full_size: tuple[int, int], save_ref=None) -> View | None:
    import cv2

    s = stretch.s
    seen = stretch.finish()
    n_pts, n_frames = seen.shape
    times = np.array([d.t for d in stretch.frames])
    state = np.array(stretch.state)
    known = state != "lost"
    stats: dict = {
        "frames": int(n_frames),
        "frames_registered": int((state == "ok").sum()),
        "frames_blank": int((state == "blank").sum()),
        "frames_lost": int((state == "lost").sum()),
        "spots": int(n_pts),
        "seconds": round(float(times[-1] - times[0]), 2) if n_frames else 0.0,
    }
    if n_pts < 2 or n_frames < 4:
        stats["problem"] = "almost nothing was detected"
        return View(source, index, full_size, np.zeros(0, np.int64), np.zeros((0, 2)), np.zeros(0), np.zeros(0), 0,
                    (float(times[0]), float(times[-1])) if n_frames else (0.0, 0.0), stats)

    share = seen[:, known].mean(axis=1)
    blinking = (share > 0.15) & (share < 0.85)
    stats["spots_blinking"] = int(blinking.sum())
    stats["spots_always_on"] = int((share >= 0.85).sum())

    nominal = sequence.slot_s
    counts = np.array([len(d.xy) for d in stretch.frames])
    dark = _find_dark_slots(times, counts, s.min_spots, nominal)
    stats["cycles_seen"] = max(len(dark) - 1, 0)
    time_range = (float(times[0]), float(times[-1]))
    empty = View(source, index, full_size, np.zeros(0, np.int64), np.zeros((0, 2)), np.zeros(0), np.zeros(0),
                 stretch.frames[0].index, time_range, stats)
    if not dark:
        stats["problem"] = "no dark gap found: the stretch is shorter than one cycle, or the camera never saw all LEDs off"
        return empty
    slot_s = nominal
    if len(dark) >= 2:
        gaps = np.diff(dark)
        cycles = np.maximum(np.rint(gaps / sequence.cycle_s), 1)
        measured = float(np.median(gaps / (cycles * sequence.n_slots)))
        stats["slot_ms_measured"] = round(measured * 1000.0, 2)
        if abs(measured / nominal - 1.0) < 0.08:
            slot_s = measured
        else:
            stats["note"] = "measured rhythm is far from the expected one; using the expected slot length"
    dark = np.asarray(dark)
    anchor = dark[np.argmin(np.abs(times[:, None] - dark[None, :]), axis=1)]
    pos = (times - anchor) / slot_s + SLOT_OFF + 0.5
    slot = np.floor(pos).astype(int) % sequence.n_slots
    phase = pos - np.floor(pos)
    core = known & (np.abs(phase - 0.5) <= s.core / 2.0)

    # brightness at every map position in every frame (second pass over the footage)
    level = np.full((n_pts, n_frames), np.nan, np.float32)
    by_index = {d.index: k for k, d in enumerate(stretch.frames)}
    ref_k = int(np.argmax(np.where(state == "ok", seen.sum(axis=0), -1)))
    ref_index = stretch.frames[ref_k].index
    for fidx, _t, frame, _scale in frames_factory():
        k = by_index.get(fidx)
        if k is None:
            if fidx > stretch.frames[-1].index:
                break
            continue
        if save_ref is not None and fidx == ref_index:
            save_ref(frame)
        H = stretch.H[k]
        if H is None:
            continue
        g = cv2.GaussianBlur(led_image(frame, sequence.color).astype(np.float32), (0, 0), 1.6)
        try:
            inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            continue
        level[:, k] = _sample(g, apply_transform(inv, stretch.map_xy))

    # per spot: was it lit in each slot?
    fractions = np.full((n_pts, sequence.n_slots), np.nan)
    rise = np.zeros(n_pts)
    for c in range(n_pts):
        if not (0.1 < share[c] < 0.9):
            continue
        lv = level[c]
        on_lv = lv[seen[c] & np.isfinite(lv)]
        off_lv = lv[~seen[c] & known & np.isfinite(lv)]
        if len(on_lv) < 3 or len(off_lv) < 3:
            continue
        hi, lo = float(np.percentile(on_lv, 60)), float(np.percentile(off_lv, 20))
        if hi - lo < s.min_amp:
            continue
        rise[c] = hi - lo
        e = (lv - lo) / (hi - lo)
        ev = np.where(seen[c], 1.0, np.where(e >= 0.85, 1.0, np.where(e <= 0.5, 0.0, 0.5)))
        ev = np.where(np.isfinite(lv) | seen[c], ev, np.nan)
        for sl in range(sequence.n_slots):
            pick = core & (slot == sl) & np.isfinite(ev)
            if pick.any():
                fractions[c, sl] = float(ev[pick].mean())

    found: dict[int, list[tuple[int, float]]] = {}
    refused = 0
    for c in range(n_pts):
        f = fractions[c]
        if not np.isfinite(f[FIRST_CODE_SLOT:]).any():
            continue
        if np.isfinite(f[SLOT_OFF]) and f[SLOT_OFF] > 0.5:
            continue  # lit while every LED was off: not one of ours
        led, margin = sequence.codebook.decode(f[FIRST_CODE_SLOT:])
        if led < 0:
            refused += 1
            continue
        if np.isfinite(f[SLOT_ON]) and f[SLOT_ON] < 0.5:
            margin *= 0.7  # missing during the all-on flash: plausible when blobs merge, but less certain
        found.setdefault(led, []).append((c, margin))
    stats["refused"] = refused

    inv_ref = np.linalg.inv(stretch.H[ref_k])
    in_ref = apply_transform(inv_ref, stretch.map_xy)
    full = (in_ref + 0.5) / scale - 0.5
    leds, xy, quality, bright, alternates = [], [], [], [], []
    for led in sorted(found):
        # several spots can blink the same code (the LED and its reflections): the strongest is the LED itself
        cands = sorted(found[led], key=lambda cm: -stretch.map_amp[cm[0]] * (0.5 + cm[1]))
        c, margin = cands[0]
        leds.append(led)
        xy.append(full[c])
        quality.append(margin)
        bright.append(rise[c])
        for c2, _m in cands[1:]:
            alternates.append((led, float(full[c2, 0]), float(full[c2, 1]), float(rise[c2])))
    stats["leds"] = len(leds)
    travel = [stretch._travel(H) for H in stretch.H if H is not None]
    stats["aim_wander"] = round(float(max(travel)) if travel else 0.0, 4)
    return View(source, index, full_size, np.asarray(leds, np.int64), np.asarray(xy, np.float64).reshape(-1, 2),
                np.asarray(quality), np.asarray(bright), ref_index, time_range, stats, alternates)


def decode_frames(frames_factory, sequence: Sequence, *, settings: DecodeSettings | None = None, source: str = "frames",
                  progress=None, ref_writer=None) -> list[View]:
    """Decode footage supplied as a re-iterable source.

    frames_factory() must return a fresh iterator of (frame_number, time_s, image, scale) each time it is
    called; image is already at working size and scale = working size / full size.  The footage is read twice.
    ref_writer(view_index, image), if given, receives the reference frame of every stretch.
    """
    s = settings or DecodeSettings()
    stretches: list[tuple[_Stretch, float]] = []
    current: _Stretch | None = None
    scale = 1.0
    full_size = (0, 0)
    min_len = sequence.cycle_s * 1.05
    count = 0
    for fidx, t, frame, scale in frames_factory():
        img = led_image(frame, sequence.color)
        h, w = img.shape[:2]
        full_size = (int(round(w / scale)), int(round(h / scale)))
        xy, amp = detect_peaks(img, min_amp=s.min_amp)
        det = _Det(fidx, float(t), xy.astype(np.float64), amp)
        if current is None:
            current = _Stretch(s, (w, h))
        if not current.add(det):
            stretches.append((current, scale))
            current = _Stretch(s, (w, h))
            current.add(det)
        count += 1
        if progress is not None and count % 30 == 0:
            progress(f"read {count} frames")
    if current is not None:
        stretches.append((current, scale))

    views: list[View] = []
    for stretch, sc in stretches:
        if not stretch.frames or stretch.frames[-1].t - stretch.frames[0].t < min_len:
            continue
        n = len(views)
        writer = (lambda img, n=n: ref_writer(n, img)) if ref_writer is not None else None
        view = _decode_stretch(stretch, sequence, frames_factory, sc, source, n, full_size, writer)
        if view is not None:
            views.append(view)
            if progress is not None:
                progress(f"stretch {n}: {view.stats.get('leds', 0)} LEDs identified"
                         + (f" ({view.stats['problem']})" if "problem" in view.stats else ""))
    return views


def decode_video(path, sequence: Sequence, *, settings: DecodeSettings | None = None, progress=None, ref_dir=None) -> list[View]:
    """Decode a video file.  With ref_dir, the reference frame of each stretch is saved there as a JPEG."""
    from .video import read_frames

    s = settings or DecodeSettings()
    path = Path(path)
    writer = None
    if ref_dir is not None:
        import cv2

        ref_dir = Path(ref_dir)
        ref_dir.mkdir(parents=True, exist_ok=True)

        def writer(n, img):
            cv2.imwrite(str(ref_dir / f"{path.stem}_view{n}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])

    return decode_frames(lambda: read_frames(path, s.max_side), sequence, settings=s, source=path.name,
                         progress=progress, ref_writer=writer)
