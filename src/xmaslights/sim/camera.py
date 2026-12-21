"""A synthetic phone camera pointed at the virtual tree.

It exists to exercise the mapping pipeline without hardware, so it tries to
reproduce the things that make real footage hard rather than to look pretty:
blobs that saturate and bloom, LEDs hidden or dimmed by the tree, hand shake,
frames caught half-way through a change, a cluttered background, sensor
noise, exposure that drifts, and (optionally) mirror reflections.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..layout import Layout

__all__ = ["Pose", "look_at", "project", "arc_of_views", "TreeCamera", "write_video"]


@dataclass
class Pose:
    """Pinhole camera.  x_cam = R @ x_world + t, with +z forward, +x right, +y down (image convention)."""

    R: np.ndarray
    t: np.ndarray
    f: float  # focal length in pixels
    size: tuple[int, int]  # (width, height)

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    @property
    def cx(self) -> float:
        return (self.size[0] - 1) / 2.0

    @property
    def cy(self) -> float:
        return (self.size[1] - 1) / 2.0


def look_at(eye, target, up=(0.0, 0.0, 1.0), roll: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    eye = np.asarray(eye, np.float64)
    fwd = np.asarray(target, np.float64) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, np.float64))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    if roll:
        c, s = np.cos(roll), np.sin(roll)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R
    return R, -R @ eye


def project(points, pose: Pose) -> tuple[np.ndarray, np.ndarray]:
    """World points -> (pixel coordinates (N, 2), depth (N,))."""
    pc = np.asarray(points, np.float64) @ pose.R.T + pose.t
    z = pc[:, 2]
    safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
    uv = np.column_stack([pose.f * pc[:, 0] / safe + pose.cx, pose.f * pc[:, 1] / safe + pose.cy])
    return uv, z


def arc_of_views(
    layout: Layout,
    count: int = 5,
    *,
    arc_deg: float = 90.0,
    distance: float = 5.0,
    eye_height: float = 2.2,
    size: tuple[int, int] = (1080, 1920),
    fov_deg: float = 69.0,
    seed: int = 0,
    jitter: float = 1.0,
) -> list[Pose]:
    """Viewpoints a person might choose: spread over an arc in front of the tree, none of them exact.

    fov_deg is the field of view along the longer side of the picture.
    The arc is centred on the -y direction, where the viewer stands.
    """
    rng = np.random.default_rng(seed)
    f = (max(size) / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    poses = []
    angles = np.linspace(-arc_deg / 2.0, arc_deg / 2.0, count) if count > 1 else np.array([0.0])
    for a in angles:
        a = np.radians(a + rng.normal(0.0, 3.0) * jitter)
        d = distance * (1.0 + rng.normal(0.0, 0.12) * jitter)
        eye = np.array([d * np.sin(a), -d * np.cos(a), eye_height + rng.normal(0.0, 0.25) * jitter])
        target = np.array([rng.normal(0.0, 0.12), rng.normal(0.0, 0.12), layout.height * 0.5 + rng.normal(0.0, 0.15)]) * [jitter, jitter, 1.0]
        target[2] = layout.height * 0.5 + rng.normal(0.0, 0.15) * jitter
        R, t = look_at(eye, target, roll=np.radians(rng.normal(0.0, 1.5)) * jitter)
        poses.append(Pose(R, t, float(f), size))
    return poses


_TONE_LUT = np.clip(np.rint((np.arange(4096) / 4095.0) ** (1.0 / 2.2) * 255.0), 0, 255).astype(np.uint8)


def _inside_cone(p: np.ndarray, height: float, radius: float) -> np.ndarray:
    z = p[..., 2]
    r = np.hypot(p[..., 0], p[..., 1])
    return (z > 0.0) & (z < height) & (r < radius * (1.0 - 0.9 * z / height))


@dataclass
class TreeCamera:
    """Renders frames of the tree for a given pose and LED state.

    All the knobs default to a moderately difficult but ordinary living-room
    recording; tests turn individual ones up.
    """

    layout: Layout
    seed: int = 0
    blob_px: float = 2.2  # core radius of an LED's image at the reference distance, in pixels (at 1080 px short side)
    gain: float = 14.0  # exposure: >1 means LED cores clip, as they do on a phone in a dim room
    halo: float = 0.035  # brightness of the wide glow around each LED, relative to its core
    foliage: float = 0.45  # how far light gets through the tree (tree units); smaller hides more
    hidden_share: float = 0.35  # extra share of LEDs randomly blocked by branches, per viewpoint
    noise: float = 2.0  # sensor noise, in 8-bit counts
    ambient: float = 14.0  # brightness of the room, in 8-bit counts
    clutter: int = 6  # bright static things in the background (lamps, standby lights, reflections)
    mirror: tuple | None = None  # (point, normal, strength): a reflective plane, e.g. a window
    exposure_drift: float = 0.0  # how strongly auto-exposure reacts to the scene getting brighter (0 = locked)
    _bg_cache: dict = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------- visibility
    def visibility(self, pose: Pose, view_id: int = 0) -> np.ndarray:
        """0..1 per LED: how much of its light reaches this camera through the tree."""
        lay = self.layout
        c = pose.center
        p = lay.xyz.astype(np.float64)
        d = c[None, :] - p
        dist = np.linalg.norm(d, axis=1, keepdims=True)
        steps = np.linspace(0.04, 1.0, 24)[None, :, None] * np.minimum(dist, 3.0)[:, None, :]
        samples = p[:, None, :] + (d / dist)[:, None, :] * steps
        inside = _inside_cone(samples, lay.height, lay.radius * 1.02)
        path = inside.mean(axis=1) * np.minimum(dist[:, 0], 3.0)
        through = np.exp(-path / max(self.foliage, 1e-6))
        rng = np.random.default_rng([self.seed, view_id, 77])
        blocked = rng.random(lay.n) < self.hidden_share * (1.0 - np.exp(-path * 2.5))
        return np.where(blocked, 0.0, through)

    # ----------------------------------------------------------- background
    def _background(self, size: tuple[int, int]) -> np.ndarray:
        """A static dim room in linear light: soft texture plus a few bright fixed lights."""
        if size not in self._bg_cache:
            import cv2

            w, h = size
            rng = np.random.default_rng([self.seed, 5])
            small = rng.random((max(h // 48, 2), max(w // 48, 2))).astype(np.float32)
            tex = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
            fine = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 3.0)
            bg = (0.35 + 0.9 * tex + 0.5 * (fine - 0.5)) * (self.ambient / 255.0) ** 2.2
            for _ in range(self.clutter):
                x, y = rng.uniform(0.05, 0.95) * w, rng.uniform(0.05, 0.95) * h
                sig = rng.uniform(1.5, 9.0) * min(w, h) / 1080.0
                yy, xx = np.mgrid[0:h, 0:w]
                bg += rng.uniform(0.3, 3.0) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig * sig)).astype(np.float32)
            self._bg_cache[size] = np.clip(bg, 0, None).astype(np.float32)
        return self._bg_cache[size]

    # -------------------------------------------------------------- render
    def render(
        self,
        pose: Pose,
        levels: np.ndarray,
        *,
        view_id: int = 0,
        visibility: np.ndarray | None = None,
        gain_scale: float = 1.0,
        bg_shift: tuple[float, float] = (0.0, 0.0),
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """One frame.  levels is (N,) or (N, 3) in 0..1 linear LED output.  Returns (H, W, 3) uint8, BGR."""
        import cv2

        w, h = pose.size
        scale = min(w, h) / 1080.0
        lv = np.asarray(levels, np.float32)
        if lv.ndim == 1:
            lv = np.repeat(lv[:, None], 3, axis=1)
        vis = self.visibility(pose, view_id) if visibility is None else visibility
        uv, depth = project(self.layout.xyz, pose)
        ref = float(np.median(depth[depth > 0])) if np.any(depth > 0) else 1.0
        img = np.repeat(self._background((w, h))[:, :, None], 3, axis=2).copy()
        if bg_shift != (0.0, 0.0):
            M = np.float32([[1, 0, bg_shift[0]], [0, 1, bg_shift[1]]])
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        def splat(points_uv, points_depth, weight, colours):
            lit = np.flatnonzero((weight > 1e-4) & (points_depth > 0.2))
            for i in lit:
                x, y = points_uv[i]
                sig = self.blob_px * scale * ref / points_depth[i]
                rad = int(np.ceil(sig * 11.0)) + 2
                x0, y0 = int(np.floor(x)) - rad, int(np.floor(y)) - rad
                x1, y1 = x0 + 2 * rad + 1, y0 + 2 * rad + 1
                if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
                    continue
                xs = np.arange(max(x0, 0), min(x1, w))
                ys = np.arange(max(y0, 0), min(y1, h))
                dx2 = (xs - x) ** 2
                dy2 = (ys - y) ** 2
                r2 = dy2[:, None] + dx2[None, :]
                fade = np.clip(1.0 - r2 / float(rad * rad), 0.0, 1.0)  # the glow reaches zero at the patch edge
                patch = np.exp(-r2 / (2 * sig * sig)) + self.halo * np.exp(-r2 / (2 * (4.0 * sig) ** 2)) * fade
                amp = weight[i] * (ref / points_depth[i]) ** 2
                img[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1] += (patch * amp)[:, :, None].astype(np.float32) * colours[i][None, None, ::-1]

        strength = lv.max(axis=1) * vis
        splat(uv, depth, strength, np.where(lv.max(axis=1, keepdims=True) > 0, lv / np.maximum(lv.max(axis=1, keepdims=True), 1e-6), 0))
        if self.mirror is not None:
            point, normal, k = self.mirror
            nrm = np.asarray(normal, np.float64) / np.linalg.norm(normal)
            mirrored = self.layout.xyz - 2.0 * ((self.layout.xyz - np.asarray(point)) @ nrm)[:, None] * nrm[None, :]
            muv, mdepth = project(mirrored, pose)
            splat(muv, mdepth, lv.max(axis=1) * float(k), np.where(lv.max(axis=1, keepdims=True) > 0, lv / np.maximum(lv.max(axis=1, keepdims=True), 1e-6), 0))

        # linear light -> 8-bit picture: exposure, clip, tone curve (via a table: much faster than a per-pixel power)
        idx = np.clip(img * (self.gain * gain_scale * 4095.0), 0.0, 4095.0).astype(np.uint16)
        out = _TONE_LUT[idx]
        if self.noise > 0:
            rng = rng or np.random.default_rng([self.seed, view_id, 9])
            pool = self._noise_pool()
            off = int(rng.integers(0, pool.size - out.size))
            noisy = out.astype(np.int16) + np.rint(pool[off : off + out.size].reshape(out.shape) * self.noise).astype(np.int16)
            out = np.clip(noisy, 0, 255).astype(np.uint8)
        return out

    def _noise_pool(self) -> np.ndarray:
        if "noise" not in self._bg_cache:
            self._bg_cache["noise"] = np.random.default_rng([self.seed, 13]).normal(0.0, 1.0, 16_000_000).astype(np.float32)
        return self._bg_cache["noise"]

    # ---------------------------------------------------------------- clips
    def clip(
        self,
        pose: Pose,
        sequence,
        *,
        seconds: float = 8.0,
        fps: float = 30.0,
        start: float | None = None,
        shake_deg: float = 0.05,
        sway_deg: float = 0.3,
        drift_deg: float = 0.6,
        latency_ms: float = 25.0,
        exposure_s: float = 1.0 / 60.0,
        view_id: int = 0,
        clock_skew: float = 0.0,
        with_pose: bool = False,
    ):
        """Yield (time_s, frame) for a hand-held recording of the tree playing 'sequence'.

        With with_pose, yield (time_s, frame, pose) so tests can know exactly where the camera pointed.

        shake_deg   jitter that is different in every frame (worst case; real hands are smoother)
        sway_deg    body sway and hand tremor: smooth wobble at 0.5 to 4 cycles per second
        drift_deg   slow wander of the aim over the clip
        latency_ms  delay between the computer changing slot and the LEDs showing it, with jitter
        clock_skew  the controller's clock running fast (+) or slow (-), as a fraction
        """
        rng = np.random.default_rng([self.seed, view_id, 31])
        start = float(rng.uniform(0.0, sequence.cycle_s)) if start is None else float(start)
        n_frames = int(round(seconds * fps))
        vis = self.visibility(pose, view_id)
        level = np.array(sequence.color, np.float32) / 255.0
        walk = np.cumsum(rng.normal(0.0, 1.0, (n_frames, 3)), axis=0)
        walk = walk / max(np.abs(walk).max(), 1e-9) * np.radians(drift_deg)
        tremor = rng.normal(0.0, np.radians(shake_deg), (n_frames, 3))
        tt = np.arange(n_frames)[:, None] / fps
        freq = rng.uniform(0.5, 4.0, (4, 3))
        phase = rng.uniform(0.0, 2 * np.pi, (4, 3))
        sway = sum(np.sin(2 * np.pi * freq[j] * tt + phase[j]) for j in range(4)) / 4.0 * np.radians(sway_deg) * 1.6
        tremor = tremor + sway
        gain = 1.0
        lag = np.abs(rng.normal(latency_ms, latency_ms * 0.4)) / 1000.0
        for k in range(n_frames):
            t = k / fps + float(rng.normal(0.0, 0.0015))
            # LED state averaged over the exposure window: frames that straddle a change see a blend
            samples = np.linspace(t - exposure_s, t, 5)
            seq_t = (samples - lag) * (1.0 + clock_skew) + start
            lit = np.mean([sequence.lit(sequence.slot_at(max(st, 0.0))) for st in seq_t], axis=0).astype(np.float32)
            if k % 7 == 0:
                lag = np.abs(rng.normal(latency_ms, latency_ms * 0.4)) / 1000.0
            ang = walk[k] + tremor[k]
            rx, ry, rz = ang
            Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
            Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
            Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
            dR = Rz @ Ry @ Rx
            eye = pose.center
            Rk = dR @ pose.R
            shaken = Pose(Rk, -Rk @ eye, pose.f, pose.size)
            if self.exposure_drift > 0:
                target = 1.0 / (1.0 + self.exposure_drift * (float(lit.mean()) - 0.5))
                gain += (target - gain) * min(1.0, 4.0 / fps)
            frame = self.render(
                shaken,
                lit[:, None] * level[None, :],
                view_id=view_id,
                visibility=vis,
                gain_scale=gain,
                bg_shift=(pose.f * ry, -pose.f * rx),  # the room moves with the same swing as the tree
                rng=rng,
            )
            yield (t, frame, shaken) if with_pose else (t, frame)


def write_video(path, frames, fps: float = 30.0, fourcc: str = "mp4v") -> int:
    """Write (time, frame) pairs or bare frames to a video file.  Returns the number of frames written."""
    import cv2

    writer = None
    count = 0
    for item in frames:
        frame = item[1] if isinstance(item, tuple) else item
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), float(fps), (w, h))
            if not writer.isOpened():
                raise RuntimeError(f"could not open {path} for writing")
        writer.write(frame)
        count += 1
    if writer is not None:
        writer.release()
    return count
