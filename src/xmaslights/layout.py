"""Where every LED is in space.

Coordinate convention ("tree units"):

* z is up, z = 0 at the lowest LED.
* The trunk is the z axis (x = y = 0).
* One unit is the tree's radius at its widest, so x and y run about -1..1
  and z runs from 0 to roughly 2-3 on a normal tree.
* The viewer stands at negative y looking towards +y, with +x to their right.

This is the same shape as the "GIFT" coordinate files used by other mapped
tree projects, so those effects and exports stay compatible.
"""

from __future__ import annotations

import json
from enum import IntEnum
from functools import cached_property
from pathlib import Path

import numpy as np

__all__ = ["Layout", "Status"]


class Status(IntEnum):
    """How an LED's position was obtained."""

    GUESS = 0  # no mapping yet: made-up spiral
    TRIANGULATED = 1  # seen from two or more viewpoints
    SINGLE_VIEW = 2  # seen once; depth taken from its neighbours on the string
    INTERPOLATED = 3  # never seen; placed between mapped neighbours on the string
    EXTRAPOLATED = 4  # never seen and beyond the last mapped LED of its strand
    MANUAL = 5  # set by hand


class Layout:
    """Positions of N LEDs plus the bookkeeping patterns and mapping need.

    Patterns mostly use the array attributes: x, y, z, r, angle, h, i, u.
    Each is a float32 array with one entry per LED.
    """

    def __init__(self, xyz, *, strands=None, status=None, confidence=None, meta=None):
        xyz = np.ascontiguousarray(np.asarray(xyz, np.float32).reshape(-1, 3))
        n = len(xyz)
        if strands is None:
            strands = [n]
        strands = [int(s) for s in strands]
        if sum(strands) != n or any(s <= 0 for s in strands):
            raise ValueError(f"strands {strands} do not add up to {n} LEDs")
        self.xyz = xyz
        self.strands = strands
        self.status = (
            np.full(n, int(Status.GUESS), np.uint8) if status is None else np.asarray(status, np.uint8).reshape(n)
        )
        self.confidence = (
            np.zeros(n, np.float32) if confidence is None else np.asarray(confidence, np.float32).reshape(n)
        )
        self.meta = dict(meta or {})

    # ------------------------------------------------------------------ basics
    @property
    def n(self) -> int:
        return len(self.xyz)

    def __len__(self) -> int:
        return len(self.xyz)

    def __repr__(self) -> str:
        return f"Layout(n={self.n}, strands={self.strands}, kind={self.kind!r})"

    @property
    def kind(self) -> str:
        """'guess' until a real map exists, then 'mapped'."""
        return "guess" if bool(np.all(self.status == Status.GUESS)) else "mapped"

    @cached_property
    def x(self) -> np.ndarray:
        return np.ascontiguousarray(self.xyz[:, 0])

    @cached_property
    def y(self) -> np.ndarray:
        return np.ascontiguousarray(self.xyz[:, 1])

    @cached_property
    def z(self) -> np.ndarray:
        return np.ascontiguousarray(self.xyz[:, 2])

    @cached_property
    def r(self) -> np.ndarray:
        """Distance from the trunk axis."""
        return np.hypot(self.x, self.y).astype(np.float32)

    @cached_property
    def theta(self) -> np.ndarray:
        """Angle around the trunk in radians, -pi..pi, 0 along +x."""
        return np.arctan2(self.y, self.x).astype(np.float32)

    @cached_property
    def angle(self) -> np.ndarray:
        """Angle around the trunk in turns, 0..1."""
        return ((self.theta / (2.0 * np.pi)) % 1.0).astype(np.float32)

    @cached_property
    def height(self) -> float:
        return float(max(self.z.max(initial=0.0), 1e-6))

    @cached_property
    def radius(self) -> float:
        return float(max(self.r.max(initial=0.0), 1e-6))

    @cached_property
    def h(self) -> np.ndarray:
        """Height as a fraction: 0 at the bottom LED, 1 at the top LED."""
        z = self.z
        lo = float(z.min(initial=0.0))
        return ((z - lo) / max(float(z.max(initial=0.0)) - lo, 1e-6)).astype(np.float32)

    @cached_property
    def i(self) -> np.ndarray:
        """LED index 0..N-1 (wiring order), as floats."""
        return np.arange(self.n, dtype=np.float32)

    @cached_property
    def u(self) -> np.ndarray:
        """Position along the wiring, 0..1."""
        return (self.i / max(self.n - 1, 1)).astype(np.float32)

    @cached_property
    def strand(self) -> np.ndarray:
        """Which physical strand each LED is on (0, 1, ...)."""
        return np.repeat(np.arange(len(self.strands)), self.strands).astype(np.int32)

    @cached_property
    def strand_bounds(self) -> list[tuple[int, int]]:
        out, start = [], 0
        for s in self.strands:
            out.append((start, start + s))
            start += s
        return out

    @cached_property
    def center(self) -> np.ndarray:
        """Middle of the bounding box."""
        return ((self.xyz.min(axis=0) + self.xyz.max(axis=0)) * 0.5).astype(np.float32)

    def dist(self, point) -> np.ndarray:
        """Distance from every LED to a point (x, y, z)."""
        return np.linalg.norm(self.xyz - np.asarray(point, np.float32), axis=1).astype(np.float32)

    def along(self, direction) -> np.ndarray:
        """Signed position of every LED along a direction, measured from the tree centre."""
        d = np.asarray(direction, np.float32)
        d = d / max(float(np.linalg.norm(d)), 1e-9)
        return ((self.xyz - self.center) @ d).astype(np.float32)

    def neighbors(self, k: int = 6) -> np.ndarray:
        """Indices of the k nearest LEDs in space for every LED, shape (N, k)."""
        cache = self.__dict__.setdefault("_nbr_cache", {})
        if k not in cache:
            from scipy.spatial import cKDTree

            kk = min(k + 1, self.n)
            _, idx = cKDTree(self.xyz).query(self.xyz, k=kk)
            idx = np.asarray(idx).reshape(self.n, -1)
            cache[k] = idx[:, 1:] if kk > 1 else idx
        return cache[k]

    # --------------------------------------------------------------- creation
    @classmethod
    def guess(cls, n: int, strands=None, *, height: float = 2.6, turns: float | None = None) -> "Layout":
        """A made-up layout: one tidy spiral up a cone.  Used until the tree is mapped."""
        strands = [n] if strands is None else list(strands)
        if turns is None:
            turns = max(4.0, n / 28.0)
        u = np.arange(n, dtype=np.float64) / max(n - 1, 1)
        z = height * u
        taper = 0.92
        radius = 1.0 - taper * u
        # turn faster where the cone is narrow, so LEDs stay about evenly spaced along the wire
        ang = 2.0 * np.pi * turns * np.log1p(-taper * u) / np.log1p(-taper)
        xyz = np.column_stack([radius * np.cos(ang), radius * np.sin(ang), z])
        return cls(xyz, strands=strands, meta={"source": "guess"})

    @classmethod
    def synthetic_tree(
        cls,
        n: int,
        strands=None,
        *,
        seed: int = 0,
        height: float = 2.6,
        messiness: float = 1.0,
    ) -> "Layout":
        """A plausible hand-wrapped tree, for the simulator.

        Each strand winds upward around a cone, but wanders, doubles back and
        dips in towards the trunk the way real wrapping does.  Deterministic
        for a given seed.
        """
        rng = np.random.default_rng(seed)
        strands = [n] if strands is None else list(strands)
        pts = []
        z_edges = np.linspace(0.0, 1.0, len(strands) + 1)
        for s, count in enumerate(strands):
            u = np.arange(count) / max(count - 1, 1)
            z0, z1 = z_edges[s], z_edges[s + 1]
            # height: steady climb plus slow wander, overlapping the neighbouring strand a little
            wander = np.cumsum(rng.normal(0.0, 0.006 * messiness, count))
            wander -= np.linspace(wander[0], wander[-1], count)
            zf = z0 + (z1 - z0) * u + wander + 0.02 * messiness * np.sin(u * rng.uniform(9, 15) + rng.uniform(0, 6))
            zf = np.clip(zf, 0.0, 1.0)
            surface = 1.0 - 0.9 * zf
            # angle: wound so LEDs sit roughly evenly along the wire (faster where the tree is narrow),
            # with the pace varying and now and then doubling back
            pace = 1.0 + 0.35 * messiness * np.sin(u * rng.uniform(4, 9) + rng.uniform(0, 6))
            pace += rng.normal(0.0, 0.3 * messiness, count)
            pace /= np.maximum(surface, 0.12)
            turns = rng.uniform(7.0, 9.0) * count / 250.0 * (0.55 + 0.9 * (z1 - z0))
            ang = rng.uniform(0, 2 * np.pi) + 2 * np.pi * turns * np.cumsum(pace) / max(np.sum(pace), 1e-9)
            # radius: mostly near the surface, tucked in towards the trunk now and then
            drift = np.cumsum(rng.normal(0.0, 0.25 * messiness, count))
            tuck = np.clip(np.sin(drift + u * rng.uniform(15, 30)), 0.0, 1.0) ** 3
            inward = 0.05 + 0.45 * messiness * tuck
            rad = surface * (1.0 - np.clip(inward, 0.0, 0.7)) + rng.normal(0.0, 0.012 * messiness, count)
            rad = np.clip(rad, 0.03, None)
            pts.append(np.column_stack([rad * np.cos(ang), rad * np.sin(ang), zf * height]))
        xyz = np.concatenate(pts)
        out = cls(
            xyz,
            strands=strands,
            status=np.full(n, int(Status.MANUAL), np.uint8),
            confidence=np.ones(n, np.float32),
            meta={"source": "synthetic", "seed": int(seed)},
        )
        return out.normalized(recenter=False)  # the trunk is at x = y = 0 by construction

    # ------------------------------------------------------------- transforms
    def with_xyz(self, xyz, **changes) -> "Layout":
        return Layout(
            xyz,
            strands=changes.get("strands", self.strands),
            status=changes.get("status", self.status.copy()),
            confidence=changes.get("confidence", self.confidence.copy()),
            meta=changes.get("meta", dict(self.meta)),
        )

    def transformed(self, rotation=None, scale: float = 1.0, offset=None) -> "Layout":
        """Return a copy with xyz -> scale * (R @ xyz) + offset."""
        xyz = self.xyz.astype(np.float64)
        if rotation is not None:
            xyz = xyz @ np.asarray(rotation, np.float64).T
        xyz = xyz * float(scale)
        if offset is not None:
            xyz = xyz + np.asarray(offset, np.float64)
        return self.with_xyz(xyz)

    def normalized(self, recenter: bool = True) -> "Layout":
        """Re-scale into tree units without rotating anything: lowest LED at z = 0, widest radius 1.

        With recenter, x and y are also shifted so the middle of the bounding box is on the z axis;
        leave it off when the trunk is already known to be at x = y = 0.
        """
        xyz = self.xyz.astype(np.float64).copy()
        if recenter and len(xyz) > 2:
            lo, hi = xyz[:, :2].min(axis=0), xyz[:, :2].max(axis=0)
            xyz[:, :2] -= (lo + hi) * 0.5
        xyz[:, 2] -= xyz[:, 2].min()
        rad = float(np.percentile(np.hypot(xyz[:, 0], xyz[:, 1]), 99.0)) if len(xyz) else 1.0
        xyz /= max(rad, 1e-9)
        return self.with_xyz(xyz)

    # -------------------------------------------------------------------- I/O
    def to_dict(self) -> dict:
        return {
            "version": 1,
            "n": self.n,
            "strands": list(self.strands),
            "meta": self.meta,
            "status_names": {int(s): s.name.lower() for s in Status},
            "columns": ["x", "y", "z", "status", "confidence"],
            "leds": [
                [round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 5), int(s), round(float(c), 3)]
                for p, s, c in zip(self.xyz, self.status, self.confidence)
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Layout":
        leds = np.asarray(d["leds"], np.float64).reshape(-1, 5)
        return cls(
            leds[:, :3],
            strands=d.get("strands"),
            status=leds[:, 3].astype(np.uint8),
            confidence=leds[:, 4].astype(np.float32),
            meta=d.get("meta"),
        )

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        d = self.to_dict()
        leds = d.pop("leds")
        head = json.dumps(d, indent=2)[:-2]  # drop the closing brace, add the rows one per line
        rows = ",\n".join("    " + json.dumps(row) for row in leds)
        path.write_text(head + ',\n  "leds": [\n' + rows + "\n  ]\n}\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> "Layout":
        path = Path(path)
        if path.suffix.lower() == ".csv":
            return cls.from_csv(path)
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def to_csv(self, path, header: bool = False) -> Path:
        """Plain x,y,z rows in LED order: the common format for mapped-tree projects."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["x,y,z"] if header else []
        lines += [f"{p[0]:.5f},{p[1]:.5f},{p[2]:.5f}" for p in self.xyz]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    @classmethod
    def from_csv(cls, path, strands=None) -> "Layout":
        rows = []
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
            parts = [p.strip() for p in line.replace(";", ",").split(",") if p.strip()]
            if len(parts) < 3:
                continue
            try:
                rows.append([float(parts[-3]), float(parts[-2]), float(parts[-1])] if len(parts) > 3 else [float(v) for v in parts])
            except ValueError:
                continue  # header line
        if not rows:
            raise ValueError(f"no coordinates found in {path}")
        n = len(rows)
        return cls(
            rows,
            strands=strands,
            status=np.full(n, int(Status.MANUAL), np.uint8),
            confidence=np.ones(n, np.float32),
            meta={"source": f"csv:{Path(path).name}"},
        )
