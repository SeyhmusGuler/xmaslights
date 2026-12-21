"""The whole mapping job: videos in, layout.json out.

On disk, inside the project's captures/ folder:

    sequence.json        the flash code that was on the tree when filming
    *.mp4 / *.mov ...    the videos you copied in
    decoded/             per video and viewpoint: what was identified (.json) and a reference frame (.jpg)
    report.json          how the last solve went
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import Project
from ..layout import Layout, Status
from .decode import DecodeSettings, View, decode_video
from .fill import fill
from .orient import TreeFrame, orient
from .sequence import Sequence
from .solve import Reconstruction, SolveError, solve

__all__ = ["MapResult", "build_layout", "sequence_for", "find_videos", "decode_project", "load_views", "solve_project", "VIDEO_SUFFIXES"]

VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".3gp")


@dataclass
class MapResult:
    layout: Layout
    reconstruction: Reconstruction
    frame: TreeFrame
    report: dict


def build_layout(views: list[View], n_leds: int, strands: list[int], *, focal: float | None = None,
                 fov_deg: float | None = None, seed: int = 0, log=None) -> MapResult:
    """Solve, orient and fill.  Raises SolveError when the views do not determine a layout."""
    rec = solve(views, focal=focal, fov_deg=fov_deg, seed=seed, log=log)
    frame = orient(rec, views)
    known, quality = {}, {}
    for led, X in rec.points.items():
        if not 0 <= led < n_leds:
            continue
        known[led] = frame.apply(X)
        n_views = len(rec.seen_by.get(led, []))
        q = 0.5 + 0.1 * max(n_views - 2, 0) + 0.3 * min(rec.angle_deg.get(led, 0.0), 15.0) / 15.0
        quality[led] = float(np.clip(q - 0.1 * min(rec.error_px.get(led, 0.0), 3.0) / 3.0, 0.5, 1.0))
    single = {}
    for led, (v, ray) in rec.single.items():
        if 0 <= led < n_leds:
            single[led] = (frame.apply(rec.camera_center(v)), frame.direction(ray))
    xyz, status, conf, fill_notes = fill(n_leds, strands, known, single, quality)
    # floor level comes from LEDs that were actually measured; estimated ones may not drag it down
    measured_z = xyz[status == int(Status.TRIANGULATED), 2]
    lift = float(measured_z.min()) if len(measured_z) else float(xyz[:, 2].min())
    xyz[:, 2] = np.maximum(xyz[:, 2] - lift, 0.0)
    cameras = []
    for v in sorted(rec.cams):
        c = frame.apply(rec.camera_center(v))
        c[2] -= lift
        fwd = frame.direction(rec.cams[v][0].T @ [0.0, 0.0, 1.0])
        cameras.append({"view": int(v), "source": views[v].source, "position": [round(float(x), 3) for x in c],
                        "forward": [round(float(x), 3) for x in fwd]})
    counts = {s.name.lower(): int((status == int(s)).sum()) for s in Status if (status == int(s)).any()}
    notes = list(frame.notes) + list(fill_notes)
    used = set(rec.cams)
    view_rows = []
    for i, v in enumerate(views):
        view_rows.append({
            "index": i,
            "source": v.source,
            "stretch": v.index,
            "leds_identified": int(len(v.leds)),
            "used": i in used,
            "fit_px": round(rec.view_rms.get(i, 0.0), 2) if i in used else None,
            "problem": rec.skipped_views.get(i) or v.stats.get("problem"),
        })
    if len(used) < 3:
        notes.append(f"only {len(used)} viewpoints could be used; three or more, well spread, give a far better result")
    measured = counts.get("triangulated", 0)
    if measured < 0.5 * n_leds:
        notes.append(f"only {measured} of {n_leds} LEDs were measured from two or more viewpoints; the rest are estimates")
    report = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "leds": n_leds,
        "counts": counts,
        "views": view_rows,
        "fov_deg": round(rec.fov_deg, 1),
        "focal_px": round(rec.focal, 1),
        "typical_fit_px": round(float(np.median(list(rec.error_px.values()) or [0.0])), 2),
        "sightings_dropped": rec.dropped,
        "orientation": frame.info,
        "notes": notes,
        "log": rec.log,
    }
    layout = Layout(xyz, strands=strands, status=status, confidence=conf,
                    meta={"source": "mapped", "created": report["created"], "cameras": cameras,
                          "fov_deg": report["fov_deg"], "counts": counts, "notes": notes})
    return MapResult(layout, rec, frame, report)


def flat_layout(view: View, n_leds: int, strands: list[int]) -> MapResult:
    """A layout from ONE viewpoint: every LED where the camera saw it, as a flat picture standing upright.

    No depth at all, so it is no use on a tree, but for lights lying on a floor or pinned to a wall it is a
    usable map from a single clip, and a quick way to try patterns before filming properly.
    Picture-right is +x, picture-up is +z, and everything sits at y = 0.
    """
    if len(view.leds) < 8:
        raise SolveError(f"only {len(view.leds)} LEDs were identified in this viewpoint; too few for a layout")
    px = np.asarray(view.xy, np.float64)
    half = max(float(np.ptp(px[:, 0])) / 2.0, 1e-6)
    cx = float(px[:, 0].min() + px[:, 0].max()) / 2.0
    bottom = float(px[:, 1].max())
    known = {}
    for led, p in zip(view.leds, px):
        if 0 <= int(led) < n_leds:
            known[int(led)] = np.array([(p[0] - cx) / half, 0.0, (bottom - p[1]) / half])
    quality = {int(led): float(np.clip(q, 0.5, 1.0)) for led, q in zip(view.leds, view.quality)}
    xyz, status, conf, notes = fill(n_leds, strands, known, None, quality, tree_like=False)
    xyz[:, 1] = 0.0
    xyz[:, 2] = np.maximum(xyz[:, 2], 0.0)
    status[status == int(Status.TRIANGULATED)] = int(Status.SINGLE_VIEW)
    counts = {s.name.lower(): int((status == int(s)).sum()) for s in Status if (status == int(s)).any()}
    notes = ["flat layout from one viewpoint: positions are as the camera saw them, with no depth"] + list(notes)
    report = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "leds": n_leds,
        "counts": counts,
        "views": [{"index": 0, "source": view.source, "stretch": view.index, "leds_identified": int(len(view.leds)),
                   "used": True, "fit_px": None, "problem": view.stats.get("problem")}],
        "notes": notes,
        "log": [],
    }
    layout = Layout(xyz, strands=strands, status=status, confidence=conf,
                    meta={"source": "mapped", "created": report["created"], "flat": True, "counts": counts, "notes": notes})
    return MapResult(layout, None, None, report)


def flat_project(project: Project, views: list[View] | None = None, *, save: bool = True) -> MapResult:
    """flat_layout() from the viewpoint that identified the most LEDs."""
    views = load_views(project) if views is None else views
    if not views:
        raise SolveError("no decoded viewpoints yet; run 'xmaslights map decode' on a video first")
    best = max(views, key=lambda v: len(v.leds))
    result = flat_layout(best, project.leds, project.strands)
    if save:
        path = project.layout_path
        if path.is_file():
            path.replace(path.with_name(path.stem + ".previous" + path.suffix))
        result.layout.save(path)
        (project.captures_dir / "report.json").write_text(json.dumps(result.report, indent=1), encoding="utf-8")
    return result


# ------------------------------------------------------------------- project
def sequence_for(project: Project, slot_ms: float | None = None, color=None) -> Sequence:
    """The flash code for this project: the saved one if there is one, else the standard one for its LED count."""
    path = project.captures_dir / "sequence.json"
    if slot_ms is None and color is None and path.is_file():
        try:
            seq = Sequence.load(path)
            if seq.n_leds == project.leds:
                return seq
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass
    return Sequence.for_leds(project.leds, slot_ms=slot_ms or 200.0, color=color or "#00ff00")


def find_videos(project: Project) -> list[Path]:
    d = project.captures_dir
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)


def _decoded_dir(project: Project) -> Path:
    return project.captures_dir / "decoded"


def decode_project(project: Project, videos=None, *, force: bool = False, settings: DecodeSettings | None = None,
                   log=None) -> list[View]:
    """Decode every video in captures/ (or the given ones); results are cached next to them."""
    say = log or (lambda m: None)
    seq = sequence_for(project)
    videos = [Path(v) for v in videos] if videos else find_videos(project)
    out_dir = _decoded_dir(project)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_views: list[View] = []
    for video in videos:
        marker = out_dir / f"{video.stem}.done"
        cached = sorted(out_dir.glob(f"{video.stem}_view*.json"))
        if not force and marker.is_file() and marker.stat().st_mtime >= video.stat().st_mtime:
            views = [View.load(p) for p in cached]
            say(f"{video.name}: already decoded ({len(views)} viewpoint(s), {sum(len(v.leds) for v in views)} sightings)")
            all_views += views
            continue
        for p in cached:
            p.unlink()
        say(f"{video.name}: decoding...")
        t0 = time.perf_counter()
        try:
            views = decode_video(video, seq, settings=settings, progress=lambda m, name=video.name: say(f"  {name}: {m}"),
                                 ref_dir=out_dir)
        except (RuntimeError, FileNotFoundError) as e:
            say(f"{video.name}: {e}")
            continue
        for v in views:
            v.save(out_dir / f"{video.stem}_view{v.index}.json")
        marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
        if not views:
            say(f"{video.name}: no usable stretch found (needs the camera held still for a full cycle of {seq.cycle_s:.1f} s)")
        else:
            got = ", ".join(str(len(v.leds)) for v in views)
            say(f"{video.name}: {len(views)} viewpoint(s) with {got} LEDs identified, in {time.perf_counter() - t0:.0f} s")
        all_views += views
    return all_views


def load_views(project: Project) -> list[View]:
    d = _decoded_dir(project)
    if not d.is_dir():
        return []
    return [View.load(p) for p in sorted(d.glob("*_view*.json"))]


def solve_project(project: Project, views: list[View] | None = None, *, focal: float | None = None,
                  fov_deg: float | None = None, save: bool = True, log=None) -> MapResult:
    views = load_views(project) if views is None else views
    usable = [v for v in views if len(v.leds) >= 8]
    if len(usable) < 2:
        raise SolveError(
            f"need at least two viewpoints with LEDs identified; have {len(usable)}. "
            "Film the flashing tree from a few different spots and put the videos in the captures folder."
        )
    result = build_layout(usable, project.leds, project.strands, focal=focal, fov_deg=fov_deg, log=log)
    if save:
        path = project.layout_path
        if path.is_file():
            path.replace(path.with_name(path.stem + ".previous" + path.suffix))
        result.layout.save(path)
        (project.captures_dir / "report.json").write_text(json.dumps(result.report, indent=1), encoding="utf-8")
    return result
