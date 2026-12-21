"""The app's two bigger jobs: mapping the tree, and installing loops on the controller."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import traceback

import numpy as np

from .. import patterns as P
from ..layout import Layout

ZERO_ADJUST = {"lean_side": 0.0, "lean_front": 0.0, "turn": 0.0, "shift_side": 0.0, "shift_front": 0.0}


def _rot(axis: str, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def adjusted_layout(base: Layout, adjust: dict) -> Layout:
    """Apply the alignment sliders to a layout: lean, turn about the trunk, slide sideways."""
    R = _rot("z", adjust.get("turn", 0.0)) @ _rot("x", adjust.get("lean_front", 0.0)) @ _rot("y", adjust.get("lean_side", 0.0))
    xyz = base.xyz.astype(np.float64) @ R.T
    xyz[:, 0] += adjust.get("shift_side", 0.0)
    xyz[:, 1] += adjust.get("shift_front", 0.0)
    xyz[:, 2] -= xyz[:, 2].min()
    return base.with_xyz(xyz)


class Features:
    """Mixed into App.  Every cmd_* method answers one browser command."""

    # ------------------------------------------------------------------ jobs
    def _job(self, name: str, state: str, text: str = "") -> None:
        self.jobs[name] = {"name": name, "state": state, "text": text, "time": time.time()}
        self.broadcast_soon({"type": "job", **self.jobs[name]})

    def _start_job(self, name: str, work) -> bool:
        if self.jobs.get(name, {}).get("state") == "running":
            return False
        self._job(name, "running", "starting...")

        def say(text: str) -> None:
            self._job(name, "running", text)
            self.log(text)

        def run() -> None:
            try:
                done = work(say)
                self._job(name, "done", done or "finished")
            except Exception as e:  # noqa: BLE001 - shown to the user
                self.log(traceback.format_exc(limit=3), "error")
                self._job(name, "failed", str(e) or type(e).__name__)

        threading.Thread(target=run, name=f"xmaslights-{name}", daemon=True).start()
        return True

    async def _in_thread(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    # ----------------------------------------------------------------- loops
    def loops_json(self) -> dict:
        from ..bake import deploy
        from ..controller import WledError

        out = {"type": "loops", "reachable": False, "items": [], "used_kb": 0, "total_kb": 0, "image": False,
               "cycle_seconds": 0, "cycle_boot": False, "error": None}
        if self.controller is None:
            out["error"] = "no controller configured"
            return out
        wled = self.controller.wled
        try:
            out["used_kb"], out["total_kb"] = wled.filesystem()
            out["reachable"] = True
            out["image"] = wled.effect_id("Image") is not None
            out["items"] = [it for it in deploy.installed(wled) if it["file"] != deploy.loop_file_name("mapping flash")]
            rot = deploy.rotation(wled)
            if rot:
                out["cycle_seconds"] = rot["seconds_each"]
                out["cycle_boot"] = rot["boot"]
        except (WledError, deploy.DeployError) as e:
            out["error"] = str(e)
        return out

    async def cmd_loops(self, msg: dict) -> None:
        await self.broadcast(await self._in_thread(self.loops_json))

    def _refresh_loops(self) -> None:
        self.broadcast_soon(self.loops_json())

    def cmd_loop_install(self, msg: dict) -> None:
        from ..bake import deploy

        pat = self.engine.pattern
        if pat is None or not pat.slug or self.controller is None:
            self.log("Pick a pattern first.", "error")
            return
        fresh = P.get(pat.slug)(**pat.values_json())  # a separate copy, so baking does not disturb the preview
        seconds = float(msg["seconds"]) if msg.get("seconds") else None
        fps = float(msg.get("fps") or 25.0)
        boot = bool(msg.get("boot"))
        brightness = self.engine.brightness

        def work(say):
            if self.engine.live:
                self.engine.set_live(False)  # otherwise the stream would keep covering up the loop
                say("stopped sending from this computer so the controller can show the loop")
            result = deploy.bake_and_install(self.project, self.controller.wled, fresh, seconds=seconds, fps=fps,
                                             brightness=brightness, boot=boot, log=say)
            self._refresh_loops()
            self.broadcast_soon(self.state_json())
            return (f"'{result['title']}' is on the controller: {result['seconds']:g} s loop, {result['bytes'] // 1000} kB."
                    + (" It will start by itself at power-up." if boot else ""))

        self._start_job("install", work)

    async def cmd_loop_remove(self, msg: dict) -> None:
        from ..bake import deploy

        await self._in_thread(deploy.remove, self.controller.wled, str(msg.get("file", "")))
        await self.cmd_loops({})

    async def cmd_loop_play(self, msg: dict) -> None:
        if self.engine.live:
            self.engine.set_live(False)
        wled = self.controller.wled

        def go():
            wled.post_state({"live": False})
            wled.apply_preset(int(msg.get("preset", 0)))

        await self._in_thread(go)

    async def cmd_loop_boot(self, msg: dict) -> None:
        await self._in_thread(self.controller.wled.set_boot_preset, int(msg.get("preset", 0)))
        await self.cmd_loops({})

    async def cmd_loop_cycle(self, msg: dict) -> None:
        from ..bake import deploy

        if self.engine.live and float(msg.get("seconds", 0)) > 0:
            self.engine.set_live(False)
        await self._in_thread(lambda: deploy.set_playlist(self.controller.wled, float(msg.get("seconds", 0))))
        await self.cmd_loops({})

    # --------------------------------------------------------------- mapping
    def mapping_json(self) -> dict:
        from ..mapping.pipeline import find_videos, load_views, sequence_for

        project = self.project
        seq = sequence_for(project)
        decoded_dir = project.captures_dir / "decoded"
        videos = []
        for v in find_videos(project):
            videos.append({"name": v.name, "mb": round(v.stat().st_size / 1e6, 1),
                           "decoded": (decoded_dir / f"{v.stem}.done").is_file()})
        try:
            views = [{"source": v.source, "index": v.index, "leds": int(len(v.leds)), "problem": v.stats.get("problem")}
                     for v in load_views(project)]
        except (OSError, ValueError, KeyError):
            views = []
        report = None
        rp = project.captures_dir / "report.json"
        if rp.is_file():
            try:
                report = json.loads(rp.read_text(encoding="utf-8"))
                report.pop("log", None)
            except (OSError, json.JSONDecodeError):
                report = None
        return {
            "type": "mapping",
            "captures_dir": str(project.captures_dir),
            "saved": project.saved,
            "videos": videos,
            "views": views,
            "report": report,
            "flashing": self.flashing,
            "sequence": {"bits": seq.codebook.n_bits, "slot_ms": seq.slot_ms, "cycle_s": round(seq.cycle_s, 2)},
            "adjust": self.adjust,
            "layout_kind": self.layout.kind,
        }

    async def cmd_mapping(self, msg: dict) -> None:
        await self.broadcast(await self._in_thread(self.mapping_json))

    async def cmd_flash(self, msg: dict) -> None:
        from ..mapping.pipeline import sequence_for

        on = bool(msg.get("on"))
        if on and not self.flashing:
            if self.controller is None:
                self.log("No controller is configured.", "error")
                return
            seq = sequence_for(self.project)
            if self.project.saved:
                seq.save(self.project.captures_dir / "sequence.json")
            self._live_before_flash = self.engine.live
            t0 = time.monotonic()
            self.engine.set_override(lambda now: seq.frame_at(now - t0), fps=seq.stream_fps)
            self.engine.set_live(True)
            self.flashing = True
        elif not on and self.flashing:
            self.engine.set_override(None)
            self.engine.set_live(bool(getattr(self, "_live_before_flash", False)))
            self.flashing = False
        await self.cmd_mapping({})

    def cmd_map_run(self, msg: dict) -> None:
        from ..mapping.pipeline import decode_project, load_views, solve_project

        force = bool(msg.get("force"))

        def work(say):
            decode_project(self.project, force=force, log=say)
            result = solve_project(self.project, load_views(self.project), log=say)
            self._load_layout(self.project.load_layout())
            self.broadcast_soon(self.mapping_json())
            c = result.report["counts"]
            return (f"Layout saved: {c.get('triangulated', 0)} LEDs measured, "
                    f"{sum(v for k, v in c.items() if k != 'triangulated')} estimated.")

        if not self._start_job("mapping", work):
            self.log("Mapping is already running.", "error")

    def _load_layout(self, layout: Layout) -> None:
        self.base_layout = layout
        self.adjust = dict(ZERO_ADJUST)
        self.layout = layout
        self.engine.set_layout(layout)
        self.broadcast_soon(self.layout_json())

    async def cmd_align(self, msg: dict) -> None:
        for key in ZERO_ADJUST:
            if key in msg:
                limit = 1.0 if key.startswith("shift") else 180.0
                self.adjust[key] = float(min(max(float(msg[key]), -limit), limit))
        self.layout = adjusted_layout(self.base_layout, self.adjust)
        self.engine.set_layout(self.layout)
        await self.broadcast(self.layout_json())
        await self.broadcast({"type": "adjust", "adjust": self.adjust})

    async def cmd_align_reset(self, msg: dict) -> None:
        await self.cmd_align(dict(ZERO_ADJUST))

    async def cmd_align_save(self, msg: dict) -> None:
        if not self.project.saved:
            self.log("This is a temporary project (no tree.toml), so there is nowhere to save the layout.", "error")
            return
        lay = self.layout
        history = list(lay.meta.get("adjustments", []))
        if any(abs(v) > 1e-9 for v in self.adjust.values()):
            history.append({k: round(v, 4) for k, v in self.adjust.items()})
        lay = lay.with_xyz(lay.xyz, meta={**lay.meta, "adjustments": history})
        path = self.project.layout_path
        await self._in_thread(lay.save, path)
        self._load_layout(lay)
        await self.broadcast({"type": "adjust", "adjust": self.adjust})
        self.log(f"Saved {path}")
