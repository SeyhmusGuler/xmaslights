"""Read-only health check of the controller: what it is, how it is set up, what would get in the way."""

from __future__ import annotations

import re

from .config import Project
from .controller import Controller, WledError

__all__ = ["run_doctor", "inspect_controller"]


def inspect_controller(project: Project, controller: Controller) -> list[tuple[str, str]]:
    """Return (level, message) pairs; level is 'ok', 'note' or 'problem'.  Sends nothing that changes the LEDs."""
    out: list[tuple[str, str]] = []

    def add(level: str, msg: str) -> None:
        out.append((level, msg))

    where = controller.wled.base
    try:
        info = controller.wled.info()
    except WledError as e:
        add("problem", f"{e}")
        add("note", "Check the address in tree.toml, that the controller is powered, and that this computer is on the same network.")
        return out
    try:
        cfg = controller.wled.cfg()
        state = controller.wled.state()
        effects = controller.wled.effects()
    except WledError as e:
        add("problem", f"the controller answered at {where} but a follow-up request failed: {e}")
        return out

    ver = str(info.get("ver", "?"))
    kind = "simulated controller" if info.get("sim") else "WLED"
    add("ok", f"{kind} {ver} '{info.get('name', '')}' answering at {where}")
    m = re.match(r"(\d+)\.(\d+)", ver)
    major = int(m.group(1)) if m else 0
    if m and major < 16:
        add("note", f"WLED {ver} predates 16.0: live streaming works, but replaying baked loops on the controller needs 16.0 or newer.")

    leds = info.get("leds", {})
    count = int(leds.get("count", 0))
    if count == project.leds:
        add("ok", f"{count} LEDs, matching tree.toml")
    else:
        add("problem", f"the controller is set up for {count} LEDs but tree.toml says {project.leds}")
    outputs = cfg.get("hw", {}).get("led", {}).get("ins", [])
    lengths = [int(o.get("len", 0)) for o in outputs]
    for o in outputs:
        pins = ",".join(str(p) for p in o.get("pin", []))
        add("ok", f"  output on GPIO {pins}: LEDs {o.get('start', 0)}..{o.get('start', 0) + o.get('len', 0) - 1}")
    if lengths and lengths != list(project.strands):
        add("note", f"outputs have lengths {lengths} but tree.toml lists strands {list(project.strands)}; "
                    "strands should match the outputs so LEDs are never interpolated across two separate wires")

    live = cfg.get("if", {}).get("live", {})
    if not live.get("en", True):
        add("problem", "'Receive UDP realtime' is switched off (Config > Sync Interfaces): streamed frames will be ignored")
    else:
        add("ok", f"realtime input enabled; falls back to its own preset {int(live.get('timeout', 25)) / 10:g} s after frames stop")
    if live.get("mso"):
        add("problem", "'Use main segment only' is on: streamed frames are confined to one segment")
    if not live.get("no-gc", True):
        add("note", "'Disable realtime gamma correction' is unticked, so the controller applies gamma on top of xmaslights' own: "
                    "colours will come out too dark. Tick it, or set gamma = 1.0 in tree.toml.")
    if live.get("maxbri"):
        add("note", "'Force max brightness' is on: the controller's own brightness slider does not affect streamed frames")
    if int(state.get("lor", 0)):
        add("problem", "live override is active on the controller: it is ignoring streamed frames (turn it off in the WLED UI)")
    if int(state.get("ledmap", 0)) and live.get("rlm", True):
        add("note", f"LED map {state.get('ledmap')} is active and applies to streamed frames too: LED indexes will be remapped")

    bri = int(state.get("bri", 0))
    if not state.get("on", True):
        add("note", "the controller is switched off; streaming switches the LEDs on at its last brightness")
    if not live.get("maxbri") and bri < 255:
        add("note", f"the controller's own brightness is {bri}/255 and scales everything xmaslights sends; "
                    "set it to 255 and use xmaslights' brightness for the full range")
    maxpwr = int(cfg.get("hw", {}).get("led", {}).get("maxpwr", 0))
    if maxpwr:
        add("note", f"brightness limiter set to {maxpwr} mA: bright frames get dimmed automatically, and the whole-tree flash used for mapping will look dimmer than the coded frames")
    fps = cfg.get("hw", {}).get("led", {}).get("fps")
    if fps:
        add("ok", f"target refresh rate {fps} fps" + ("" if int(fps) >= 40 else " (raise it for smoother playback of baked loops)"))

    if any(str(e).strip().lower() == "image" for e in effects):
        add("ok", "'Image' effect present: baked loops can be replayed by the controller on its own")
    else:
        add("note", "this build has no 'Image' effect, so baked loops cannot be replayed on the controller (needs a standard WLED 16 build)")
    gc = cfg.get("light", {}).get("gc", {})
    add("ok", f"effect gamma: {gc.get('col', '?')} (baked loops are prepared for this value)")
    fs = info.get("fs", {})
    if fs.get("t"):
        add("ok", f"filesystem: {fs.get('u', 0)} of {fs.get('t')} kB used, {int(fs['t']) - int(fs.get('u', 0))} kB free for loops")
    boot = int(leds.get("bootps", 0))
    add("ok", f"boot preset: {boot}" if boot else "no boot preset set (the controller starts with its default effect)")
    add("note", "Pixel streaming (DDP, UDP port %d) cannot be checked without lighting LEDs; try 'xmaslights play \"Axes check\" --seconds 5'." % controller.ddp_port)
    return out


def run_doctor(project: Project, out=print) -> int:
    controller = Controller.from_project(project)
    try:
        results = inspect_controller(project, controller)
    finally:
        controller.close()
    marks = {"ok": "  ok     ", "note": "  note   ", "problem": "  PROBLEM"}
    for level, msg in results:
        out(f"{marks.get(level, '         ')} {msg}")
    problems = sum(1 for level, _ in results if level == "problem")
    out("")
    out(f"{problems} problem(s) found" if problems else "no problems found")
    return 1 if problems else 0
