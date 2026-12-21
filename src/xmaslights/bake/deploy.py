"""Putting a baked loop on the controller so it plays with no computer attached.

WLED 16's "Image" effect replays a GIF from the controller's own storage.  On
a plain strip, when the GIF has exactly as many pixels as the segment has
LEDs, pixel k (counted row by row) drives LED k.  So a loop becomes:

    1. a GIF of width x height = number of LEDs, one frame per animation frame
    2. uploaded to the controller's filesystem
    3. a preset that runs the Image effect on that file (the file name goes in
       the segment's name field)
    4. optionally: that preset loaded at power-up, or a playlist of several
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..color import to_u8
from ..controller.wled import WledClient, WledError
from .gif import encode_gif
from .loop import Baked

__all__ = ["gif_shape", "encode_loop", "fit_loop", "DeployError", "install", "installed", "remove", "set_playlist", "rotation",
           "LOOP_PREFIX", "PLAYLIST_NAME", "loop_file_name"]

GIF_MAX_SIDE = 320  # limit of the decoder inside WLED
LOOP_PREFIX = "xl-"
PRESET_PREFIX = "xl: "
PLAYLIST_NAME = "xl: all loops"
FIRST_PRESET_ID = 101
SAFETY_BYTES = 24_000  # leave room for the controller's own files to grow


class DeployError(RuntimeError):
    pass


def gif_shape(n_leds: int) -> tuple[int, int]:
    """Width and height with width * height == n_leds, both within the decoder's limit, as wide as possible."""
    for total in (n_leds, n_leds + 1):  # WLED tolerates one pixel too many (it ignores the last)
        for h in range(1, GIF_MAX_SIDE + 1):
            if total % h == 0 and total // h <= GIF_MAX_SIDE:
                return total // h, h
    raise DeployError(f"{n_leds} LEDs cannot be arranged as a GIF of at most {GIF_MAX_SIDE} x {GIF_MAX_SIDE} pixels")


def loop_file_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "loop"
    return f"{LOOP_PREFIX}{slug[:20]}.gif"  # WLED keeps 32 characters of a segment name


def encode_loop(baked: Baked, *, brightness: float = 1.0, project_gamma: float = 2.2, device_gamma: float = 2.2,
                colors: int = 128, every: int = 1) -> bytes:
    """Encode a baked loop as the GIF the controller will replay.

    The controller applies its own gamma to effects, so the GIF holds display colours, adjusted so that the
    LEDs end up at the same duty cycle the live stream would have given them.  'every' keeps one frame in
    that many (and lengthens the delay to match), to shrink the file.
    """
    n = baked.frames.shape[1]
    w, h = gif_shape(n)
    frames = baked.frames[::every]
    delay = baked.delay_cs * every
    exponent = float(project_gamma) / max(float(device_gamma), 1.0)
    out = []
    pad = w * h - n
    for f in frames:
        v = np.clip(f * float(brightness), 0.0, 1.0) ** exponent
        px = to_u8(v)
        if pad:
            px = np.vstack([px, np.zeros((pad, 3), np.uint8)])
        out.append(px)
    return encode_gif(out, w, h, delay, max_colors=colors)


@dataclass
class Fitted:
    data: bytes
    colors: int
    fps: float
    frames: int
    seconds: float
    reduced: list[str]


def fit_loop(baked: Baked, max_bytes: int, **encode_kw) -> Fitted:
    """Encode at the best quality that fits in max_bytes: fewer colours first, then fewer frames per second."""
    reduced: list[str] = []
    attempts = [(128, 1), (64, 1), (32, 1), (64, 2), (32, 2), (32, 3), (16, 3), (16, 4)]
    last = None
    for colors, every in attempts:
        if baked.delay_cs * every > 20:
            continue  # slower than 5 frames per second is not worth showing
        data = encode_loop(baked, colors=colors, every=every, **encode_kw)
        frames = len(baked.frames[::every])
        last = Fitted(data, colors, 100.0 / (baked.delay_cs * every), frames, frames * baked.delay_cs * every / 100.0, list(reduced))
        if len(data) <= max_bytes:
            return last
        reduced.append(f"{colors} colours at {last.fps:.0f} fps needs {len(data) // 1000} kB")
    size = len(last.data) // 1000 if last else 0
    raise DeployError(
        f"this loop does not fit: even at the lowest quality it needs {size} kB and {max_bytes // 1000} kB is free. "
        "Make it shorter, or remove another loop from the controller."
    )


# ------------------------------------------------------------- on the controller
def _image_effect(wled: WledClient) -> int:
    fx = wled.effect_id("Image")
    if fx is None:
        info = wled.info()
        raise DeployError(
            f"this controller (WLED {info.get('ver', '?')}) has no 'Image' effect, so it cannot replay loops. "
            "It needs a standard WLED 16.0 or newer build."
        )
    return fx


def installed(wled: WledClient) -> list[dict]:
    """Loops this tool has put on the controller: [{file, size, preset, name, boot}]."""
    files = {f["name"].lstrip("/"): int(f.get("size", 0)) for f in wled.list_files()}
    presets = wled.presets()
    boot = int(wled.info().get("leds", {}).get("bootps", 0))
    out = []
    for name, size in sorted(files.items()):
        if not (name.startswith(LOOP_PREFIX) and name.endswith(".gif")):
            continue
        pid, pname = None, None
        for key, p in presets.items():
            segs = p.get("seg") if isinstance(p, dict) else None
            if isinstance(segs, list) and any(isinstance(s, dict) and s.get("n") == name for s in segs):
                pid, pname = int(key), p.get("n")
                break
        out.append({"file": name, "size": size, "preset": pid, "name": pname, "boot": pid is not None and pid == boot})
    return out


def _free_preset_id(presets: dict, name: str) -> int:
    for key, p in presets.items():
        if isinstance(p, dict) and p.get("n") == name and key.isdigit() and int(key) > 0:
            return int(key)
    used = {int(k) for k in presets if k.isdigit()}
    for pid in range(FIRST_PRESET_ID, 250):
        if pid not in used:
            return pid
    raise DeployError("no free preset number left on the controller")


def free_bytes(wled: WledClient, replacing: str | None = None) -> int:
    used_kb, total_kb = wled.filesystem()
    free = (total_kb - used_kb) * 1000 - SAFETY_BYTES
    if replacing:
        for f in wled.list_files():
            if f["name"].lstrip("/") == replacing:
                free += int(f.get("size", 0))
    return max(free, 0)


def install(wled: WledClient, data: bytes, title: str, n_leds: int, *, boot: bool = False, play_now: bool = True) -> dict:
    """Upload a loop and create (or replace) its preset.  Returns what was done."""
    fx = _image_effect(wled)
    info = wled.info()
    count = int(info.get("leds", {}).get("count", 0))
    if count != n_leds:
        raise DeployError(f"the loop was made for {n_leds} LEDs but the controller is set up for {count}")
    file_name = loop_file_name(title)
    free = free_bytes(wled, replacing=file_name)
    if len(data) > free:
        raise DeployError(f"the loop is {len(data) // 1000} kB but only {free // 1000} kB is free on the controller")
    wled.upload(file_name, data)
    listed = {f["name"].lstrip("/"): int(f.get("size", 0)) for f in wled.list_files()}
    if listed.get(file_name) != len(data):
        raise DeployError(f"upload of {file_name} did not arrive intact (controller reports {listed.get(file_name)} of {len(data)} bytes)")
    state = wled.state()
    extra = max(len(state.get("seg", [])) - 1, 0)
    segments = [{"id": 0, "start": 0, "stop": n_leds, "grp": 1, "spc": 0, "of": 0, "on": True, "frz": False, "bri": 255,
                 "n": file_name, "fx": fx, "sx": 128, "ix": 0, "pal": 0, "sel": True, "rev": False, "mi": False}]
    segments += [{"id": k + 1, "stop": 0} for k in range(extra)]  # remove any other segments
    preset_name = (PRESET_PREFIX + title)[:32]
    pid = _free_preset_id(wled.presets(), preset_name)
    wled.save_preset(pid, preset_name, {"on": True, "mainseg": 0, "seg": segments}, boot=boot)
    stored = wled.presets().get(str(pid), {})
    if not isinstance(stored, dict) or not any(s.get("n") == file_name for s in stored.get("seg", []) if isinstance(s, dict)):
        raise DeployError(f"the controller did not keep preset {pid}; try again")
    _refresh_playlist(wled)  # a new loop joins the rotation, if there is one
    if play_now:
        wled.post_state({"live": False})
        wled.apply_preset(pid)
    return {"file": file_name, "bytes": len(data), "preset": pid, "preset_name": preset_name, "boot": boot,
            "free_after_kb": max(free - len(data), 0) // 1000}


def _playlist_preset(presets: dict) -> tuple[int, dict] | None:
    for key, p in presets.items():
        if isinstance(p, dict) and p.get("n") == PLAYLIST_NAME and key.isdigit():
            return int(key), p
    return None


def rotation(wled: WledClient) -> dict | None:
    """The rotation through all loops, if one is set up: {preset, seconds_each, boot}."""
    found = _playlist_preset(wled.presets())
    if found is None:
        return None
    pid, p = found
    dur = p.get("playlist", {}).get("dur", [0])
    seconds = (dur[0] if isinstance(dur, list) and dur else 0) / 10.0
    return {"preset": pid, "seconds_each": seconds, "boot": int(wled.info().get("leds", {}).get("bootps", 0)) == pid}


def _refresh_playlist(wled: WledClient) -> None:
    """Keep an existing rotation in step with the loops that are installed."""
    found = _playlist_preset(wled.presets())
    if found is None:
        return
    pid, p = found
    ids = [item["preset"] for item in installed(wled) if item["preset"]]
    dur = p.get("playlist", {}).get("dur", [3000])
    tenths = int(dur[0]) if isinstance(dur, list) and dur else 3000
    if len(ids) < 2:
        wled.delete_preset(pid)
        if int(wled.info().get("leds", {}).get("bootps", 0)) == pid:
            wled.set_boot_preset(ids[0] if ids else 0)
        return
    body = {"playlist": {"ps": ids, "dur": [tenths] * len(ids), "transition": [7] * len(ids), "repeat": 0, "end": 0, "r": False}, "on": True}
    wled.save_preset(pid, PLAYLIST_NAME, body)


def remove(wled: WledClient, file_name: str) -> None:
    for item in installed(wled):
        if item["file"] == file_name:
            if item["preset"]:
                wled.delete_preset(item["preset"])
                if item["boot"]:
                    wled.set_boot_preset(0)
            wled.delete_file(file_name)
            _refresh_playlist(wled)
            return
    raise DeployError(f"{file_name} is not on the controller")


def set_playlist(wled: WledClient, seconds_each: float, *, boot: bool = True, play_now: bool = True) -> dict | None:
    """Make (or remove, with seconds_each <= 0) a playlist that cycles through every installed loop."""
    presets = wled.presets()
    existing = next((int(k) for k, p in presets.items() if isinstance(p, dict) and p.get("n") == PLAYLIST_NAME and k.isdigit()), None)
    ids = [item["preset"] for item in installed(wled) if item["preset"]]
    if seconds_each <= 0 or len(ids) < 2:
        if existing:
            wled.delete_preset(existing)
            if int(wled.info().get("leds", {}).get("bootps", 0)) == existing:
                wled.set_boot_preset(ids[0] if ids else 0)
        return None
    pid = existing or _free_preset_id(presets, PLAYLIST_NAME)
    tenths = int(round(seconds_each * 10))
    body = {"playlist": {"ps": ids, "dur": [tenths] * len(ids), "transition": [7] * len(ids), "repeat": 0, "end": 0, "r": False}, "on": True}
    wled.save_preset(pid, PLAYLIST_NAME, body, boot=boot)
    if play_now:
        wled.post_state({"live": False})
        wled.apply_preset(pid)
    return {"preset": pid, "loops": len(ids), "seconds_each": seconds_each, "boot": boot}


def device_gamma(wled: WledClient) -> float:
    """The gamma the controller applies to effects (1.0 if it applies none)."""
    try:
        gc = wled.cfg().get("light", {}).get("gc", {})
        return float(gc.get("col", gc.get("val", 2.2)) or 1.0)
    except (WledError, TypeError, ValueError):
        return 2.2


def bake_and_install(project, wled: WledClient, pattern, *, title: str | None = None, seconds: float | None = None,
                     fps: float = 25.0, brightness: float | None = None, boot: bool = False, play_now: bool = True,
                     log=None) -> dict:
    """Render 'pattern' as a loop sized to fit the controller's free space, install it, and keep a copy in bakes/."""
    from .loop import render_loop

    say = log or (lambda m: None)
    layout = project.load_layout()
    title = title or pattern.name
    _image_effect(wled)  # fail early, before spending time rendering
    say(f"rendering '{title}'...")
    baked = render_loop(pattern, layout, seconds=seconds, fps=fps)
    file_name = loop_file_name(title)
    free = free_bytes(wled, replacing=file_name)
    bri = project.output.brightness if brightness is None else float(brightness)
    say(f"{len(baked.frames)} frames ({baked.seconds:.1f} s); encoding to fit {free // 1000} kB of free space...")
    fitted = fit_loop(baked, free, brightness=bri, project_gamma=project.output.gamma, device_gamma=device_gamma(wled))
    for line in fitted.reduced:
        say(f"  too big: {line}")
    say(f"uploading {len(fitted.data) // 1000} kB...")
    result = install(wled, fitted.data, title, layout.n, boot=boot, play_now=play_now)
    try:
        project.bakes_dir.mkdir(parents=True, exist_ok=True)
        (project.bakes_dir / file_name).write_bytes(fitted.data)
    except OSError:
        pass
    result.update(title=title, seconds=round(fitted.seconds, 2), fps=round(fitted.fps, 1), colors=fitted.colors,
                  frames=fitted.frames, join=baked.join, brightness=bri, reduced=fitted.reduced)
    say(f"installed as preset {result['preset']} ('{result['preset_name']}')" + (", and set to start at power-up" if boot else ""))
    return result


def install_flash(wled: WledClient, sequence, *, play_now: bool = True) -> dict:
    """Put the mapping flash code on the controller, so the tree can flash for filming with no computer nearby."""
    n = sequence.n_leds
    w, h = gif_shape(n)
    pad = w * h - n
    frames = [np.vstack([f, np.zeros((pad, 3), np.uint8)]) if pad else f for f in sequence.frames]
    delay = max(2, int(round(sequence.slot_ms / 10.0)))
    data = encode_gif(frames, w, h, delay)
    return install(wled, data, "mapping flash", n, boot=False, play_now=play_now)
