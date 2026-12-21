"""A stand-in for the ESP32 running WLED 16.

It listens on real sockets and speaks the same protocols as the hardware:

* DDP pixel frames over UDP, with WLED's push/timeout behaviour.
* The parts of the HTTP/JSON API xmaslights uses: info, state, config,
  effects, presets, playlists, file upload/list/delete.
* The "Image" effect, replaying a GIF from its filesystem onto the LEDs.

Its behaviour follows a reading of the WLED 16.0.1 source, not a comparison
against a physical controller, so treat it as a careful approximation.

Extra endpoints under /sim show the virtual tree in a browser.
"""

from __future__ import annotations

import json
import re
import socket
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

import numpy as np

from ..bake.gif import decode_gif
from ..color import gamma_lut, srgb_from_duty_lut
from ..controller.ddp import parse_packet
from ..layout import Layout

__all__ = ["FakeWled", "IMAGE_FX_ID"]

IMAGE_FX_ID = 53
FS_TOTAL_BYTES = 983_040  # the "spiffs" partition of WLED's default 4 MB ESP32 layout
GIF_MAX_SIDE = 320  # GifDecoder<320,320,...> in WLED's image_loader.cpp

_EFFECT_NAMES = ["Solid", "Blink", "Breathe", "Wipe", "Wipe Random", "Random Colors", "Sweep", "Dynamic", "Colorloop", "Rainbow"]


def _effects() -> list[str]:
    names = list(_EFFECT_NAMES) + [f"FX {i}" for i in range(len(_EFFECT_NAMES), 190)]
    names[IMAGE_FX_ID] = "Image"
    return names


class _GifPlayer:
    """Mirrors renderImageToSegment() closely enough to reproduce its timing and pixel mapping."""

    def __init__(self):
        self.name = None
        self.anim = None
        self.failed = False
        self.error = ""
        self.frame = -1
        self.last_ms = 0.0
        self.delay_ms = 0.0

    def reset(self):
        self.__init__()

    def service(self, seg: dict, strip: np.ndarray, read_file, now_ms: float) -> None:
        name = seg.get("n") or ""
        if not name:
            self.error = "segment has no name"
            return
        if name != self.name:
            self.name, self.anim, self.failed, self.error = name, None, False, ""
            self.frame, self.last_ms, self.delay_ms = -1, 0.0, 0.0
            if len(name) + 1 < 4 or not name.endswith(".gif"):
                self.failed, self.error = True, "segment name is not a .gif file"
                return
            data = read_file("/" + name)
            if data is None:
                self.failed, self.error = True, f"/{name} is not on the filesystem"
                return
            try:
                anim = decode_gif(data)
            except Exception as e:  # noqa: BLE001
                self.failed, self.error = True, f"GIF decode failed: {e}"
                return
            if not anim.frames or anim.width == 0 or anim.height == 0:
                self.failed, self.error = True, "GIF has no frames"
                return
            if anim.width > GIF_MAX_SIDE or anim.height > GIF_MAX_SIDE:
                self.failed, self.error = True, f"GIF is {anim.width}x{anim.height}; the decoder stops at {GIF_MAX_SIDE}"
                return
            self.anim = anim
            strip[seg["start"] : seg["stop"]] = 0
        if self.failed or self.anim is None:
            return
        sx = int(seg.get("sx", 128))
        wait = self.delay_ms * 2 - sx * self.delay_ms / 128.0
        if now_ms - self.last_ms < wait:
            return
        anim = self.anim
        self.frame = (self.frame + 1) % len(anim.frames)
        self._draw(anim.frames[self.frame].reshape(-1, 3), anim.width, anim.height, seg, strip)
        cur = float(anim.delays_ms[self.frame])
        too_slow = (now_ms - self.last_ms) - wait
        self.delay_ms = 0.0 if too_slow > cur else cur - too_slow
        self.last_ms = now_ms

    @staticmethod
    def _draw(frame: np.ndarray, width: int, height: int, seg: dict, strip: np.ndarray) -> None:
        start, stop = int(seg["start"]), int(seg["stop"])
        seglen = stop - start
        total = width * height
        adjusted = total - 1 if total - seglen == 1 else total
        pix = np.arange(total)
        if adjusted == seglen:  # one GIF pixel per LED, row by row
            ok = pix < seglen
            strip[start + pix[ok]] = frame[ok]
            return
        per_pixel = (seglen + adjusted - 1) // adjusted  # nearest-neighbour scaling
        pos = pix * seglen // total
        first = np.concatenate([[True], pos[1:] != pos[:-1]])
        for i in range(per_pixel):
            tgt = pos[first] + i
            ok = tgt < seglen
            strip[start + tgt[ok]] = frame[first][ok]


class FakeWled:
    """Run with start()/stop() or as a context manager.

    leds/strands  size of the virtual installation
    fs_dir        where its "flash filesystem" lives; a temp dir if omitted
    http_port, ddp_port   0 picks free ports (see the attributes after start())
    layout        ground-truth LED positions for the /sim view (generated if omitted)
    """

    def __init__(
        self,
        leds: int = 250,
        strands=None,
        *,
        fs_dir=None,
        host: str = "127.0.0.1",
        http_port: int = 0,
        ddp_port: int = 0,
        layout: Layout | None = None,
        name: str = "WLED-sim",
        version: str = "16.0.1",
        seed: int = 0,
        fps: float = 42.0,
    ):
        self.n = int(leds)
        self.strands = [int(s) for s in (strands or [self.n])]
        if sum(self.strands) != self.n:
            raise ValueError("strands must add up to the LED count")
        self.host = host
        self.http_port = int(http_port)
        self.ddp_port = int(ddp_port)
        self.name = name
        self.version = version
        self.fps = float(fps)
        self.layout = layout if layout is not None else Layout.synthetic_tree(self.n, self.strands, seed=seed)
        self._tmp = None
        if fs_dir is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="xmaslights-sim-")
            fs_dir = self._tmp.name
        self.fs_dir = Path(fs_dir)
        self.fs_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._http = None
        self._udp = None
        self._boot_time = time.monotonic()

        self.pixels = np.zeros((self.n, 3), np.uint8)  # what the LEDs are doing: duty cycle per channel
        self.frame_counter = 0
        self.ddp_packets = 0
        self.ddp_frames = 0
        self._strip = np.zeros((self.n, 3), np.uint8)  # effect buffer before gamma/brightness
        self._rt_stage = np.zeros((self.n, 3), np.uint8)
        self._rt_shown = np.zeros((self.n, 3), np.uint8)
        self._gif = _GifPlayer()
        self._boot()

    # ------------------------------------------------------------- lifecycle
    def start(self) -> "FakeWled":
        self._stop.clear()
        handler = _make_handler(self)
        self._http = ThreadingHTTPServer((self.host, self.http_port), handler)
        self._http.daemon_threads = True
        self.http_port = self._http.server_address[1]
        self._udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._udp.bind((self.host, self.ddp_port))
        self._udp.settimeout(0.2)
        self.ddp_port = self._udp.getsockname()[1]
        for target, nm in ((self._http.serve_forever, "http"), (self._udp_loop, "ddp"), (self._service_loop, "fx")):
            t = threading.Thread(target=target, name=f"fakewled-{nm}", daemon=True)
            t.start()
            self._threads.append(t)
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._http is not None:
            self._http.shutdown()
            self._http.server_close()
            self._http = None
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads.clear()
        if self._udp is not None:
            self._udp.close()
            self._udp = None

    def close(self) -> None:
        self.stop()
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    def __enter__(self) -> "FakeWled":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.http_port}"

    def snapshot(self) -> np.ndarray:
        """Copy of the current LED duty cycles, shape (N, 3) uint8."""
        with self._lock:
            return self.pixels.copy()

    # ------------------------------------------------------------ filesystem
    def _fs_path(self, name: str) -> Path | None:
        name = name.lstrip("/")
        if not name or "/" in name or "\\" in name or name.startswith("."):
            return None
        return self.fs_dir / name

    def read_file(self, name: str) -> bytes | None:
        p = self._fs_path(name)
        if p is None or not p.is_file():
            return None
        return p.read_bytes()

    def write_file(self, name: str, data: bytes) -> bool:
        p = self._fs_path(name)
        if p is None:
            return False
        existing = p.stat().st_size if p.is_file() else 0
        if self.fs_used() - existing + len(data) > FS_TOTAL_BYTES:
            return False
        p.write_bytes(data)
        return True

    def fs_used(self) -> int:
        return sum(f.stat().st_size for f in self.fs_dir.iterdir() if f.is_file())

    def _load_json(self, name: str, default):
        raw = self.read_file(name)
        if raw is None:
            return default
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return default

    def _presets(self) -> dict:
        return self._load_json("presets.json", {"0": {}})

    def _save_presets(self, presets: dict) -> None:
        self.write_file("presets.json", json.dumps(presets, separators=(",", ":")).encode())

    # ------------------------------------------------------------------ boot
    def _default_cfg(self) -> dict:
        ins, start = [], 0
        pins = [13, 14, 27, 26, 25, 33]
        for k, length in enumerate(self.strands):
            ins.append({"start": start, "len": length, "pin": [pins[k % len(pins)]], "order": 0, "rev": False,
                        "skip": 0, "type": 22, "ref": False, "rgbwm": 0, "freq": 0, "maxpwr": 0, "ledma": 12})
            start += length
        return {
            "id": {"mdns": "wled-sim", "name": self.name},
            "hw": {"led": {"total": self.n, "maxpwr": 0, "fps": int(self.fps), "ins": ins}},
            "light": {"gc": {"bri": 1.0, "col": 2.2, "val": 2.2}},
            "def": {"ps": 0, "on": True, "bri": 128},
            "if": {"live": {"en": True, "mso": False, "rlm": True, "port": 5568, "timeout": 25,
                            "maxbri": False, "no-gc": True, "offset": 0}},
        }

    def _default_segment(self, seg_id: int, start: int, stop: int) -> dict:
        return {"id": seg_id, "start": start, "stop": stop, "grp": 1, "spc": 0, "of": 0, "on": True, "frz": False,
                "bri": 255, "col": [[255, 160, 0], [0, 0, 0], [0, 0, 0]], "fx": 0, "sx": 128, "ix": 128,
                "pal": 0, "sel": True, "rev": False, "mi": False, "n": ""}

    def _boot(self) -> None:
        with self._lock:
            self.cfg = _merge(self._default_cfg(), self._load_json("cfg.json", {}))
            d = self.cfg["def"]
            self.state = {"on": bool(d.get("on", True)), "bri": int(d.get("bri", 128)), "transition": 7,
                          "ps": -1, "pl": -1, "lor": 0, "mainseg": 0, "ledmap": 0}
            self.segments = [self._default_segment(0, 0, self.n)]
            self._playlist = None
            self._rt_mode = ""
            self._rt_deadline = 0.0
            self._rt_ip = ""
            self._rt_seen_push = False
            self._strip[:] = 0
            self._gif.reset()
            self._boot_time = time.monotonic()
            boot_ps = int(d.get("ps", 0))
            if boot_ps > 0:
                self._apply_preset(boot_ps, from_playlist=False)

    def reboot(self) -> None:
        """Power-cycle: forget everything that is not on the filesystem."""
        self._boot()

    # ------------------------------------------------------------------- DDP
    def _udp_loop(self) -> None:
        while not self._stop.is_set():
            try:
                data, addr = self._udp.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                return
            self.handle_ddp(data, addr[0])

    def handle_ddp(self, data: bytes, ip: str = "") -> None:
        pkt = parse_packet(data)
        if pkt is None or pkt.dest in (246, 250, 251):  # control / config / status are not pixel data
            return
        with self._lock:
            live = self.cfg["if"]["live"]
            if not live.get("en", True):
                return
            self.ddp_packets += 1
            ch = pkt.channels
            start = pkt.offset // ch + int(live.get("offset", 0))
            count = len(pkt.data) // ch
            now = time.monotonic()
            if self._rt_mode != "DDP":
                self._rt_seen_push = False
                self._rt_stage[:] = 0  # realtimeLock() clears the strip when realtime starts
                self._rt_shown[:] = 0
            self._rt_mode = "DDP"
            self._rt_deadline = now + int(live.get("timeout", 25)) / 10.0
            self._rt_ip = ip
            if self.state["lor"] == 0 and count > 0:
                px = np.frombuffer(pkt.data, np.uint8, count * ch).reshape(count, ch)[:, :3]
                lo, hi = max(start, 0), min(start + count, self.n)
                if hi > lo:
                    self._rt_stage[lo:hi] = px[lo - start : hi - start]
            self._rt_seen_push |= pkt.push
            if not self._rt_seen_push or pkt.push:
                self._rt_shown[:] = self._rt_stage
                self.ddp_frames += 1

    def _exit_realtime(self) -> None:
        self._rt_mode = ""
        self._rt_deadline = 0.0
        self._rt_ip = ""
        if self.state["lor"] == 1:
            self.state["lor"] = 0

    # -------------------------------------------------------------- rendering
    def _service_loop(self) -> None:
        period = 1.0 / self.fps
        nxt = time.monotonic()
        while not self._stop.is_set():
            self.service(time.monotonic())
            nxt += period
            delay = nxt - time.monotonic()
            if delay < -0.5:
                nxt = time.monotonic()
            elif delay > 0:
                self._stop.wait(delay)

    def service(self, now: float) -> None:
        """One pass of the controller's main loop: decide what the LEDs show right now."""
        with self._lock:
            self._advance_playlist(now)
            if self._rt_mode and now >= self._rt_deadline:
                self._exit_realtime()
            live = self.cfg["if"]["live"]
            gamma = float(self.cfg["light"]["gc"].get("col", 2.2))
            bri = int(self.state["bri"]) if self.state["on"] else 0
            if self._rt_mode and self.state["lor"] == 0:
                buf = self._rt_shown
                use_gamma = gamma > 1.0 and not live.get("no-gc", True)
                if live.get("maxbri", False):
                    bri = 255
                elif bri == 0:
                    bri = int(self.cfg["def"].get("bri", 128))  # realtime wakes a switched-off strip
            else:
                self._render_effects(now)
                buf = self._strip
                use_gamma = gamma > 1.0
            out = gamma_lut(gamma)[buf] if use_gamma else buf
            if bri < 255:
                out = (out.astype(np.uint16) * bri // 255).astype(np.uint8)
            self.pixels = np.ascontiguousarray(out)
            self.frame_counter += 1

    def _render_effects(self, now: float) -> None:
        image_seg = None
        for seg in self.segments:
            start, stop = int(seg["start"]), min(int(seg["stop"]), self.n)
            if stop <= start:
                continue
            if seg.get("frz"):
                continue
            if not seg.get("on", True):
                self._strip[start:stop] = 0
                continue
            if int(seg.get("fx", 0)) == IMAGE_FX_ID and image_seg is None:
                image_seg = seg
                self._gif.service(seg, self._strip, self.read_file, now * 1000.0)
            else:
                col = np.asarray(seg["col"][0][:3], np.uint16)
                self._strip[start:stop] = (col * int(seg.get("bri", 255)) // 255).astype(np.uint8)
        if image_seg is None and self._gif.name is not None:
            self._gif.reset()  # endImagePlayback(): the effect is no longer running anywhere

    # ------------------------------------------------------------ state / API
    def info_json(self) -> dict:
        with self._lock:
            used = self.fs_used()
            return {
                "ver": self.version, "vid": 2605010, "cn": "sim", "release": "ESP32", "sim": True,
                "leds": {"count": self.n, "pwr": 0, "fps": int(self.fps), "maxpwr": int(self.cfg["hw"]["led"]["maxpwr"]),
                         "maxseg": 32, "bootps": int(self.cfg["def"]["ps"]), "seglc": [1], "lc": 1,
                         "rgbw": False, "wv": 0, "cct": 0},
                "str": False, "name": self.cfg["id"]["name"], "udpport": 21324, "simplifiedui": False,
                "live": bool(self._rt_mode), "liveseg": -1, "lm": self._rt_mode, "lip": self._rt_ip, "ws": 0,
                "fxcount": len(_effects()), "palcount": 71, "cpalcount": 0, "umpalcount": 0, "cpalmax": 10,
                "maps": [{"id": 0}],
                "wifi": {"bssid": "00:00:00:00:00:00", "rssi": -40, "signal": 100, "channel": 1, "ap": False},
                "fs": {"u": used // 1000, "t": FS_TOTAL_BYTES // 1000, "pmt": 0},
                "ndc": 0, "arch": "esp32", "core": "sim", "clock": 240, "flash": 4, "lwip": 0,
                "freeheap": 160000, "uptime": int(time.monotonic() - self._boot_time), "time": "",
                "opt": 79, "brand": "WLED", "product": "FOSS", "mac": "000000000000", "ip": self.host,
            }

    def state_json(self) -> dict:
        with self._lock:
            s = dict(self.state)
            s["seg"] = [dict(seg, len=seg["stop"] - seg["start"]) for seg in self.segments]
            return s

    def apply_state(self, root: dict, *, preset_id: int = 0, from_playlist: bool = False) -> dict:
        """Equivalent of WLED's deserializeState()."""
        with self._lock:
            if "on" in root:
                on = root["on"]
                self.state["on"] = (not self.state["on"]) if on == "t" else bool(on)
            if "bri" in root:
                self.state["bri"] = int(np.clip(int(root["bri"]), 0, 255))
            if "transition" in root:
                self.state["transition"] = int(root["transition"])
            if root.get("rb") and "psave" not in root:
                self._boot()
                return {"success": True}
            if "mainseg" in root and not self._rt_mode:
                self.state["mainseg"] = int(root["mainseg"])
            if "lor" in root:
                self.state["lor"] = int(np.clip(int(root["lor"]), 0, 2))
            if "live" in root:
                if root["live"]:
                    self._rt_mode = self._rt_mode or "GENERIC"
                    self._rt_deadline = time.monotonic() + 65.0
                else:
                    self._exit_realtime()
            if "seg" in root:
                segs = root["seg"]
                if isinstance(segs, dict):
                    if "id" in segs:
                        self._apply_segment(segs, int(segs["id"]))
                    else:
                        for i, seg in enumerate(self.segments):
                            if seg.get("sel"):
                                self._apply_segment(segs, i)
                else:
                    for it, elem in enumerate(segs):
                        self._apply_segment(elem, int(elem.get("id", it)))
                self.segments = [s for s in self.segments if s["stop"] > s["start"]] or [
                    self._default_segment(0, 0, self.n)
                ]
                for i, s in enumerate(self.segments):
                    s["id"] = i
                if not from_playlist and not preset_id:
                    self.state["ps"] = -1
            if "ledmap" in root:
                self.state["ledmap"] = int(root["ledmap"])
            ps = int(root.get("psave", 0) or 0)
            if 0 < ps < 251:
                self._save_preset(ps, root)
            pdel = int(root.get("pdel", 0) or 0)
            if 0 < pdel < 251:
                presets = self._presets()
                presets.pop(str(pdel), None)
                self._save_presets(presets)
            if "ps" in root and not ps and "seg" not in root:
                want = int(root["ps"])
                if 0 < want < 251 and want != self.state["ps"]:
                    self._apply_preset(want, from_playlist=from_playlist)
            if isinstance(root.get("playlist"), dict):
                self._load_playlist(root["playlist"], preset_id)
            if root.get("np") and self._playlist:
                self._playlist["next_at"] = 0.0
            return self.state_json() if root.get("v") else {"success": True}

    def _apply_segment(self, elem: dict, seg_id: int) -> None:
        if seg_id < 0 or seg_id >= 32:
            return
        while len(self.segments) <= seg_id:
            self.segments.append(self._default_segment(len(self.segments), 0, 0))
        seg = self.segments[seg_id]
        start = int(elem.get("start", seg["start"]))
        if "stop" in elem:
            stop = int(elem["stop"])
        elif "len" in elem:
            stop = start + int(elem["len"])
        else:
            stop = seg["stop"]
        seg["start"], seg["stop"] = max(0, min(start, self.n)), max(0, min(stop, self.n))
        if "fx" in elem and int(elem["fx"]) != seg["fx"]:
            self._strip[seg["start"] : seg["stop"]] = 0  # a new effect starts from a blank segment
        for key in ("grp", "spc", "of", "bri", "fx", "sx", "ix", "pal"):
            if key in elem:
                seg[key] = int(elem[key])
        for key in ("on", "frz", "sel", "rev", "mi"):
            if key in elem:
                seg[key] = (not seg[key]) if elem[key] == "t" else bool(elem[key])
        if "n" in elem:
            seg["n"] = str(elem["n"] or "")[:32]
        if "col" in elem:
            for k, c in enumerate(elem["col"][:3]):
                if isinstance(c, str):
                    c = [int(c[i : i + 2], 16) for i in (0, 2, 4)]
                if c:
                    seg["col"][k] = [int(v) for v in c[:3]]

    def _save_preset(self, ps: int, root: dict) -> None:
        presets = self._presets()
        name = str(root.get("n") or f"Preset {ps}")[:32]
        if "bootps" in root:
            self.cfg["def"]["ps"] = int(root["bootps"])
            self._save_cfg()
        if "o" not in root:  # store the current state
            entry = {"on": self.state["on"], "transition": self.state["transition"],
                     "mainseg": self.state["mainseg"], "seg": [dict(s) for s in self.segments]}
            if root.get("ib") or len(root) <= 1:
                entry["bri"] = self.state["bri"]
            entry["n"] = name
        elif "playlist" in root:
            entry = {"playlist": dict(root["playlist"]), "on": True, "n": name}
        else:  # store the API command itself
            entry = {k: v for k, v in root.items() if k not in ("o", "v", "time", "error", "psave", "bootps")}
            entry["n"] = name
        presets[str(ps)] = entry
        self._save_presets(presets)

    def _apply_preset(self, ps: int, *, from_playlist: bool) -> bool:
        entry = self._presets().get(str(ps))
        if not isinstance(entry, dict) or not entry:
            return False
        if not from_playlist:
            self._playlist = None
            self.state["pl"] = -1
        body = {k: v for k, v in entry.items() if k not in ("n", "ql", "psave", "pdel", "ps")}
        self.apply_state(body, preset_id=ps, from_playlist=from_playlist)
        self.state["ps"] = ps
        return True

    def _load_playlist(self, pl: dict, preset_id: int) -> None:
        ids = [int(p) for p in pl.get("ps", [])]
        if not ids:
            return
        dur = pl.get("dur", 100)
        durs = [int(d) for d in dur] if isinstance(dur, list) else [int(dur)]
        durs = (durs + [durs[-1]] * len(ids))[: len(ids)]
        self._playlist = {"ps": ids, "dur": durs, "repeat": int(pl.get("repeat", 0)), "end": int(pl.get("end", 0)),
                          "index": -1, "next_at": 0.0, "loops": 0}
        self.state["pl"] = preset_id or -1

    def _advance_playlist(self, now: float) -> None:
        pl = self._playlist
        if not pl or now < pl["next_at"]:
            return
        pl["index"] += 1
        if pl["index"] >= len(pl["ps"]):
            pl["index"] = 0
            pl["loops"] += 1
            if pl["repeat"] and pl["loops"] >= pl["repeat"]:
                end = pl["end"]
                self._playlist = None
                self.state["pl"] = -1
                if end:
                    self._apply_preset(end, from_playlist=False)
                return
        d = pl["dur"][pl["index"]]
        pl["next_at"] = now + d / 10.0 if d > 0 else float("inf")
        self._apply_preset(pl["ps"][pl["index"]], from_playlist=True)

    def _save_cfg(self) -> None:
        self.write_file("cfg.json", json.dumps(self.cfg, separators=(",", ":")).encode())

    def apply_cfg(self, patch: dict) -> None:
        with self._lock:
            self.cfg = _merge(self.cfg, patch)
            self._save_cfg()

    def status_json(self) -> dict:
        with self._lock:
            seg = self.segments[0] if self.segments else {}
            fx = int(seg.get("fx", 0))
            return {
                "mode": "realtime" if self._rt_mode else "effect",
                "source": self._rt_ip,
                "fx": _effects()[fx] if 0 <= fx < len(_effects()) else str(fx),
                "file": seg.get("n", "") if fx == IMAGE_FX_ID else "",
                "gif_error": self._gif.error if fx == IMAGE_FX_ID else "",
                "preset": self.state["ps"],
                "playlist": self.state["pl"],
                "on": self.state["on"],
                "bri": self.state["bri"],
                "frames": self.frame_counter,
            }

    def display_bytes(self) -> bytes:
        """LED state as it would look to the eye: duty cycles turned back into display values."""
        with self._lock:
            gamma = float(self.cfg["light"]["gc"].get("val", 2.2)) or 2.2
            # a screen cannot match an LED's punch, so lift the picture a little to keep dim scenes readable
            shown = srgb_from_duty_lut(gamma)[self.pixels].astype(np.uint16) * 8 // 5
            body = np.minimum(shown, 255).astype(np.uint8).tobytes()
            return int(self.frame_counter & 0xFFFFFFFF).to_bytes(4, "little") + body


def _merge(base: dict, patch: dict) -> dict:
    out = dict(base)
    for k, v in (patch or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _static(name: str) -> bytes | None:
    for pkg in ("xmaslights.sim.static", "xmaslights.app.static"):
        try:
            f = resources.files(pkg).joinpath(name)
            if f.is_file():
                return f.read_bytes()
        except (ModuleNotFoundError, FileNotFoundError):
            continue
    return None


_MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".json": "application/json", ".gif": "image/gif",
         ".svg": "image/svg+xml", ".png": "image/png"}


def _make_handler(dev: FakeWled):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "FakeWLED/16"

        def log_message(self, fmt, *args):  # quiet by default
            pass

        # ---- helpers
        def _send(self, code: int, body: bytes, ctype: str = "text/plain") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, separators=(",", ":")).encode(), "application/json")

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n > 0 else b""

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        # ---- GET
        def do_GET(self):
            url = urllib.parse.urlsplit(self.path)
            path, q = url.path, urllib.parse.parse_qs(url.query, keep_blank_values=True)
            if path in ("/", "/sim", "/sim/"):
                page = _static("sim.html")
                return self._send(200, page or b"simulator page missing", _MIME[".html"])
            if path.startswith("/static/"):
                data = _static(path[len("/static/") :])
                if data is None:
                    return self._send(404, b"Not found")
                return self._send(200, data, _MIME.get(Path(path).suffix, "application/octet-stream"))
            if path == "/sim/leds":
                return self._send(200, dev.display_bytes(), "application/octet-stream")
            if path == "/sim/layout":
                lay = dev.layout
                return self._json({"n": lay.n, "strands": lay.strands, "name": dev.cfg["id"]["name"],
                                   "xyz": [round(float(v), 4) for v in lay.xyz.reshape(-1)]})
            if path == "/sim/status":
                return self._json(dev.status_json())
            if path in ("/json", "/json/"):
                return self._json({"state": dev.state_json(), "info": dev.info_json(), "effects": _effects(),
                                   "palettes": ["Default"]})
            if path == "/json/state":
                return self._json(dev.state_json())
            if path == "/json/info":
                return self._json(dev.info_json())
            if path == "/json/si":
                return self._json({"state": dev.state_json(), "info": dev.info_json()})
            if path in ("/json/eff", "/json/effects"):
                return self._json(_effects())
            if path in ("/json/pal", "/json/palettes"):
                return self._json(["Default"])
            if path == "/json/cfg":
                return self._json(dev.cfg)
            if path == "/reset":
                dev.reboot()
                return self._send(200, b"Rebooting...")
            if path == "/edit":
                func = (q.get("func") or [""])[0]
                if "list" in q or func == "list":
                    files = [{"name": f.name, "type": "file", "size": f.stat().st_size}
                             for f in sorted(dev.fs_dir.iterdir()) if f.is_file() and "wsec" not in f.name]
                    return self._json(files)
                target = (q.get("path") or [""])[0]
                if not target:
                    return self._send(400, b"Missing path")
                data = dev.read_file(target)
                if data is None:
                    return self._send(404, b"Not found")
                if func in ("edit", "download"):
                    return self._send(200, data, "application/octet-stream")
                if func == "delete":
                    dev._fs_path(target).unlink()
                    return self._send(200, b"File deleted")
                return self._send(400, b"Invalid function")
            data = dev.read_file(path)  # WLED serves any file that exists on its filesystem
            if data is not None:
                return self._send(200, data, _MIME.get(Path(path).suffix, "application/octet-stream"))
            return self._send(404, b"Not found")

        do_HEAD = do_GET

        # ---- POST
        def do_POST(self):
            path = urllib.parse.urlsplit(self.path).path
            body = self._body()
            if path == "/upload":
                return self._upload(body)
            if path.startswith("/json"):
                try:
                    root = json.loads(body or b"{}")
                except json.JSONDecodeError:
                    return self._json({"error": 9}, 400)
                if not isinstance(root, dict):
                    return self._json({"error": 9}, 400)
                if path.startswith("/json/cfg"):
                    dev.apply_cfg(root)
                    return self._json({"success": True})
                return self._json(dev.apply_state(root))
            return self._send(404, b"Not found")

        def _upload(self, body: bytes) -> None:
            m = re.search(r"boundary=([^;]+)", self.headers.get("Content-Type", ""))
            if not m:
                return self._send(400, b"Bad request")
            boundary = b"--" + m.group(1).strip().strip('"').encode()
            stored = 0
            for part in body.split(boundary)[1:]:
                if part.startswith(b"--"):
                    break
                head, sep, data = part.partition(b"\r\n\r\n")
                if not sep:
                    continue
                fm = re.search(rb'filename="([^"]*)"', head)
                if not fm:
                    continue
                if data.endswith(b"\r\n"):
                    data = data[:-2]
                name = fm.group(1).decode("utf-8", "replace")
                if not dev.write_file(name, data):
                    return self._send(500, b"Filesystem full or bad file name")
                stored += 1
                if "cfg.json" in name:
                    dev.reboot()
                    return self._send(200, b"Config restore ok.\nRebooting...")
            if not stored:
                return self._send(400, b"No file in upload")
            self._send(200, b"File Uploaded!")

    return Handler
