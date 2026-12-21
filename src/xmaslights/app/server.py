"""The app's backend: one process serving a static page and a WebSocket.

Browser -> server: small JSON commands ({"cmd": "set_pattern", "slug": ...}).
Server -> browser: JSON state updates, plus one binary message per rendered
frame (a 0x01 byte followed by N x 3 colour bytes) for the 3D preview.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import traceback
from importlib import resources
from pathlib import Path

import numpy as np
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

from .. import patterns as P
from ..config import Project
from ..controller import Controller, WledError
from ..engine import Engine
from ..patterns import Pattern
from .features import ZERO_ADJUST, Features

__all__ = ["App", "run_app"]

_MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".json": "application/json",
}
FRAME_TAG = b"\x01"


class Locate(Pattern):
    """Tool, not listed: light one LED white, with its neighbours on the wire tinted to show direction."""

    name = "Locate LED"

    def __init__(self, index: int = 0):
        super().__init__()
        self.index = int(index)

    def render(self, tree, t, dt):
        out = np.zeros((tree.n, 3), np.float32)
        i = min(max(self.index, 0), tree.n - 1)
        for step in (1, 2, 3):
            fade = 0.5 / step
            if i - step >= 0:
                out[i - step] = (fade, 0.0, 0.0)  # towards the start of the string: red
            if i + step < tree.n:
                out[i + step] = (0.0, 0.0, fade)  # towards the end: blue
        out[i] = 1.0
        return out


class _Client:
    def __init__(self, ws):
        self.ws = ws
        self.frame: bytes | None = None
        self.wake = asyncio.Event()


class App(Features):
    def __init__(self, project: Project, controller: Controller | None = None, *, sim=None,
                 host: str = "127.0.0.1", port: int = 8765):
        self.project = project
        self.controller = controller
        self.sim = sim
        self.host = host
        self.port = int(port)
        self.layout = project.load_layout()
        self.base_layout = self.layout  # as loaded; the alignment sliders are applied on top of this
        self.adjust = dict(ZERO_ADJUST)
        self.flashing = False
        self.engine = Engine(
            self.layout,
            controller,
            fps=project.output.fps,
            brightness=project.output.brightness,
            gamma=project.output.gamma,
        )
        self.clients: dict = {}
        self.loop: asyncio.AbstractEventLoop | None = None
        self.pattern_errors: dict[str, str] = {}
        self.controller_status: dict = {"reachable": None}
        self.tool: dict | None = None
        self.jobs: dict[str, dict] = {}
        self._saved: dict = {}
        self._params_by_pattern: dict[str, dict] = {}
        self._before_tool: tuple[str, dict] | None = None
        self._dir_signature = None
        self._dirty = False
        self._stopping: asyncio.Event | None = None  # created inside run()
        self.pattern_errors = P.load_user_dir(project.patterns_dir)
        self._dir_signature = self._scan_patterns_dir()
        self._load_ui_state()

    # --------------------------------------------------------------- UI state
    @property
    def _state_file(self) -> Path:
        return self.project.root / ".xmaslights" / "app-state.json"

    def _load_ui_state(self) -> None:
        saved = {}
        if self.project.saved and self._state_file.is_file():
            try:
                saved = json.loads(self._state_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                saved = {}
        self._params_by_pattern = dict(saved.get("params", {}))
        self.engine.brightness = float(saved.get("brightness", self.engine.brightness))
        self.engine.speed = float(saved.get("speed", 1.0))
        slug = saved.get("pattern") or "rainbow-rise"
        try:
            self._select(slug)
        except KeyError:
            self._select(P.all_patterns()[0].slug)

    def _save_ui_state(self) -> None:
        if not self.project.saved:
            return
        pat = self.engine.pattern
        data = {
            "pattern": pat.slug if pat is not None and pat.slug else None,
            "params": self._params_by_pattern,
            "brightness": self.engine.brightness,
            "speed": self.engine.speed,
        }
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            self._state_file.write_text(json.dumps(data, indent=1), encoding="utf-8")
        except OSError:
            pass

    def _select(self, slug: str) -> None:
        cls = P.get(slug)
        self.engine.set_pattern(cls, **self._params_by_pattern.get(cls.slug, {}))
        self.tool = None
        self._dirty = True

    # ----------------------------------------------------------------- views
    def state_json(self) -> dict:
        eng = self.engine
        pat = eng.pattern
        return {
            "type": "state",
            "pattern": pat.slug if pat is not None else None,
            "params": pat.values_json() if pat is not None else {},
            "loop_seconds": pat.loop_seconds() if pat is not None else None,
            "brightness": eng.brightness,
            "speed": eng.speed,
            "live": eng.live,
            "fps": eng.fps,
            "error": eng.error,
            "pattern_errors": self.pattern_errors,
            "tool": self.tool,
            "stats": {"fps": round(eng.stats["fps"], 1), "render_ms": round(eng.stats["render_ms"], 2),
                      "send_failures": eng.stats["send_failures"]},
        }

    def patterns_json(self) -> dict:
        return {"type": "patterns", "patterns": [c.describe() for c in P.all_patterns()]}

    def layout_json(self) -> dict:
        lay = self.layout
        return {
            "type": "layout",
            "n": lay.n,
            "kind": lay.kind,
            "strands": lay.strands,
            "problem": self.project.layout_problem(),
            "xyz": [round(float(v), 4) for v in lay.xyz.reshape(-1)],
            "status": [int(s) for s in lay.status],
            "meta": lay.meta,
        }

    def hello_json(self) -> dict:
        c = self.project.controller
        return {
            "type": "hello",
            "project": {
                "name": self.project.name,
                "root": str(self.project.root),
                "saved": self.project.saved,
                "leds": self.project.leds,
                "patterns_dir": str(self.project.patterns_dir),
                "controller": {"host": c.host, "http_port": c.http_port, "ddp_port": c.ddp_port},
                "sim": self.sim is not None,
                "sim_url": self.sim.url if self.sim is not None else None,
            },
        }

    # ------------------------------------------------------------- messaging
    async def _send(self, ws, obj: dict) -> None:
        try:
            await ws.send(json.dumps(obj, separators=(",", ":")))
        except ConnectionClosed:
            pass

    async def broadcast(self, obj: dict) -> None:
        if self.clients:
            await asyncio.gather(*(self._send(ws, obj) for ws in list(self.clients)))

    def broadcast_soon(self, obj: dict) -> None:
        """Thread-safe: queue a JSON message for every browser."""
        if self.loop is not None:
            asyncio.run_coroutine_threadsafe(self.broadcast(obj), self.loop)

    def log(self, text: str, level: str = "info") -> None:
        self.broadcast_soon({"type": "log", "text": text, "level": level, "time": time.time()})

    def _on_frame(self, preview: np.ndarray) -> None:
        """Engine thread: hand the newest frame to each client's sender, dropping older unsent ones."""
        if self.loop is None or not self.clients:
            return
        data = FRAME_TAG + preview.tobytes()
        self.loop.call_soon_threadsafe(self._offer_frame, data)

    def _offer_frame(self, data: bytes) -> None:
        for client in self.clients.values():
            client.frame = data
            client.wake.set()

    async def _frame_sender(self, client: _Client) -> None:
        try:
            while True:
                await client.wake.wait()
                client.wake.clear()
                data, client.frame = client.frame, None
                if data is not None:
                    await client.ws.send(data)
        except ConnectionClosed:
            pass

    # -------------------------------------------------------------- commands
    async def _handle(self, ws, msg: dict) -> None:
        cmd = msg.get("cmd")
        eng = self.engine
        if cmd == "set_pattern":
            self._select(str(msg.get("slug", "")))
        elif cmd == "set_param":
            pat = eng.pattern
            if pat is not None and msg.get("name") in pat.params:
                eng.set_param(msg["name"], msg.get("value"))
                if pat.slug:
                    self._params_by_pattern[pat.slug] = pat.values_json()
                self._dirty = True
        elif cmd == "reset_params":
            pat = eng.pattern
            if pat is not None and pat.slug:
                self._params_by_pattern.pop(pat.slug, None)
                self._select(pat.slug)
        elif cmd == "set":
            key, value = msg.get("key"), msg.get("value")
            if key == "brightness":
                eng.brightness = float(min(max(float(value), 0.0), 1.0))
            elif key == "speed":
                eng.speed = float(min(max(float(value), 0.0), 5.0))
            elif key == "fps":
                eng.fps = float(min(max(float(value), 1.0), 120.0))
            elif key == "live":
                if value and self.controller is None:
                    await self._send(ws, {"type": "log", "level": "error", "text": "No controller is configured."})
                else:
                    eng.set_live(bool(value))
            self._dirty = True
        elif cmd == "reload_patterns":
            self._reload_patterns(force=True)
        elif cmd == "locate":
            index = int(msg.get("index", -1))
            if index < 0:
                self._end_tool()
            else:
                if self.tool is None:
                    pat = eng.pattern
                    self._before_tool = (pat.slug, pat.values_json()) if pat is not None and pat.slug else None
                index = min(index, self.layout.n - 1)
                if isinstance(eng.pattern, Locate):
                    eng.pattern.index = index
                else:
                    eng.set_pattern(Locate(index))
                self.tool = {"kind": "locate", "index": index}
        elif cmd == "end_tool":
            self._end_tool()
        else:
            handler = getattr(self, "cmd_" + str(cmd), None)
            if handler is None:
                await self._send(ws, {"type": "log", "level": "error", "text": f"unknown command {cmd!r}"})
                return
            result = handler(msg)
            if asyncio.iscoroutine(result):
                await result
        await self.broadcast(self.state_json())

    def _end_tool(self) -> None:
        if self.tool is None:
            return
        self.tool = None
        slug = self._before_tool[0] if self._before_tool else None
        try:
            self._select(slug or P.all_patterns()[0].slug)
        except KeyError:
            self._select(P.all_patterns()[0].slug)

    # ----------------------------------------------------------- background
    def _scan_patterns_dir(self):
        d = self.project.patterns_dir
        if not d.is_dir():
            return ()
        out = []
        for f in sorted(d.glob("*.py")):
            try:
                st = f.stat()
                out.append((f.name, st.st_mtime_ns, st.st_size))
            except OSError:
                continue
        return tuple(out)

    def _reload_patterns(self, force: bool = False) -> bool:
        sig = self._scan_patterns_dir()
        if not force and sig == self._dir_signature:
            return False
        self._dir_signature = sig
        current = self.engine.pattern
        slug = current.slug if current is not None else None
        values = current.values_json() if current is not None and current.params else {}
        self.pattern_errors = P.load_user_dir(self.project.patterns_dir)
        if self.tool is None and slug:
            try:
                cls = P.get(slug)
                if type(current) is not cls:  # the file it came from was reloaded: pick up the new code
                    was = self.engine.fade_seconds
                    self.engine.fade_seconds = 0.0
                    self.engine.set_pattern(cls, **values)
                    self.engine.fade_seconds = was
            except KeyError:
                self._select(P.all_patterns()[0].slug)
        return True

    async def _watch_patterns(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            try:
                if self._reload_patterns():
                    await self.broadcast(self.patterns_json())
                    await self.broadcast(self.state_json())
            except Exception:  # noqa: BLE001
                self.log("pattern reload failed:\n" + traceback.format_exc(limit=3), "error")

    def _poll_controller(self) -> dict:
        if self.controller is None:
            return {"reachable": None}
        try:
            info = self.controller.wled.info()
        except WledError as e:
            return {"reachable": False, "error": str(e)}
        leds = info.get("leds", {})
        return {
            "reachable": True,
            "name": info.get("name"),
            "version": info.get("ver"),
            "leds": leds.get("count"),
            "live": info.get("live"),
            "live_mode": info.get("lm"),
            "live_source": info.get("lip"),
            "boot_preset": leds.get("bootps"),
            "fs_used_kb": info.get("fs", {}).get("u"),
            "fs_total_kb": info.get("fs", {}).get("t"),
            "sim": bool(info.get("sim")),
        }

    async def _watch_controller(self) -> None:
        while True:
            status = await asyncio.get_running_loop().run_in_executor(None, self._poll_controller)
            if status != self.controller_status:
                self.controller_status = status
                await self.broadcast({"type": "status", "controller": status})
            await asyncio.sleep(3.0)

    async def _housekeeping(self) -> None:
        last_stats = None
        while True:
            await asyncio.sleep(1.0)
            if self._dirty:
                self._dirty = False
                self._save_ui_state()
            stats = (round(self.engine.stats["fps"]), self.engine.error, self.engine.stats["send_failures"])
            if stats != last_stats and self.clients:
                last_stats = stats
                await self.broadcast(self.state_json())

    # ---------------------------------------------------------------- server
    def _process_request(self, connection, request):
        path = request.path.split("?", 1)[0]
        if path == "/ws":
            return None
        if path == "/":
            path = "/index.html"
        name = path[len("/static/"):] if path.startswith("/static/") else path.lstrip("/")
        body = None
        if name and "/" not in name and ".." not in name:
            try:
                f = resources.files("xmaslights.app.static").joinpath(name)
                if f.is_file():
                    body = f.read_bytes()
            except (ModuleNotFoundError, FileNotFoundError):
                body = None
        if body is None:
            return Response(404, "Not Found", Headers([("Content-Type", "text/plain"), ("Content-Length", "9")]), b"Not found")
        headers = Headers([
            ("Content-Type", _MIME.get(Path(name).suffix, "application/octet-stream")),
            ("Content-Length", str(len(body))),
            ("Cache-Control", "no-store"),
        ])
        return Response(200, "OK", headers, body)

    async def _client(self, ws) -> None:
        client = _Client(ws)
        sender = asyncio.create_task(self._frame_sender(client))
        try:
            for obj in (self.hello_json(), self.patterns_json(), self.layout_json(), self.state_json(),
                        {"type": "status", "controller": self.controller_status}):
                await ws.send(json.dumps(obj, separators=(",", ":")))
            for job in self.jobs.values():
                await ws.send(json.dumps({"type": "job", **job}, separators=(",", ":")))
            await ws.send(json.dumps({"type": "adjust", "adjust": self.adjust}, separators=(",", ":")))
            self.clients[ws] = client
            for refresh in (self.cmd_mapping, self.cmd_loops):  # these touch disk and the controller: do not hold up the page
                asyncio.create_task(refresh({}))
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                try:
                    msg = json.loads(raw)
                    if isinstance(msg, dict):
                        await self._handle(ws, msg)
                except Exception as e:  # noqa: BLE001 - report, keep the connection
                    await self._send(ws, {"type": "log", "level": "error", "text": f"{type(e).__name__}: {e}"})
        except ConnectionClosed:
            pass
        finally:
            self.clients.pop(ws, None)
            sender.cancel()

    async def run(self, ready: threading.Event | None = None) -> None:
        self.loop = asyncio.get_running_loop()
        self._stopping = asyncio.Event()
        self.engine.add_listener(self._on_frame)
        self.engine.start()
        tasks = [asyncio.create_task(c) for c in (self._watch_patterns(), self._watch_controller(), self._housekeeping())]
        try:
            async with serve(self._client, self.host, self.port, process_request=self._process_request,
                             max_size=2**20, ping_interval=20, ping_timeout=20) as server:
                self.port = server.sockets[0].getsockname()[1]
                if ready is not None:
                    ready.set()
                await self._stopping.wait()
        finally:
            for t in tasks:
                t.cancel()
            self.engine.remove_listener(self._on_frame)
            if self.engine.live:
                self.engine.set_live(False)
            self.engine.stop()
            self._save_ui_state()

    def stop(self) -> None:
        if self.loop is not None and self._stopping is not None:
            self.loop.call_soon_threadsafe(self._stopping.set)

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "") else self.host
        return f"http://{host}:{self.port}"


def run_app(app: App) -> None:
    """Run until interrupted."""
    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:
        pass
