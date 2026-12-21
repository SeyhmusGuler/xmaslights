import asyncio
import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
from websockets.sync.client import connect

from conftest import wait_for
from xmaslights import Layout, Project
from xmaslights.app.features import adjusted_layout
from xmaslights.app.server import App
from xmaslights.cli import main
from xmaslights.controller import Controller


@pytest.fixture
def app(tmp_path, device):
    main(["init", str(tmp_path), "--host", device.host, "--http-port", str(device.http_port), "--ddp-port", str(device.ddp_port)])
    project = Project.load(tmp_path)
    controller = Controller.from_project(project)
    application = App(project, controller, port=0)
    ready = threading.Event()
    thread = threading.Thread(target=lambda: asyncio.run(application.run(ready)), daemon=True)
    thread.start()
    assert ready.wait(5.0)
    yield application
    application.stop()
    thread.join(timeout=5.0)
    controller.close()


class Browser:
    """Just enough of a browser: a WebSocket that sorts incoming messages by type."""

    def __init__(self, app):
        self._cm = connect(f"ws://127.0.0.1:{app.port}/ws")
        self.ws = self._cm.__enter__()
        self.last: dict = {}
        self.frames: list[bytes] = []
        self.logs: list[dict] = []

    def pump(self, seconds=0.3):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                msg = self.ws.recv(timeout=0.05)
            except TimeoutError:
                continue
            if isinstance(msg, bytes):
                self.frames.append(msg)
            else:
                m = json.loads(msg)
                self.last[m["type"] if m["type"] != "job" else "job:" + m["name"]] = m
                if m["type"] == "log":
                    self.logs.append(m)

    def send(self, **cmd):
        self.ws.send(json.dumps(cmd))

    def until(self, predicate, timeout=5.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.pump(0.1)
            if predicate():
                return True
        return False

    def close(self):
        self._cm.__exit__(None, None, None)


@pytest.fixture
def browser(app):
    b = Browser(app)
    yield b
    b.close()


def _get(app, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{app.port}{path}", timeout=3) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def test_serves_the_page_and_nothing_else(app):
    status, ctype, body = _get(app, "/")
    assert status == 200 and ctype.startswith("text/html") and b"xmaslights" in body
    for asset in ("app.js", "tree3d.js", "panels.js", "style.css"):
        status, _, body = _get(app, f"/static/{asset}")
        assert status == 200 and len(body) > 500
    for bad in ("/static/../server.py", "/static/%2e%2e/server.py", "/tree.toml", "/static/nope.js"):
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(app, bad)
        assert e.value.code == 404


def test_a_new_browser_gets_everything_it_needs(app, browser):
    assert browser.until(lambda: {"hello", "patterns", "layout", "state", "status", "mapping", "loops"} <= set(browser.last))
    assert browser.last["hello"]["project"]["leds"] == 60
    assert len(browser.last["patterns"]["patterns"]) >= 21
    lay = browser.last["layout"]
    assert lay["n"] == 60 and len(lay["xyz"]) == 180 and lay["kind"] == "guess"
    assert browser.until(lambda: len(browser.frames) > 3)
    assert all(len(f) == 1 + 60 * 3 and f[0] == 1 for f in browser.frames)
    assert browser.until(lambda: browser.last["status"]["controller"].get("reachable") is True)
    assert browser.last["status"]["controller"]["leds"] == 60 and browser.last["status"]["controller"]["sim"] is True
    assert browser.last["loops"]["image"] is True and browser.last["loops"]["items"] == []


def test_pattern_and_parameter_changes_reach_the_preview(app, browser):
    browser.send(cmd="set_pattern", slug="solid")
    browser.send(cmd="set_param", name="color", value="#0000ff")
    assert browser.until(lambda: browser.last.get("state", {}).get("params", {}).get("color") == "#0000ff")
    time.sleep(0.8)  # let the cross-fade from the previous pattern finish
    browser.frames.clear()
    assert browser.until(lambda: len(browser.frames) >= 2)
    frame = np.frombuffer(browser.frames[-1][1:], np.uint8).reshape(60, 3)
    assert (frame == [0, 0, 255]).all(), "the preview is not dimmed by the brightness setting"
    browser.send(cmd="set_param", name="color", value="not a colour")
    assert browser.until(lambda: any(m["level"] == "error" for m in browser.logs)), "bad input is reported, not fatal"
    browser.send(cmd="no_such_command")
    assert browser.until(lambda: any("unknown command" in m["text"] for m in browser.logs))
    browser.send(cmd="set", key="brightness", value=5)
    assert browser.until(lambda: browser.last["state"]["brightness"] == 1.0), "values are clamped"


def test_live_switch_streams_to_the_controller_and_hands_back(app, browser, device):
    device.apply_state({"bri": 255})
    browser.send(cmd="set_pattern", slug="solid")
    browser.send(cmd="set_param", name="color", value="#ffffff")
    browser.send(cmd="set", key="brightness", value=1.0)
    browser.pump(0.8)
    assert device.ddp_frames == 0
    browser.send(cmd="set", key="live", value=True)
    assert wait_for(lambda: (device.snapshot() == 255).all())
    assert browser.until(lambda: browser.last["state"]["live"] is True)
    assert browser.until(lambda: browser.last["status"]["controller"].get("live") is True, timeout=6.0)
    browser.send(cmd="set", key="live", value=False)
    assert wait_for(lambda: device.info_json()["live"] is False, timeout=3.0)


def test_locate_tool_lights_one_led_and_restores_the_pattern(app, browser):
    browser.send(cmd="set_pattern", slug="candy-cane")
    browser.send(cmd="locate", index=17)
    assert browser.until(lambda: (browser.last["state"].get("tool") or {}).get("index") == 17)
    time.sleep(0.7)
    browser.frames.clear()
    browser.until(lambda: len(browser.frames) >= 2)
    frame = np.frombuffer(browser.frames[-1][1:], np.uint8).reshape(60, 3)
    assert (frame[17] == 255).all() and frame[16, 0] > 0 and frame[18, 2] > 0 and frame[30].sum() == 0
    browser.send(cmd="locate", index=999)
    assert browser.until(lambda: browser.last["state"]["tool"]["index"] == 59), "out-of-range indexes are clamped"
    browser.send(cmd="end_tool")
    assert browser.until(lambda: browser.last["state"]["tool"] is None and browser.last["state"]["pattern"] == "candy-cane")


def test_user_pattern_file_is_picked_up_without_a_restart(app, browser):
    browser.pump(0.5)
    path = app.project.patterns_dir / "fresh.py"
    path.write_text('from xmaslights import pattern\n@pattern("Fresh one")\ndef fresh(tree, t):\n    return [1, 0, 0]\n')
    assert browser.until(lambda: any(p["slug"] == "fresh-one" for p in browser.last["patterns"]["patterns"]), timeout=5.0)
    browser.send(cmd="set_pattern", slug="fresh-one")
    path.write_text('from xmaslights import pattern\n@pattern("Fresh one")\ndef fresh(tree, t):\n    return [0, 1, 0]\n')
    time.sleep(2.0)
    browser.frames.clear()
    assert browser.until(lambda: len(browser.frames) >= 2)
    assert np.frombuffer(browser.frames[-1][1:], np.uint8).reshape(60, 3)[0].tolist() == [0, 255, 0], "edited code is live"
    path.write_text("def broken(:\n")
    assert browser.until(lambda: "fresh.py" in browser.last["state"].get("pattern_errors", {}), timeout=5.0)


def test_bake_and_install_from_the_app(app, browser, device):
    device.apply_state({"bri": 255})
    browser.send(cmd="set_pattern", slug="candy-cane")
    browser.send(cmd="set", key="live", value=True)
    browser.send(cmd="loop_install", fps=12.5, boot=True)
    assert browser.until(lambda: browser.last.get("job:install", {}).get("state") == "done", timeout=20.0), browser.last.get("job:install")
    assert "Candy cane" in browser.last["job:install"]["text"]
    assert browser.until(lambda: len(browser.last["loops"]["items"]) == 1)
    item = browser.last["loops"]["items"][0]
    assert item["file"] == "xl-candy-cane.gif" and item["boot"] is True
    assert browser.last["state"]["live"] is False, "streaming is switched off so the loop is visible"
    assert wait_for(lambda: device.status_json()["mode"] == "effect" and device.status_json()["file"] == "xl-candy-cane.gif", timeout=5.0)
    browser.send(cmd="loop_remove", file="xl-candy-cane.gif")
    assert browser.until(lambda: browser.last["loops"]["items"] == [])


def test_flash_takes_over_the_tree_and_gives_it_back(app, browser, device):
    device.apply_state({"bri": 255})
    browser.send(cmd="flash", on=True)
    assert browser.until(lambda: browser.last.get("mapping", {}).get("flashing") is True)
    seen = set()

    def saw_all_on_and_all_off():
        snap = device.snapshot()
        if (snap[:, 1] == 255).all():
            seen.add("on")
        if device.info_json()["live"] and snap.max() == 0:
            seen.add("off")
        return seen == {"on", "off"}

    assert wait_for(saw_all_on_and_all_off, timeout=6.0, interval=0.005), seen
    assert (app.project.captures_dir / "sequence.json").is_file()
    browser.send(cmd="flash", on=False)
    assert browser.until(lambda: browser.last["mapping"]["flashing"] is False and browser.last["state"]["live"] is False)


def test_alignment_sliders_move_the_layout_and_save(app, browser):
    browser.pump(0.4)
    before = np.array(browser.last["layout"]["xyz"]).reshape(-1, 3)
    browser.send(cmd="align", turn=90, shift_side=0.2)
    assert browser.until(lambda: browser.last.get("adjust", {}).get("adjust", {}).get("turn") == 90)
    browser.pump(0.3)
    after = np.array(browser.last["layout"]["xyz"]).reshape(-1, 3)
    want = np.column_stack([-before[:, 1] + 0.2, before[:, 0], before[:, 2]])
    assert np.abs(after - want).max() < 2e-3
    browser.send(cmd="align_save")
    assert browser.until(lambda: browser.last["adjust"]["adjust"]["turn"] == 0)
    saved = Layout.load(app.project.layout_path)
    assert np.abs(saved.xyz - want).max() < 2e-3 and saved.meta["adjustments"][-1]["turn"] == 90


def test_adjusted_layout_keeps_the_floor_at_zero():
    base = Layout.synthetic_tree(50, seed=1)
    tilted = adjusted_layout(base, {"lean_side": 10.0, "lean_front": -5.0})
    assert tilted.z.min() == pytest.approx(0.0, abs=1e-6) and tilted.n == 50
    assert np.allclose(adjusted_layout(base, {}).xyz, base.xyz, atol=1e-5)
