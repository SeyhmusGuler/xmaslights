import json
import time

import numpy as np
import pytest

from conftest import wait_for
from xmaslights.bake.gif import encode_gif
from xmaslights.color import gamma_lut
from xmaslights.controller import Controller, WledError
from xmaslights.controller.ddp import MAX_PIXELS_PER_PACKET, build_packets, parse_packet
from xmaslights.sim import FakeWled
from xmaslights.sim.device import IMAGE_FX_ID


# ------------------------------------------------------------------- DDP wire
def test_ddp_single_packet_layout():
    data = bytes(range(30))
    (pkt,) = build_packets(data, sequence=7)
    assert pkt[0] == 0x41  # version 1 + push
    assert pkt[1] == 7 and pkt[2] == 0x0B and pkt[3] == 1
    assert int.from_bytes(pkt[4:8], "big") == 0 and int.from_bytes(pkt[8:10], "big") == 30
    assert pkt[10:] == data
    p = parse_packet(pkt)
    assert p.push and p.offset == 0 and p.data == data and p.channels == 3


def test_ddp_splits_large_frames_and_pushes_last():
    n = 1100
    data = np.random.default_rng(0).integers(0, 256, n * 3, dtype=np.uint8).tobytes()
    pkts = build_packets(data, sequence=14)
    assert len(pkts) == 3
    parsed = [parse_packet(p) for p in pkts]
    assert [p.push for p in parsed] == [False, False, True]
    assert [p.sequence for p in parsed] == [14, 15, 1]  # wraps 15 -> 1, never 0
    assert [p.offset for p in parsed] == [0, MAX_PIXELS_PER_PACKET * 3, MAX_PIXELS_PER_PACKET * 6]
    assert b"".join(p.data for p in parsed) == data
    assert all(len(p) <= 1450 for p in pkts)


def test_ddp_parse_rejects_junk():
    assert parse_packet(b"") is None
    assert parse_packet(b"\x00" * 10) is None  # wrong version
    good = build_packets(b"\x01\x02\x03")[0]
    assert parse_packet(good[:-1]) is None  # shorter than its header claims
    assert parse_packet(bytes([good[0] | 0x02]) + good[1:]) is None  # query flag


# ------------------------------------------------------- realtime on the fake
def test_frame_reaches_leds_with_brightness(device, controller):
    frame = np.random.default_rng(1).integers(0, 256, (60, 3), dtype=np.uint8)
    controller.wled.post_state({"bri": 255})
    controller.show(frame)
    assert wait_for(lambda: (device.snapshot() == frame).all())
    assert controller.wled.info()["live"] is True and controller.wled.info()["lm"] == "DDP"
    controller.wled.post_state({"bri": 128})
    expect = (frame.astype(np.uint16) * 128 // 255).astype(np.uint8)
    assert wait_for(lambda: (device.snapshot() == expect).all())


def test_realtime_is_not_gamma_corrected_by_default_but_can_be(device, controller):
    frame = np.full((60, 3), 128, np.uint8)
    controller.wled.post_state({"bri": 255})
    controller.show(frame)
    assert wait_for(lambda: (device.snapshot() == 128).all())
    controller.wled.post_cfg({"if": {"live": {"no-gc": False}}})
    controller.show(frame)
    want = int(gamma_lut(2.2)[128])
    assert wait_for(lambda: (device.snapshot() == want).all())


def test_multi_packet_frame_shows_only_on_push(tmp_path):
    with FakeWled(leds=1000, fs_dir=tmp_path / "fs", fps=200) as dev:
        dev.apply_state({"bri": 255})
        a = np.full((1000, 3), 10, np.uint8)
        b = np.full((1000, 3), 200, np.uint8)
        for pkt in build_packets(a.tobytes()):
            dev.handle_ddp(pkt)
        dev.service(time.monotonic())
        assert (dev.snapshot() == 10).all()
        pkts = build_packets(b.tobytes())
        for pkt in pkts[:-1]:  # everything except the packet carrying PUSH
            dev.handle_ddp(pkt)
        dev.service(time.monotonic())
        assert (dev.snapshot() == 10).all(), "half-delivered frame must not be visible"
        dev.handle_ddp(pkts[-1])
        dev.service(time.monotonic())
        assert (dev.snapshot() == 200).all()


def test_realtime_times_out_back_to_the_preset(device, controller):
    controller.wled.post_cfg({"if": {"live": {"timeout": 3}}})  # 0.3 s
    controller.wled.post_state({"bri": 255, "seg": [{"id": 0, "fx": 0, "col": [[0, 0, 255]]}]})
    assert wait_for(lambda: (device.snapshot() == [0, 0, 255]).all())
    controller.show(np.full((60, 3), 77, np.uint8))
    assert wait_for(lambda: (device.snapshot() == 77).all())
    assert wait_for(lambda: (device.snapshot() == [0, 0, 255]).all(), timeout=2.0)
    assert controller.wled.info()["live"] is False


def test_release_hands_back_immediately(device, controller):
    controller.wled.post_state({"bri": 255, "seg": [{"id": 0, "fx": 0, "col": [[9, 9, 9]]}]})
    controller.show(np.full((60, 3), 250, np.uint8))
    assert wait_for(lambda: (device.snapshot() == 250).all())
    controller.release()
    assert wait_for(lambda: (device.snapshot() == gamma_lut(2.2)[9]).all(), timeout=1.0)


def test_live_override_ignores_stream(device, controller):
    controller.wled.post_state({"bri": 255, "lor": 2, "seg": [{"id": 0, "col": [[255, 255, 255]]}]})
    controller.show(np.zeros((60, 3), np.uint8))
    time.sleep(0.1)
    assert (device.snapshot() == 255).all()


def test_short_frame_only_touches_its_leds(device, controller):
    controller.wled.post_state({"bri": 255})
    controller.show(np.full((20, 3), 50, np.uint8))
    assert wait_for(lambda: (device.snapshot()[:20] == 50).all())
    assert (device.snapshot()[20:] == 0).all()  # realtime start clears the strip


# ------------------------------------------------------------------ HTTP API
def test_info_and_config_shape(device, controller):
    info = controller.wled.info()
    assert info["ver"].startswith("16.") and info["leds"]["count"] == 60 and info["fs"]["t"] > 900
    cfg = controller.wled.cfg()
    assert [b["len"] for b in cfg["hw"]["led"]["ins"]] == [30, 30]
    assert [b["start"] for b in cfg["hw"]["led"]["ins"]] == [0, 30]
    assert cfg["if"]["live"]["no-gc"] is True and cfg["light"]["gc"]["col"] == pytest.approx(2.2)
    assert controller.wled.effect_id("Image") == IMAGE_FX_ID
    assert controller.wled.effect_id("no such effect") is None


def test_upload_list_read_delete(device, controller):
    controller.wled.upload("hello.gif", b"GIF89a-not-really")
    names = {f["name"]: f["size"] for f in controller.wled.list_files()}
    assert names["hello.gif"] == 17
    assert controller.wled.read_file("hello.gif") == b"GIF89a-not-really"
    controller.wled.delete_file("hello.gif")
    assert "hello.gif" not in {f["name"] for f in controller.wled.list_files()}
    with pytest.raises(ValueError):
        controller.wled.upload("cfg.json", b"{}")


def test_upload_survives_binary_payloads_that_look_like_multipart(device, controller):
    payload = b"\r\n--boundary\r\n\x00\xff" * 50 + bytes(range(256))
    controller.wled.upload("blob.bin", payload)
    assert controller.wled.read_file("blob.bin") == payload


def test_filesystem_full_is_refused(device, controller):
    with pytest.raises(WledError):
        controller.wled.upload("huge.gif", b"x" * 1_100_000)


def test_unreachable_controller_raises_cleanly():
    c = Controller("127.0.0.1", http_port=1, ddp_port=9, timeout=0.3)
    with pytest.raises(WledError):
        c.wled.info()
    assert c.wled.ping() is False
    c.close()


def test_api_preset_roundtrip_and_boot(device, controller):
    content = {"on": True, "bri": 200, "seg": [{"id": 0, "start": 0, "stop": 60, "fx": 0, "col": [[1, 2, 3]]}]}
    controller.wled.save_preset(5, "five", content, boot=True)
    stored = controller.wled.presets()["5"]
    assert stored["n"] == "five" and "psave" not in stored and "o" not in stored and "bootps" not in stored
    assert controller.wled.cfg()["def"]["ps"] == 5 and controller.wled.info()["leds"]["bootps"] == 5
    controller.wled.post_state({"bri": 10, "seg": [{"id": 0, "col": [[99, 99, 99]]}]})
    controller.wled.apply_preset(5)
    st = controller.wled.state()
    assert st["ps"] == 5 and st["bri"] == 200 and st["seg"][0]["col"][0] == [1, 2, 3]
    # power cycle: state is lost, the boot preset comes back from the filesystem
    controller.wled.post_state({"bri": 3})
    controller.wled.reboot()
    st = controller.wled.state()
    assert st["ps"] == 5 and st["bri"] == 200
    controller.wled.delete_preset(5)
    assert "5" not in controller.wled.presets()


def test_playlist_cycles_presets(device, controller):
    for pid, col in ((1, [255, 0, 0]), (2, [0, 255, 0])):
        controller.wled.save_preset(pid, f"p{pid}", {"on": True, "bri": 255, "seg": [{"id": 0, "fx": 0, "col": [col]}]})
    controller.wled.save_preset(9, "cycle", {"playlist": {"ps": [1, 2], "dur": [2, 2], "transition": [0, 0], "repeat": 0}})
    controller.wled.apply_preset(9)
    seen = set()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and len(seen) < 2:
        px = tuple(int(v) for v in device.snapshot()[0])
        if px in ((255, 0, 0), (0, 255, 0)):
            seen.add(px)
        time.sleep(0.02)
    assert seen == {(255, 0, 0), (0, 255, 0)}
    assert controller.wled.state()["pl"] == 9


# -------------------------------------------------------------- Image effect
def _image_state(name, n=60, sx=128):
    return {"on": True, "bri": 255, "seg": [{"id": 0, "start": 0, "stop": n, "fx": IMAGE_FX_ID, "sx": sx, "ix": 0, "n": name}]}


def test_image_effect_maps_one_gif_pixel_per_led(device, controller):
    rng = np.random.default_rng(5)
    frames = [rng.integers(0, 256, (60, 3), dtype=np.uint8) for _ in range(3)]
    controller.wled.upload("loop.gif", encode_gif(frames, 12, 5, 30))  # 12 x 5 = 60 LEDs, 0.3 s per frame
    controller.wled.post_state(_image_state("loop.gif"))
    lut = gamma_lut(2.2)
    seen = set()
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline and len(seen) < 3:
        snap = device.snapshot()
        for k, f in enumerate(frames):
            if (snap == lut[f]).all():  # effects are gamma corrected by the controller
                seen.add(k)
        time.sleep(0.01)
    assert seen == {0, 1, 2}
    assert device.status_json()["fx"] == "Image" and device.status_json()["gif_error"] == ""


def test_image_effect_timing_follows_gif_delays(device, controller):
    frames = [np.full((60, 3), v, np.uint8) for v in (0, 255)]
    controller.wled.upload("blink.gif", encode_gif(frames, 60, 1, 10))  # 100 ms per frame
    controller.wled.post_state(_image_state("blink.gif"))
    time.sleep(0.3)
    changes, last, t0 = 0, None, time.monotonic()
    while time.monotonic() - t0 < 2.0:
        v = int(device.snapshot()[0, 0])
        if last is not None and v != last:
            changes += 1
        last = v
        time.sleep(0.002)
    assert 17 <= changes <= 22, changes  # 20 flips in 2 s at 10 frames per second


def test_image_effect_reports_missing_file(device, controller):
    controller.wled.post_state(_image_state("nope.gif"))
    assert wait_for(lambda: "not on the filesystem" in device.status_json()["gif_error"])
    assert (device.snapshot() == 0).all()


def test_image_effect_survives_a_power_cycle(tmp_path):
    fs = tmp_path / "fs"
    frame = np.arange(180, dtype=np.uint8).reshape(60, 3)
    with FakeWled(leds=60, fs_dir=fs, fps=100) as dev:
        c = Controller(dev.host, dev.http_port, dev.ddp_port)
        c.wled.upload("still.gif", encode_gif([frame], 60, 1, 10))
        c.wled.save_preset(3, "still", _image_state("still.gif"), boot=True)
        c.close()
    with FakeWled(leds=60, fs_dir=fs, fps=100) as dev:  # a brand new device over the same "flash"
        assert wait_for(lambda: (dev.snapshot() == gamma_lut(2.2)[frame]).all())
        assert json.loads((fs / "presets.json").read_text())["3"]["seg"][0]["n"] == "still.gif"
