import io

import numpy as np
import pytest
from PIL import Image

from conftest import wait_for
from xmaslights import Layout, Pattern, patterns as P
from xmaslights.bake import deploy
from xmaslights.bake.gif import decode_gif, encode_gif, lzw_decode, lzw_encode, quantize
from xmaslights.bake.loop import render_loop, snap_fps
from xmaslights.color import gamma_lut
from xmaslights.engine import to_duty


# ------------------------------------------------------------------ GIF codec
def test_lzw_round_trips_including_table_overflow():
    rng = np.random.default_rng(1)
    for n, k, mcs in [(0, 2, 2), (1, 2, 2), (500, 256, 8), (500, 4, 2), (60000, 256, 8), (30000, 2, 2)]:
        idx = rng.integers(0, k, n)
        assert lzw_decode(lzw_encode(idx, mcs), mcs) == idx.tolist()
    runs = np.repeat(rng.integers(0, 200, 300), rng.integers(1, 80, 300))
    assert lzw_decode(lzw_encode(runs, 8), 8) == runs.tolist()


def test_quantize_is_exact_when_it_can_be_and_close_otherwise():
    rng = np.random.default_rng(2)
    few = rng.integers(0, 255, (40, 3)).astype(np.uint8)[rng.integers(0, 40, 500)]
    pal, ix = quantize(few)
    assert len(pal) <= 40 and (pal[ix] == few).all()
    ramp = np.clip(np.column_stack([np.linspace(0, 255, 500), np.linspace(255, 0, 500), 128 + 100 * np.sin(np.linspace(0, 20, 500))]), 0, 255).astype(np.uint8)
    pal, ix = quantize(ramp, 256)
    assert len(pal) <= 256 and np.abs(pal[ix].astype(int) - ramp).max() <= 3


@pytest.mark.parametrize("w,h,shared", [(25, 20, False), (250, 1, True), (50, 10, False)])
def test_gif_agrees_with_pillow_frame_for_frame(w, h, shared):
    rng = np.random.default_rng(3)
    n = w * h
    if shared:
        base = rng.integers(0, 256, (30, 3)).astype(np.uint8)
        frames = [base[rng.integers(0, 30, n)] for _ in range(6)]
    else:
        frames = [rng.integers(0, 256, (20, 3)).astype(np.uint8)[rng.integers(0, 20, n)] for _ in range(6)]
    delays = [2, 3, 4, 5, 2, 10]
    data = encode_gif(frames, w, h, delays)
    mine = decode_gif(data)
    im = Image.open(io.BytesIO(data))
    assert im.size == (w, h) and im.n_frames == 6 and mine.loop == 0
    for k, f in enumerate(frames):
        im.seek(k)
        pil = np.asarray(im.convert("RGB")).reshape(-1, 3)
        assert (pil == f).all() and (mine.frames[k].reshape(-1, 3) == f).all()
        assert im.info["duration"] == delays[k] * 10 == mine.delays_ms[k]


def test_gif_rejects_bad_input():
    with pytest.raises(ValueError):
        encode_gif([], 5, 5)
    with pytest.raises(ValueError):
        encode_gif([np.zeros((24, 3), np.uint8)], 5, 5)
    with pytest.raises(ValueError):
        decode_gif(b"not a gif at all")


# ------------------------------------------------------------------- baking
def test_snap_fps_only_offers_rates_a_gif_can_hold():
    assert snap_fps(25) == (25.0, 4) and snap_fps(30) == (pytest.approx(33.33, abs=0.01), 3)
    assert snap_fps(1000) == (50.0, 2) and snap_fps(1) == (10.0, 10)


def test_periodic_pattern_bakes_to_an_exact_loop():
    layout = Layout.guess(60)
    pat = P.get("Rainbow rise")(speed=0.5)  # repeats every 2 s
    baked = render_loop(pat, layout, fps=25)
    assert baked.join == "exact" and baked.frames.shape == (50, 60, 3) and baked.seconds == pytest.approx(2.0)
    step = np.abs(np.diff(baked.frames, axis=0)).max(axis=(1, 2))
    wrap = np.abs(baked.frames[0] - baked.frames[-1]).max()
    assert wrap <= step.max() * 1.05, "the jump from last frame to first must be no bigger than any other step"
    longer = render_loop(pat, layout, seconds=7.1, fps=25)  # nearest whole number of periods: 4 -> 8 s
    assert longer.seconds == pytest.approx(8.0)


def test_non_repeating_pattern_is_crossfaded_shut():
    layout = Layout.synthetic_tree(80, seed=1)
    baked = render_loop(P.get("Fire")(), layout, seconds=4, fps=20, crossfade=1.0)
    assert baked.join == "crossfade" and baked.frames.shape[0] == 80
    step = np.abs(np.diff(baked.frames, axis=0)).mean(axis=(1, 2))
    wrap = np.abs(baked.frames[0] - baked.frames[-1]).mean()
    assert wrap < 2.5 * np.median(step), (wrap, np.median(step))


def test_stateful_pattern_can_be_baked():
    class Drift(Pattern):
        name = "zz drift"

        def setup(self, tree):
            self.x = np.zeros(tree.n, np.float32)

        def render(self, tree, t, dt):
            self.x = (self.x + dt * 0.5 + tree.u * 0.01) % 1.0
            return np.repeat(self.x[:, None], 3, axis=1)

    baked = render_loop(Drift(), Layout.guess(20), seconds=2, fps=10)
    assert baked.frames.shape == (20, 20, 3) and np.isfinite(baked.frames).all()


# ----------------------------------------------------------------- deploying
def test_gif_shape_always_multiplies_out():
    for n in (1, 2, 7, 60, 250, 331, 500, 641, 1000, 2048):
        w, h = deploy.gif_shape(n)
        assert w <= 320 and h <= 320 and w * h in (n, n + 1), (n, w, h)
    assert deploy.gif_shape(250) == (250, 1) and deploy.gif_shape(500) == (250, 2)


def test_installed_loop_plays_what_the_live_stream_would_show(device, controller):
    layout = Layout.guess(60, [30, 30])
    pat = P.get("Bands")(speed=0.5, bands=1.0)  # 2 s loop
    baked = render_loop(pat, layout, fps=10)
    data = deploy.encode_loop(baked, brightness=0.6, project_gamma=2.2, device_gamma=deploy.device_gamma(controller.wled), colors=256)
    controller.wled.post_state({"bri": 255})
    result = deploy.install(controller.wled, data, "Bands", 60, boot=True)
    assert result["file"] == "xl-bands.gif" and result["preset"] == 101 and result["boot"]
    # every frame the controller shows must be (within rounding) the duty cycles live streaming would send
    want = [to_duty(f, 0.6, 2.2).astype(int) for f in baked.frames]
    seen = set()

    def all_frames_seen():
        snap = device.snapshot().astype(int)
        for k, w in enumerate(want):
            if np.abs(snap - w).max() <= 3:
                seen.add(k)
        return len(seen) == len(want)

    assert wait_for(all_frames_seen, timeout=6.0, interval=0.005), f"saw {len(seen)} of {len(want)} frames"
    (item,) = deploy.installed(controller.wled)
    assert item == {"file": "xl-bands.gif", "size": len(data), "preset": 101, "name": "xl: Bands", "boot": True}
    # replacing keeps the same file and preset
    again = deploy.install(controller.wled, data, "Bands", 60)
    assert again["preset"] == 101 and len(deploy.installed(controller.wled)) == 1
    # power cycle with no computer: it comes back by itself
    controller.wled.reboot()
    assert wait_for(lambda: device.status_json()["file"] == "xl-bands.gif" and not device.status_json()["gif_error"])
    assert wait_for(lambda: device.snapshot().max() > 0)
    deploy.remove(controller.wled, "xl-bands.gif")
    assert deploy.installed(controller.wled) == [] and controller.wled.info()["leds"]["bootps"] == 0


def test_install_refuses_wrong_led_count_missing_effect_and_no_space(device, controller, monkeypatch):
    frames = [np.zeros((60, 3), np.uint8)]
    data = encode_gif(frames, 60, 1, 10)
    with pytest.raises(deploy.DeployError, match="set up for 60"):
        deploy.install(controller.wled, data, "x", 59)
    with pytest.raises(deploy.DeployError, match="kB is free"):
        deploy.install(controller.wled, b"G" * 990_000, "big", 60)
    monkeypatch.setattr(type(controller.wled), "effects", lambda self: ["Solid", "Blink"])
    with pytest.raises(deploy.DeployError, match="no 'Image' effect"):
        deploy.install(controller.wled, data, "x", 60)


def test_fit_loop_trades_quality_for_size():
    rng = np.random.default_rng(0)
    layout = Layout.guess(500)
    frames = rng.random((200, 500, 3)).astype(np.float32)  # worst case: noise does not compress
    from xmaslights.bake.loop import Baked

    baked = Baked(frames, 25.0, 4, "noise", "exact")
    roomy = deploy.fit_loop(baked, 10_000_000)
    assert roomy.colors == 128 and roomy.fps == 25 and not roomy.reduced
    tight = deploy.fit_loop(baked, 60_000)
    assert len(tight.data) <= 60_000 and (tight.colors < 128 or tight.fps < 25) and tight.reduced
    assert tight.seconds == pytest.approx(roomy.seconds, rel=0.02), "squeezing must not change how long the loop lasts"
    with pytest.raises(deploy.DeployError, match="does not fit"):
        deploy.fit_loop(baked, 5_000)
    assert layout.n == 500


def test_playlist_cycles_installed_loops_and_becomes_boot(device, controller):
    controller.wled.post_state({"bri": 255})
    for title, value in (("One", 200), ("Two", 40)):
        frames = [np.full((60, 3), value, np.uint8)]
        deploy.install(controller.wled, encode_gif(frames, 60, 1, 10), title, 60, play_now=False)
    assert deploy.set_playlist(controller.wled, 0.3)["loops"] == 2
    levels = set()
    lut = gamma_lut(deploy.device_gamma(controller.wled))

    def both_seen():
        v = int(device.snapshot()[0, 0])
        if v in (int(lut[200]), int(lut[40])):
            levels.add(v)
        return len(levels) == 2

    assert wait_for(both_seen, timeout=4.0)
    boot = controller.wled.info()["leds"]["bootps"]
    assert controller.wled.presets()[str(boot)]["n"] == deploy.PLAYLIST_NAME
    assert deploy.set_playlist(controller.wled, 0) is None
    assert deploy.PLAYLIST_NAME not in [p.get("n") for p in controller.wled.presets().values() if isinstance(p, dict)]
