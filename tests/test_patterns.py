import textwrap

import numpy as np
import pytest

from conftest import wait_for
from xmaslights import Bool, Choice, Color, Engine, Float, Int, Layout, Pattern, pattern
from xmaslights import patterns as P
from xmaslights.color import gamma_lut
from xmaslights.engine import sanitize, to_duty

LAYOUTS = {
    "guess250": Layout.guess(250),
    "tree500": Layout.synthetic_tree(500, [250, 250], seed=4),
    "tiny": Layout.guess(7),
    "single": Layout([[0.0, 0.0, 0.0]]),
    "flat": Layout(np.column_stack([np.linspace(-1, 1, 30), np.zeros(30), np.zeros(30)])),
}
BUILTINS = [c for c in P.all_patterns() if c.source == "builtin"]


def test_starter_pack_is_there():
    names = {c.name for c in BUILTINS}
    assert len(BUILTINS) >= 16
    assert {"Solid", "Rainbow rise", "Snow", "Fire", "Comets", "Axes check", "Strands"} <= names
    assert all(c.description for c in BUILTINS), [c.name for c in BUILTINS if not c.description]


@pytest.mark.parametrize("cls", BUILTINS, ids=lambda c: c.slug)
@pytest.mark.parametrize("layout", LAYOUTS.values(), ids=LAYOUTS.keys())
def test_builtin_renders_valid_frames_on_any_layout(cls, layout):
    pat = cls()
    pat.setup(layout)
    for t in (0.0, 0.033, 1.7, 59.3, 3601.2):
        frame = sanitize(pat.render(layout, t, 1 / 30), layout.n)
        raw = np.asarray(pat.render(layout, t, 1 / 30), np.float32)
        assert np.isfinite(raw).all(), f"{cls.name} produced non-finite values at t={t}"
        assert raw.min() >= -1e-4 and raw.max() <= 1.0 + 1e-4, (cls.name, float(raw.min()), float(raw.max()))
        assert frame.shape == (layout.n, 3)


@pytest.mark.parametrize("cls", BUILTINS, ids=lambda c: c.slug)
def test_builtin_survives_extreme_parameters(cls):
    layout = LAYOUTS["tree500"]
    for pick in ("lo", "hi"):
        pat = cls()
        for name, p in cls.params.items():
            if hasattr(p, "lo"):
                pat.set(name, getattr(p, pick))
            elif isinstance(p, Choice):
                pat.set(name, p.options[0 if pick == "lo" else -1])
            elif isinstance(p, Bool):
                pat.set(name, pick == "hi")
        pat.setup(layout)
        for t in (0.0, 2.5, 100.0):
            raw = np.asarray(pat.render(layout, t, 1 / 30), np.float32)
            assert raw.shape == (500, 3) and np.isfinite(raw).all(), (cls.name, pick, t)
        loop = pat.loop_seconds()
        assert loop is None or (np.isfinite(loop) and loop > 0)


@pytest.mark.parametrize("cls", [c for c in BUILTINS if c.period is not None], ids=lambda c: c.slug)
def test_looping_patterns_really_loop(cls):
    layout = LAYOUTS["tree500"]
    pat = cls()
    pat.setup(layout)
    loop = pat.loop_seconds()
    assert loop and 0.2 < loop < 600
    for t in (0.0, 0.37 * loop, 0.9 * loop):
        a = sanitize(pat.render(layout, t, 0.03), 500)
        b = sanitize(pat.render(layout, t + loop, 0.03), 500)
        assert np.abs(a - b).max() < 2e-3, f"{cls.name}: frame at t and t+{loop:.2f}s differ by {np.abs(a - b).max():.4f}"
    # ...and are not simply static (except the ones that are meant to be)
    if cls.name not in ("Solid",):
        a = sanitize(pat.render(layout, 0.0, 0.03), 500)
        b = sanitize(pat.render(layout, loop * 0.31, 0.03), 500)
        assert np.abs(a - b).max() > 0.02, f"{cls.name} does not move"


def test_patterns_light_a_reasonable_share_of_the_tree():
    layout = LAYOUTS["tree500"]
    dark = []
    for cls in BUILTINS:
        pat = cls()
        pat.setup(layout)
        peak = max(float(sanitize(pat.render(layout, t, 0.03), 500).max(axis=1).mean()) for t in np.linspace(0, 9, 40))
        if peak < 0.02:
            dark.append((cls.name, round(peak, 4)))
    assert not dark, f"these never light more than a trace of the tree: {dark}"


def test_function_pattern_params_and_period():
    @pattern("zz test wave", speed=Float(0.5, 0, 2), tint=Color("#ff0000"), n=Int(2, 1, 5), on=Bool(True),
             mode=Choice("a", ["a", "b"]), period=lambda p: 1 / p["speed"])
    def wave(tree, t, speed, tint, n, on, mode):
        """Docstring becomes the description."""
        return tint * (0.5 + 0.5 * np.sin(tree.h * n + t * speed))[:, None]

    cls = P.get("zz test wave")
    try:
        assert cls.description == "Docstring becomes the description."
        d = cls.describe()
        assert [p["name"] for p in d["params"]] == ["speed", "tint", "n", "on", "mode"]
        assert d["params"][1]["default"] == "#ff0000" and d["params"][0]["max"] == 2 and d["loops"] is True
        pat = cls(speed=9)  # clamped to the declared range
        assert pat.values["speed"] == 2 and pat.loop_seconds() == 0.5
        pat.set("tint", "#00ff00"); pat.set("n", "4"); pat.set("on", "false")
        assert np.allclose(pat.values["tint"], [0, 1, 0]) and pat.values["n"] == 4 and pat.values["on"] is False
        assert pat.values_json()["tint"] == "#00ff00"
        with pytest.raises(ValueError):
            pat.set("mode", "c")
        with pytest.raises(KeyError):
            pat.set("nope", 1)
        out = pat.render(LAYOUTS["tiny"], 0.0, 0.0)
        assert out.shape == (7, 3) and out[:, 0].max() == 0 and out[:, 1].max() > 0
    finally:
        P._REGISTRY.pop(cls.slug, None)


def test_class_pattern_keeps_state():
    class Counter(Pattern):
        name = "zz counter"
        step = Float(0.25, 0, 1)

        def setup(self, tree):
            self.level = 0.0

        def render(self, tree, t, dt):
            self.level = min(1.0, self.level + self.step)
            return np.full((tree.n, 3), self.level, np.float32)

    eng = Engine(LAYOUTS["tiny"], fade_seconds=0)
    eng.set_pattern(Counter())
    assert [round(float(eng.step(0.1)[0, 0]), 2) for _ in range(5)] == [0.25, 0.5, 0.75, 1.0, 1.0]
    eng.set_param("step", 0.0)
    assert eng.pattern.step == 0.0


def test_user_patterns_load_reload_and_report_errors(tmp_path):
    d = tmp_path / "patterns"
    d.mkdir()
    (d / "mine.py").write_text(textwrap.dedent('''
        from xmaslights import pattern, Float
        @pattern("zz mine", level=Float(0.5, 0, 1))
        def mine(tree, t, level):
            return [level, 0, 0]
    '''))
    (d / "broken.py").write_text("this is not python !!!")
    (d / "_ignored.py").write_text("raise RuntimeError('never imported')")
    try:
        errors = P.load_user_dir(d)
        assert list(errors) == ["broken.py"] and "SyntaxError" in errors["broken.py"]
        cls = P.get("zz mine")
        assert cls.source == "user:mine.py"
        assert sanitize(cls().render(LAYOUTS["tiny"], 0, 0), 7)[0].tolist() == [0.5, 0, 0]
        (d / "mine.py").write_text(textwrap.dedent('''
            from xmaslights import pattern
            @pattern("zz renamed")
            def mine(tree, t):
                return [0, 1, 0]
        '''))
        (d / "broken.py").unlink()
        assert P.load_user_dir(d) == {}
        assert P.get("zz renamed").source == "user:mine.py"
        with pytest.raises(KeyError):
            P.get("zz mine")
        assert len([c for c in P.all_patterns() if c.source == "builtin"]) == len(BUILTINS)
    finally:
        P.load_user_dir(tmp_path / "nowhere")


# ---------------------------------------------------------------------- engine
def test_sanitize_accepts_sloppy_returns():
    assert sanitize([1, 0, 0], 4).shape == (4, 3)
    assert sanitize(np.linspace(0, 1, 4), 4)[:, 1].tolist() == pytest.approx([0, 1 / 3, 2 / 3, 1])
    assert sanitize(np.full((4, 3), 255, np.uint8), 4).max() == 1.0
    assert sanitize(np.array([[np.nan, 5.0, -3.0]] * 4), 4)[0].tolist() == [0, 1, 0]
    with pytest.raises(ValueError):
        sanitize(np.zeros((5, 3)), 4)


def test_to_duty_applies_brightness_then_gamma():
    v = np.array([[0.0, 0.5, 1.0]], np.float32)
    assert to_duty(v, 1.0, 1.0).tolist() == [[0, 128, 255]]
    assert to_duty(v, 1.0, 2.2).tolist() == [[0, round(0.5**2.2 * 255), 255]]
    assert abs(int(to_duty(v, 1.0, 2.2)[0, 1]) - int(gamma_lut(2.2)[128])) <= 1
    assert to_duty(v, 0.5, 2.0).tolist() == [[0, round(0.0625 * 255), round(0.25 * 255)]]


def test_broken_pattern_does_not_kill_the_engine():
    @pattern("zz boom")
    def boom(tree, t):
        raise RuntimeError("kaboom")

    try:
        eng = Engine(LAYOUTS["tiny"], fade_seconds=0)
        eng.set_pattern("zz boom")
        frame = eng.step(0.03)
        assert frame.shape == (7, 3) and "kaboom" in eng.error
        eng.set_pattern("Solid", color="#ffffff")
        assert eng.step(0.03).min() > 0.99 and eng.error is None
    finally:
        P._REGISTRY.pop("zz-boom", None)


def test_crossfade_blends_old_into_new():
    eng = Engine(LAYOUTS["tiny"], fade_seconds=1.0)
    eng.set_pattern("Solid", color="#ff0000")
    eng.step(0.1)
    eng.set_pattern("Solid", color="#0000ff")
    a = eng.step(0.25)[0]
    assert a[0] == pytest.approx(0.75, abs=0.02) and a[2] == pytest.approx(0.25, abs=0.02)
    b = eng.step(0.80)[0]
    assert b[0] == pytest.approx(0.0, abs=1e-6) and b[2] == pytest.approx(1.0, abs=1e-6)


def test_engine_streams_to_the_controller_only_when_live(device, controller):
    controller.wled.post_state({"bri": 255})
    layout = Layout.guess(60, [30, 30])
    eng = Engine(layout, controller, fps=60, brightness=0.5, gamma=2.0, fade_seconds=0)
    seen = []
    eng.add_listener(seen.append)
    eng.set_pattern("Solid", color="#ffffff")
    eng.start()
    try:
        assert wait_for(lambda: len(seen) > 5)
        assert device.ddp_frames == 0, "nothing may be sent before going live"
        assert seen[-1].dtype == np.uint8 and (seen[-1] == 255).all(), "preview is not dimmed by brightness"
        eng.set_live(True)
        want = round(0.5 ** 2.0 * 255)
        assert wait_for(lambda: (device.snapshot() == want).all())
        assert 30 < eng.stats["fps"] < 90
        eng.set_live(False)
        assert wait_for(lambda: controller.wled.info()["live"] is False, timeout=2.0)
    finally:
        eng.stop()


def test_override_sends_duty_values_untouched(device, controller):
    controller.wled.post_state({"bri": 255})
    eng = Engine(Layout.guess(60), controller, brightness=0.1, gamma=2.8)
    frame = np.random.default_rng(0).integers(0, 256, (60, 3), dtype=np.uint8)
    eng.set_override(lambda now: frame)
    eng.live = True
    assert (eng.tick(0.03) == frame).all()
    assert wait_for(lambda: (device.snapshot() == frame).all())
