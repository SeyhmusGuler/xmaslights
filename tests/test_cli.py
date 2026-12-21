import tomllib

import pytest

from xmaslights import Project
from xmaslights.cli import main
from xmaslights.controller import Controller
from xmaslights.doctor import inspect_controller


def test_init_writes_a_usable_project(tmp_path, capsys):
    assert main(["init", str(tmp_path / "t"), "--sim", "--leds", "500", "--strands", "250,250", "--name", "Test tree"]) == 0
    raw = tomllib.loads((tmp_path / "t" / "tree.toml").read_text())
    assert raw["tree"] == {"name": "Test tree", "leds": 500, "strands": [250, 250], "layout": "layout.json"}
    assert raw["controller"] == {"host": "127.0.0.1", "http_port": 8080, "ddp_port": 4048}
    p = Project.load(tmp_path / "t")
    assert p.leds == 500 and p.strands == [250, 250] and p.saved
    assert p.load_layout().kind == "guess" and p.load_layout().n == 500
    assert (p.patterns_dir / "example.py").is_file()
    with pytest.raises(SystemExit):
        main(["init", str(tmp_path / "t"), "--sim"])  # refuses to overwrite
    assert main(["init", str(tmp_path / "t"), "--sim", "--force", "--leds", "10"]) == 0
    assert Project.load(tmp_path / "t").leds == 10


def test_init_reads_led_setup_from_the_controller(tmp_path, device):
    args = ["init", str(tmp_path / "t"), "--host", device.host, "--http-port", str(device.http_port), "--ddp-port", str(device.ddp_port)]
    assert main(args) == 0
    p = Project.load(tmp_path / "t")
    assert p.leds == 60 and p.strands == [30, 30]


def test_init_rejects_inconsistent_strands(tmp_path):
    with pytest.raises(SystemExit):
        main(["init", str(tmp_path / "t"), "--sim", "--leds", "100", "--strands", "30,30"])


def test_example_pattern_loads_and_runs(tmp_path, capsys):
    main(["init", str(tmp_path / "t"), "--sim", "--leds", "20"])
    capsys.readouterr()
    assert main(["-C", str(tmp_path / "t"), "patterns"]) == 0
    out = capsys.readouterr().out
    assert "My first pattern  [example.py]" in out and "Rainbow rise" in out and "speed = 0.3 0..2" in out


def test_project_load_complains_helpfully(tmp_path):
    with pytest.raises(FileNotFoundError, match="xmaslights init"):
        Project.load(tmp_path)
    (tmp_path / "tree.toml").write_text('[tree]\nleds = 10\nstrands = [4, 4]\n')
    with pytest.raises(ValueError, match="add up to 8"):
        Project.load(tmp_path)


def test_layout_file_with_wrong_led_count_is_ignored_with_a_reason(tmp_path):
    from xmaslights import Layout

    main(["init", str(tmp_path), "--sim", "--leds", "20"])
    p = Project.load(tmp_path)
    Layout.synthetic_tree(30).save(p.layout_path)
    assert p.load_layout().kind == "guess"
    assert "30 LEDs" in p.layout_problem()
    Layout.synthetic_tree(20).save(p.layout_path)
    assert p.load_layout().kind == "mapped" and p.layout_problem() is None


def _levels(project, device):
    c = Controller(device.host, device.http_port, device.ddp_port)
    try:
        return inspect_controller(project, c)
    finally:
        c.close()


def test_doctor_clean_bill_and_specific_complaints(tmp_path, device):
    main(["init", str(tmp_path), "--host", device.host, "--http-port", str(device.http_port), "--ddp-port", str(device.ddp_port)])
    project = Project.load(tmp_path)
    device.apply_state({"bri": 255})
    res = _levels(project, device)
    assert not [m for lvl, m in res if lvl == "problem"]
    text = "\n".join(m for _, m in res)
    assert "60 LEDs, matching" in text and "'Image' effect present" in text and "GPIO 13" in text

    device.apply_cfg({"if": {"live": {"en": False, "no-gc": False}}})
    device.apply_state({"lor": 2, "bri": 40})
    project.leds, project.strands = 50, [50]
    res = _levels(project, device)
    problems = [m for lvl, m in res if lvl == "problem"]
    notes = "\n".join(m for lvl, m in res if lvl == "note")
    assert any("60 LEDs but tree.toml says 50" in m for m in problems)
    assert any("switched off" in m and "realtime" in m.lower() for m in problems)
    assert any("live override" in m for m in problems)
    assert "40/255" in notes and "gamma" in notes and "strands" in notes


def test_doctor_reports_unreachable_controller(tmp_path, capsys):
    main(["init", str(tmp_path), "--host", "127.0.0.1", "--http-port", "1", "--leds", "5"])
    assert main(["-C", str(tmp_path), "doctor"]) == 1
    out = capsys.readouterr().out
    assert "PROBLEM" in out and "cannot reach controller" in out


def test_play_streams_and_releases(tmp_path, device, capsys):
    main(["init", str(tmp_path), "--host", device.host, "--http-port", str(device.http_port), "--ddp-port", str(device.ddp_port)])
    device.apply_state({"bri": 255})
    rc = main(["-C", str(tmp_path), "play", "Solid", "-p", "color=#ffffff", "--seconds", "0.4", "--brightness", "1"])
    assert rc == 0 and device.ddp_frames > 5
    assert device.info_json()["live"] is False  # handed back as soon as it stopped
    with pytest.raises(SystemExit):
        main(["-C", str(tmp_path), "play", "Solid", "-p", "nonsense=1", "--seconds", "0.1"])
    with pytest.raises(SystemExit):
        main(["-C", str(tmp_path), "play", "No such pattern"])
