"""Command line entry point: xmaslights <command>."""

from __future__ import annotations

import argparse
import sys
import time
import webbrowser
from pathlib import Path

from . import __version__
from .config import CONFIG_NAME, ControllerConfig, Project

SIM_HTTP_PORT = 8080

EXAMPLE_PATTERN = '''"""Your own patterns live in this folder.

Save a file here and the app picks the change up within a second: no restart.
'tree' gives you one number per LED:

    tree.x, tree.y, tree.z    position (z is up; the viewer stands at -y)
    tree.r, tree.angle        distance from the trunk, angle around it in turns (0..1)
    tree.h                    height as a fraction, 0 at the bottom and 1 at the top
    tree.i, tree.u            wiring order: index, and index as a fraction 0..1

Return one colour per LED, as numbers from 0 to 1.
"""

import numpy as np

from xmaslights import Color, Float, fx, hsv, pattern


@pattern(
    "My first pattern",
    speed=Float(0.3, 0.0, 2.0),
    colour=Color("#ff3fa4"),
    period=lambda p: 1 / max(p["speed"], 1e-3),   # seconds until it repeats; lets it be baked as a loop
)
def my_first_pattern(tree, t, speed, colour):
    """A soft wave of one colour climbing the tree."""
    wave = 0.5 + 0.5 * np.sin(fx.TAU * (tree.h * 2 - t * speed))
    return colour * wave[:, None]
'''


# --------------------------------------------------------------------- helpers
def _project(args, *, required: bool = True) -> Project:
    start = getattr(args, "project", None)
    try:
        return Project.load(start)
    except FileNotFoundError as e:
        if required:
            sys.exit(f"error: {e}")
        return Project.ephemeral(start)


def _controller(project: Project):
    from .controller import Controller

    return Controller.from_project(project)


def _ints(text: str) -> list[int]:
    return [int(p) for p in text.replace(" ", "").split(",") if p]


def _params(pairs) -> dict:
    out = {}
    for item in pairs or []:
        if "=" not in item:
            sys.exit(f"error: parameter {item!r} should look like name=value")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _sleep_forever() -> None:
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


# -------------------------------------------------------------------- commands
def cmd_init(args) -> int:
    root = Path(args.dir).expanduser().resolve()
    if (root / CONFIG_NAME).exists() and not args.force:
        sys.exit(f"error: {root / CONFIG_NAME} already exists (use --force to overwrite it)")
    leds = args.leds
    strands = _ints(args.strands) if args.strands else None
    host = args.host
    http_port, ddp_port = args.http_port, args.ddp_port
    if args.sim:
        host = host or "127.0.0.1"
        http_port = http_port or SIM_HTTP_PORT
    host = host or "192.168.1.50"
    http_port = http_port or 80
    ddp_port = ddp_port or 4048
    asked = None
    if not args.sim and args.host and (leds is None or strands is None):
        from .controller import Controller, WledError

        c = Controller(host, http_port, ddp_port)
        try:
            cfg = c.wled.cfg()
            outputs = [int(b.get("len", 0)) for b in cfg.get("hw", {}).get("led", {}).get("ins", []) if b.get("len")]
            if outputs:
                asked = outputs
                strands = strands or outputs
                leds = leds or sum(outputs)
        except WledError as e:
            print(f"note: could not read the LED setup from {host}: {e}")
        finally:
            c.close()
    if leds is None:
        leds = sum(strands) if strands else 250
    if strands is None:
        strands = [leds]
    if sum(strands) != leds:
        sys.exit(f"error: strands {strands} add up to {sum(strands)}, not {leds}")
    project = Project(root=root, name=args.name or root.name, leds=leds, strands=strands,
                      controller=ControllerConfig(host, http_port, ddp_port))
    project.write_config(overwrite=args.force)
    for d in (project.patterns_dir, project.captures_dir, project.bakes_dir):
        d.mkdir(parents=True, exist_ok=True)
    example = project.patterns_dir / "example.py"
    if not example.exists():
        example.write_text(EXAMPLE_PATTERN, encoding="utf-8")
    ignore = root / ".gitignore"
    if not ignore.exists():
        ignore.write_text("captures/\n.xmaslights/\n", encoding="utf-8")
    print(f"created {project.config_path}")
    print(f"  {leds} LEDs on {len(strands)} strand(s) {strands}" + ("  (read from the controller)" if asked else ""))
    print(f"  controller: {host}  http {http_port}  ddp {ddp_port}" + ("  (simulator)" if args.sim else ""))
    where = "" if root == Path.cwd() else f" -C {args.dir}"
    if args.sim:
        print(f"next: xmaslights{where} app --sim")
    else:
        print(f"next: xmaslights{where} doctor     then: xmaslights{where} app")
    return 0


def _make_sim(project: Project, args, *, free_ports: bool):
    from .sim import FakeWled

    c = project.controller
    local = c.host in ("127.0.0.1", "localhost")
    http_port = getattr(args, "http_port", None) or (c.http_port if local and not free_ports else 0)
    ddp_port = getattr(args, "ddp_port", None) or (c.ddp_port if local and not free_ports else 0)
    if not free_ports and not http_port:
        http_port = SIM_HTTP_PORT
    if not free_ports and not ddp_port:
        ddp_port = 4048
    fs_dir = (project.root / ".xmaslights" / "sim-fs") if project.saved else None
    return FakeWled(leds=project.leds, strands=project.strands, fs_dir=fs_dir, http_port=http_port,
                    ddp_port=ddp_port, seed=getattr(args, "seed", 0) or 0, name=f"{project.name} (sim)")


def cmd_sim(args) -> int:
    project = _project(args, required=False)
    if args.leds:
        project.leds = args.leds
        project.strands = _ints(args.strands) if args.strands else [args.leds]
    elif args.strands:
        project.strands = _ints(args.strands)
        project.leds = sum(project.strands)
    try:
        sim = _make_sim(project, args, free_ports=False).start()
    except OSError as e:
        sys.exit(f"error: could not start the simulator ({e}); is another one already running?")
    print(f"simulated controller: {project.leds} LEDs on strands {project.strands}")
    print(f"  virtual tree:  {sim.url}/")
    print(f"  JSON API:      {sim.url}/json/info      pixels (DDP): udp {sim.host}:{sim.ddp_port}")
    if project.saved:
        print(f"  its 'flash' is kept in {sim.fs_dir} so uploads survive a restart")
    print("Ctrl-C to stop")
    if args.open:
        webbrowser.open(sim.url + "/")
    _sleep_forever()
    sim.close()
    return 0


def cmd_app(args) -> int:
    from .app.server import App, run_app
    from .controller import Controller

    project = _project(args, required=False)
    if not project.saved and not args.sim:
        print(f"note: no {CONFIG_NAME} here; starting with the simulator and 250 LEDs. "
              "Run 'xmaslights init' to set up a real project.")
        args.sim = True
    sim = None
    if args.sim:
        sim = _make_sim(project, args, free_ports=True).start()
        controller = Controller(sim.host, sim.http_port, sim.ddp_port)
        project.controller = ControllerConfig(sim.host, sim.http_port, sim.ddp_port)
    else:
        controller = _controller(project)
    app = App(project, controller, sim=sim, host="0.0.0.0" if args.lan else "127.0.0.1", port=args.port)
    print(f"xmaslights app for '{project.name}' ({project.leds} LEDs)")
    print(f"  open  http://127.0.0.1:{args.port}/")
    if args.lan:
        print("  also reachable from other devices on your network at this computer's address")
    if sim is not None:
        print(f"  virtual tree (simulated controller): {sim.url}/")
    else:
        print(f"  controller: {controller.host}")
    print("Ctrl-C to stop")
    if args.open:
        webbrowser.open(f"http://127.0.0.1:{args.port}/")
    try:
        run_app(app)
    except OSError as e:
        sys.exit(f"error: could not start the app on port {args.port} ({e}); try --port")
    finally:
        controller.close()
        if sim is not None:
            sim.close()
    return 0


def cmd_patterns(args) -> int:
    from . import patterns as P

    project = _project(args, required=False)
    errors = P.load_user_dir(project.patterns_dir)
    for cls in P.all_patterns():
        tag = "" if cls.source == "builtin" else f"  [{cls.source[5:]}]"
        loops = "loops" if cls.period is not None else "never repeats"
        print(f"{cls.name}{tag}  ({loops})")
        if cls.description:
            print(f"    {cls.description}")
        for p in cls.params.values():
            spec = p.spec()
            rng = f" {spec['min']:g}..{spec['max']:g}" if "min" in spec else (f" {spec['options']}" if "options" in spec else "")
            print(f"    {p.name} = {spec['default']}{rng}")
    for name, err in errors.items():
        print(f"\n{name} could not be loaded:\n{err}", file=sys.stderr)
    return 1 if errors else 0


def _run_engine(project: Project, setup, seconds: float | None) -> int:
    from .engine import Engine

    controller = _controller(project)
    engine = Engine(project.load_layout(), controller, fps=project.output.fps,
                    brightness=project.output.brightness, gamma=project.output.gamma)
    setup(engine)
    engine.set_live(True)
    engine.start()
    try:
        if seconds:
            time.sleep(seconds)
        else:
            _sleep_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        controller.release()
        controller.close()
    if engine.error:
        print(engine.error, file=sys.stderr)
        return 1
    return 0


def cmd_play(args) -> int:
    from . import patterns as P

    project = _project(args)
    P.load_user_dir(project.patterns_dir)
    try:
        cls = P.get(args.pattern)
    except KeyError as e:
        sys.exit(f"error: {e.args[0]}")
    if args.brightness is not None:
        project.output.brightness = args.brightness
    try:
        inst = cls(**_params(args.param))
    except (ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
    unknown = set(_params(args.param)) - set(cls.params)
    if unknown:
        sys.exit(f"error: {cls.name!r} has no parameter(s) {sorted(unknown)}; it has {sorted(cls.params)}")
    print(f"playing '{cls.name}' on {project.controller.host} at brightness {project.output.brightness:g}"
          + (f" for {args.seconds:g} s" if args.seconds else "; Ctrl-C to stop"))
    return _run_engine(project, lambda eng: eng.set_pattern(inst), args.seconds)


def cmd_locate(args) -> int:
    from .app.server import Locate

    project = _project(args)
    if not 0 <= args.index < project.leds:
        sys.exit(f"error: LED index must be 0..{project.leds - 1}")
    print(f"LED {args.index} is white; red neighbours lead to LED 0, blue ones to LED {project.leds - 1}. Ctrl-C to stop")
    project.output.brightness = args.brightness
    return _run_engine(project, lambda eng: eng.set_pattern(Locate(args.index)), args.seconds)


def cmd_doctor(args) -> int:
    from .doctor import run_doctor

    project = _project(args)
    return run_doctor(project)


# --------------------------------------------------------------- standalone
def _pattern_from_args(project: Project, args):
    from . import patterns as P

    P.load_user_dir(project.patterns_dir)
    try:
        cls = P.get(args.pattern)
    except KeyError as e:
        sys.exit(f"error: {e.args[0]}")
    params = _params(args.param)
    unknown = set(params) - set(cls.params)
    if unknown:
        sys.exit(f"error: {cls.name!r} has no parameter(s) {sorted(unknown)}; it has {sorted(cls.params)}")
    try:
        return cls(**params)
    except (ValueError, KeyError) as e:
        sys.exit(f"error: {e}")


def cmd_bake(args) -> int:
    from .bake.deploy import encode_loop, loop_file_name
    from .bake.loop import render_loop

    project = _project(args)
    pattern = _pattern_from_args(project, args)
    layout = project.load_layout()
    baked = render_loop(pattern, layout, seconds=args.seconds, fps=args.fps)
    bri = project.output.brightness if args.brightness is None else args.brightness
    data = encode_loop(baked, brightness=bri, project_gamma=project.output.gamma, colors=args.colors)
    out = Path(args.output) if args.output else project.bakes_dir / loop_file_name(pattern.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    how = "it repeats exactly" if baked.join == "exact" else "its end is blended into its start"
    print(f"wrote {out}: {len(baked.frames)} frames, {baked.seconds:.1f} s at {baked.fps:.0f} fps, {len(data) / 1000:.0f} kB; {how}")
    return 0


def cmd_install(args) -> int:
    from .bake import deploy
    from .controller import WledError

    project = _project(args)
    controller = _controller(project)
    try:
        if args.pattern.lower().endswith(".gif") and Path(args.pattern).is_file():
            data = Path(args.pattern).read_bytes()
            title = args.name or Path(args.pattern).stem.removeprefix(deploy.LOOP_PREFIX)
            result = deploy.install(controller.wled, data, title, project.leds, boot=args.boot, play_now=not args.no_play)
            print(f"installed {result['file']} ({result['bytes'] // 1000} kB) as preset {result['preset']}")
        else:
            pattern = _pattern_from_args(project, args)
            result = deploy.bake_and_install(project, controller.wled, pattern, title=args.name, seconds=args.seconds,
                                             fps=args.fps, brightness=args.brightness, boot=args.boot,
                                             play_now=not args.no_play, log=print)
            print(f"loop: {result['seconds']:g} s at {result['fps']:g} fps, {result['colors']} colours per frame, "
                  f"{result['bytes'] // 1000} kB; {result['free_after_kb']} kB left on the controller")
        if not args.no_play:
            print("The controller is playing it now, by itself. Nothing on this computer needs to stay running.")
    except (deploy.DeployError, WledError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        controller.close()
    return 0


def cmd_loops(args) -> int:
    from .bake import deploy
    from .controller import WledError

    project = _project(args)
    controller = _controller(project)
    try:
        if args.remove:
            name = args.remove if args.remove.startswith(deploy.LOOP_PREFIX) else deploy.loop_file_name(args.remove)
            deploy.remove(controller.wled, name)
            print(f"removed {name}")
        if args.cycle is not None:
            done = deploy.set_playlist(controller.wled, args.cycle)
            print(f"rotating through {done['loops']} loops, {done['seconds_each']:g} s each, also after power-up" if done
                  else "rotation is off (it needs at least two installed loops and a time above zero)")
        items = deploy.installed(controller.wled)
        used, total = controller.wled.filesystem()
        print(f"loops on the controller ({used} of {total} kB used):")
        for it in items:
            print(f"  {it['file']:28s} {it['size'] / 1000:6.0f} kB  preset {it['preset']}" + ("  <- starts at power-up" if it["boot"] else ""))
        if not items:
            print("  none yet; try: xmaslights install \"Rainbow rise\" --boot")
    except (deploy.DeployError, WledError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        controller.close()
    return 0


# ------------------------------------------------------------------- mapping
FILMING_HELP = """
The tree is now flashing its code: a full flash, a dark gap, then {bits} quick patterns, every {cycle:.1f} s.

Filming, with the phone's normal (1x) camera, in a dim room:
  1. Stand where the whole tree fits in the picture.  Portrait usually fits best.
  2. Start recording.  Hold still, or rest the phone on something, until you have
     seen the full flash twice (about {hold:.0f} s).
  3. Move a few steps round the tree and do it again.  You can keep recording
     while you walk, or stop and start: both work.
  4. Four to six spots, as far apart as the room allows, give the best result.
     Each LED needs to be seen from two spots.
  5. Keep the zoom the same throughout.  If the LEDs look like big blurry blobs,
     tap one on screen and drag the brightness down.

Then copy the video(s) into
  {captures}
and run:  xmaslights map run
"""


def cmd_map_play(args) -> int:
    from .engine import Engine
    from .mapping.pipeline import sequence_for

    project = _project(args)
    seq = sequence_for(project, args.slot_ms, args.color)
    seq.save(project.captures_dir / "sequence.json")
    controller = _controller(project)
    if args.on_controller:
        from .bake import deploy
        from .controller import WledError

        try:
            result = deploy.install_flash(controller.wled, seq)
        except (deploy.DeployError, WledError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        finally:
            controller.close()
        print(FILMING_HELP.format(bits=seq.codebook.n_bits, cycle=seq.cycle_s, hold=2 * seq.cycle_s + 1,
                                  captures=project.captures_dir))
        print(f"The controller is flashing by itself (preset {result['preset']}, '{result['preset_name']}').")
        print("This computer is not needed while you film. Pick another preset in WLED, or run 'xmaslights loops', when done.")
        return 0
    engine = Engine(project.load_layout(), controller)
    t0 = time.monotonic()
    engine.set_override(lambda now: seq.frame_at(now - t0), fps=seq.stream_fps)
    engine.set_live(True)
    engine.start()
    print(FILMING_HELP.format(bits=seq.codebook.n_bits, cycle=seq.cycle_s, hold=2 * seq.cycle_s + 1,
                              captures=project.captures_dir))
    print("Ctrl-C to stop the flashing" if not args.seconds else f"flashing for {args.seconds:g} s")
    try:
        if args.seconds:
            time.sleep(args.seconds)
        else:
            _sleep_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        controller.release()
        controller.close()
    return 0


def _print_report(report: dict, project: Project) -> None:
    counts = report["counts"]
    names = {"triangulated": "measured from two or more viewpoints", "single_view": "seen from one viewpoint (depth estimated)",
             "interpolated": "not seen: placed between mapped neighbours", "extrapolated": "not seen: beyond the last mapped LED of a strand",
             "manual": "set by hand", "guess": "guessed"}
    print(f"\nLayout for {report['leds']} LEDs:")
    for key, n in counts.items():
        print(f"  {n:4d}  {names.get(key, key)}")
    print("\nViewpoints:")
    for v in report["views"]:
        state = f"used, fit {v['fit_px']} px" if v["used"] else f"not used ({v['problem'] or 'no reason recorded'})"
        print(f"  {v['index']}: {v['source']} #{v['stretch']}: {v['leds_identified']} LEDs identified; {state}")
    print(f"\nCamera field of view worked out as {report['fov_deg']} degrees.")
    for note in report["notes"]:
        print(f"note: {note}")
    print(f"\nSaved {project.layout_path}.  Check it in the app with the 'Axes check' pattern.")


def _map_solve(project: Project, args, views=None) -> int:
    from .mapping.pipeline import solve_project
    from .mapping.solve import SolveError

    try:
        result = solve_project(project, views, focal=getattr(args, "focal", None), fov_deg=getattr(args, "fov", None),
                               log=lambda m: print("  " + m))
    except SolveError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    _print_report(result.report, project)
    return 0


def cmd_map_decode(args) -> int:
    from .mapping.pipeline import decode_project, find_videos

    project = _project(args)
    videos = args.videos or find_videos(project)
    if not videos:
        sys.exit(f"error: no videos found in {project.captures_dir}; copy your recordings there or name them on the command line")
    views = decode_project(project, videos, force=args.force, log=print)
    print(f"{len(views)} viewpoint(s) decoded in total")
    return 0 if views else 1


def cmd_map_solve(args) -> int:
    return _map_solve(_project(args), args)


def cmd_map_flat(args) -> int:
    from .mapping.pipeline import decode_project, flat_project, load_views
    from .mapping.solve import SolveError

    project = _project(args)
    if args.videos:
        decode_project(project, args.videos, force=args.force, log=print)
    views = load_views(project)
    if args.videos:
        names = {Path(v).name for v in args.videos}
        views = [v for v in views if v.source in names] or views
    try:
        result = flat_project(project, views)
    except SolveError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    c = result.report["counts"]
    print(f"flat layout from {result.report['views'][0]['source']}: "
          + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in c.items()))
    for note in result.report["notes"]:
        print(f"  note: {note}")
    print(f"wrote {project.layout_path}")
    return 0


def cmd_map_run(args) -> int:
    from .mapping.pipeline import decode_project, find_videos, load_views

    project = _project(args)
    videos = args.videos or find_videos(project)
    if not videos:
        sys.exit(f"error: no videos found in {project.captures_dir}; copy your recordings there or name them on the command line")
    decode_project(project, videos, force=args.force, log=print)
    return _map_solve(project, args, load_views(project))


def cmd_map_status(args) -> int:
    from .mapping.pipeline import find_videos, load_views, sequence_for

    project = _project(args)
    seq = sequence_for(project)
    print(f"flash code: {seq.codebook.n_bits} bits, {seq.slot_ms:g} ms per slot, one cycle every {seq.cycle_s:.1f} s")
    videos = find_videos(project)
    print(f"videos in {project.captures_dir}: {len(videos)}")
    for v in videos:
        print(f"  {v.name}")
    views = load_views(project)
    print(f"decoded viewpoints: {len(views)}")
    for v in views:
        print(f"  {v.source} #{v.index}: {len(v.leds)} LEDs" + (f"  ({v.stats['problem']})" if "problem" in v.stats else ""))
    lay = project.load_layout()
    print(f"layout: {lay.kind}" + (f" ({lay.meta.get('created', '')})" if lay.kind == "mapped" else " (no layout.json yet)"))
    return 0


def cmd_map_sim_videos(args) -> int:
    from .layout import Layout
    from .mapping.pipeline import sequence_for
    from .sim.camera import TreeCamera, arc_of_views, write_video

    project = _project(args)
    tree = Layout.synthetic_tree(project.leds, project.strands, seed=args.seed)
    seq = sequence_for(project)
    seq.save(project.captures_dir / "sequence.json")
    size = (1920, 1080) if args.landscape else (1080, 1920)
    poses = arc_of_views(tree, args.views, arc_deg=args.arc, seed=args.seed, size=size,
                         distance=6.5 if args.landscape else 5.0)
    cam = TreeCamera(tree, seed=args.seed)
    seconds = args.seconds or 2 * seq.cycle_s + 1.5
    project.captures_dir.mkdir(parents=True, exist_ok=True)
    print(f"filming the simulated tree (shape {args.seed}) from {args.views} spots over a {args.arc:g} degree arc, {seconds:.1f} s each")
    for v, pose in enumerate(poses):
        path = project.captures_dir / f"sim_spot{v + 1}.mp4"
        kw = {} if not args.still else {"shake_deg": 0.0, "sway_deg": 0.0, "drift_deg": 0.0}
        n = write_video(path, cam.clip(pose, seq, seconds=seconds, fps=args.fps, view_id=v, **kw), fps=args.fps)
        print(f"  {path.name}: {n} frames")
    print("next: xmaslights map run")
    return 0


def cmd_map_export(args) -> int:
    project = _project(args)
    lay = project.load_layout()
    if lay.kind != "mapped":
        print("note: this project has no mapped layout yet; exporting the guessed spiral")
    path = lay.to_csv(args.file, header=args.header)
    print(f"wrote {path}: {lay.n} rows of x,y,z in LED order (z up, trunk at x=y=0, widest radius = 1)")
    return 0


# ---------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="xmaslights", description="Map, preview and run 3D light patterns on a WLED tree.")
    p.add_argument("--version", action="version", version=f"xmaslights {__version__}")
    p.add_argument("-C", "--project", metavar="DIR", help=f"project folder (default: here, or wherever {CONFIG_NAME} is found above)")
    sub = p.add_subparsers(dest="command", metavar="<command>")

    s = sub.add_parser("init", help=f"create a project ({CONFIG_NAME}) in a folder")
    s.add_argument("dir", nargs="?", default=".", help="folder to create the project in (default: here)")
    s.add_argument("--host", help="IP or hostname of the WLED controller")
    s.add_argument("--sim", action="store_true", help="point the project at the built-in simulator")
    s.add_argument("--leds", type=int, help="total LED count (read from the controller if it answers)")
    s.add_argument("--strands", help="LEDs per physical chain, e.g. 250,250")
    s.add_argument("--http-port", type=int)
    s.add_argument("--ddp-port", type=int)
    s.add_argument("--name")
    s.add_argument("--force", action="store_true", help="overwrite an existing project file")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("sim", help="run a simulated controller with a virtual tree")
    s.add_argument("--leds", type=int)
    s.add_argument("--strands")
    s.add_argument("--http-port", type=int)
    s.add_argument("--ddp-port", type=int)
    s.add_argument("--seed", type=int, default=0, help="shape of the virtual tree")
    s.add_argument("--open", action="store_true", help="open the virtual tree in a browser")
    s.set_defaults(fn=cmd_sim)

    s = sub.add_parser("app", help="run the web app (preview, patterns, live control)")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--lan", action="store_true", help="let other devices on the network open the app (e.g. your phone)")
    s.add_argument("--sim", action="store_true", help="use a built-in simulated controller instead of the real one")
    s.add_argument("--seed", type=int, default=0, help="shape of the simulated tree")
    s.add_argument("--open", action="store_true", help="open the app in a browser")
    s.set_defaults(fn=cmd_app)

    s = sub.add_parser("doctor", help="check the controller and its settings (read-only)")
    s.set_defaults(fn=cmd_doctor)

    s = sub.add_parser("patterns", help="list patterns and their parameters")
    s.set_defaults(fn=cmd_patterns)

    s = sub.add_parser("play", help="run one pattern on the tree from the terminal")
    s.add_argument("pattern")
    s.add_argument("-p", "--param", action="append", metavar="NAME=VALUE")
    s.add_argument("--seconds", type=float, help="stop after this long (default: until Ctrl-C)")
    s.add_argument("--brightness", type=float)
    s.set_defaults(fn=cmd_play)

    s = sub.add_parser("locate", help="light a single LED by index")
    s.add_argument("index", type=int)
    s.add_argument("--seconds", type=float)
    s.add_argument("--brightness", type=float, default=1.0)
    s.set_defaults(fn=cmd_locate)

    def loop_options(s, with_colors=False):
        s.add_argument("pattern", help="pattern name" + ("" if with_colors else ", or a .gif made by 'bake'"))
        s.add_argument("-p", "--param", action="append", metavar="NAME=VALUE")
        s.add_argument("--seconds", type=float, help="loop length; patterns that repeat by themselves use a whole number of repeats")
        s.add_argument("--fps", type=float, default=25.0, help="frames per second (25, 20, 12.5 ...)")
        s.add_argument("--brightness", type=float, help="0..1 (default: the project's brightness)")

    s = sub.add_parser("bake", help="render a pattern into a seamless loop file (GIF)")
    loop_options(s, with_colors=True)
    s.add_argument("--colors", type=int, default=128, help="colours per frame, 2..256")
    s.add_argument("-o", "--output")
    s.set_defaults(fn=cmd_bake)

    s = sub.add_parser("install", help="put a loop on the controller so it plays without this computer")
    loop_options(s)
    s.add_argument("--name", help="what to call it on the controller (default: the pattern's name)")
    s.add_argument("--boot", action="store_true", help="also start it whenever the controller powers up")
    s.add_argument("--no-play", action="store_true", help="install it but leave the controller showing what it shows now")
    s.set_defaults(fn=cmd_install)

    s = sub.add_parser("loops", help="list, remove or rotate the loops on the controller")
    s.add_argument("--remove", metavar="NAME")
    s.add_argument("--cycle", type=float, metavar="SECONDS", help="rotate through all loops, this long each (0 turns it off)")
    s.set_defaults(fn=cmd_loops)

    m = sub.add_parser("map", help="work out where every LED is from videos of the tree flashing a code")
    msub = m.add_subparsers(dest="map_command", metavar="<step>")
    s = msub.add_parser("play", help="make the tree flash its code so you can film it")
    s.add_argument("--slot-ms", type=float, help="length of each flash step (default 200; raise it if decoding struggles)")
    s.add_argument("--color", help="colour used for the flashes (default #00ff00)")
    s.add_argument("--seconds", type=float, help="stop after this long (default: until Ctrl-C)")
    s.add_argument("--on-controller", action="store_true",
                   help="store the flashing on the controller and let it run by itself, so you can film without this computer")
    s.set_defaults(fn=cmd_map_play)
    s = msub.add_parser("run", help="decode the videos in captures/ and build the layout (decode + solve)")
    s.add_argument("videos", nargs="*", help="video files (default: everything in the captures folder)")
    s.add_argument("--force", action="store_true", help="decode again even if a video was decoded before")
    s.add_argument("--fov", type=float, help="camera field of view along the longer side, in degrees, if you know it")
    s.add_argument("--focal", type=float, help="camera focal length in pixels, if you know it")
    s.set_defaults(fn=cmd_map_run)
    s = msub.add_parser("decode", help="only identify LEDs in the videos")
    s.add_argument("videos", nargs="*")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_map_decode)
    s = msub.add_parser("solve", help="only build the layout from videos decoded earlier")
    s.add_argument("--fov", type=float)
    s.add_argument("--focal", type=float)
    s.set_defaults(fn=cmd_map_solve)
    s = msub.add_parser("flat", help="quick layout from ONE viewpoint, with no depth (lights on a floor or wall)")
    s.add_argument("videos", nargs="*", help="video to decode first (default: use what is already decoded)")
    s.add_argument("--force", action="store_true", help="decode again even if the video was decoded before")
    s.set_defaults(fn=cmd_map_flat)
    s = msub.add_parser("status", help="show what has been filmed, decoded and solved")
    s.set_defaults(fn=cmd_map_status)
    s = msub.add_parser("export", help="write the layout as plain x,y,z rows")
    s.add_argument("file")
    s.add_argument("--header", action="store_true")
    s.set_defaults(fn=cmd_map_export)
    s = msub.add_parser("sim-videos", help="film the SIMULATED tree, to try the mapping steps without hardware")
    s.add_argument("--views", type=int, default=5)
    s.add_argument("--arc", type=float, default=90.0, help="how far round the tree the spots spread, in degrees")
    s.add_argument("--seconds", type=float)
    s.add_argument("--fps", type=float, default=30.0)
    s.add_argument("--seed", type=int, default=0, help="shape of the simulated tree (match the simulator's --seed)")
    s.add_argument("--landscape", action="store_true")
    s.add_argument("--still", action="store_true", help="no hand shake")
    s.set_defaults(fn=cmd_map_sim_videos)
    m.set_defaults(fn=lambda args: (m.print_help(), 2)[1])

    return p


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)  # show progress promptly even when output is piped
    except (AttributeError, ValueError):
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "fn", None):
        parser.print_help()
        return 2
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
