"""Project configuration: one folder with a tree.toml in it.

    tree.toml       what the tree is and where the controller lives
    layout.json     LED positions (written by the mapping step)
    patterns/       your own patterns (*.py), picked up automatically
    captures/       mapping videos and what was decoded from them
    bakes/          rendered loops ready to upload
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .layout import Layout

__all__ = ["Project", "ControllerConfig", "OutputConfig", "CONFIG_NAME", "find_project_root"]

CONFIG_NAME = "tree.toml"

TEMPLATE = """\
# xmaslights project file.  Edit by hand; nothing rewrites it.

[tree]
name = {name!r}
leds = {leds}                # total number of LEDs, in wiring order
strands = {strands}          # LEDs on each physically separate chain (one per controller output)
layout = "layout.json"   # LED positions; a guessed spiral is used until this file exists

[controller]
host = {host!r}       # IP or hostname of the WLED controller
http_port = {http_port}            # WLED web/JSON port (80 on real hardware)
ddp_port = {ddp_port}           # realtime pixel port (4048 on real hardware)

[output]
fps = 30                 # frames per second when streaming live
brightness = 0.5         # 0..1, applied by xmaslights before anything is sent
gamma = 2.2              # display value -> LED duty cycle
"""


@dataclass
class ControllerConfig:
    host: str = "127.0.0.1"
    http_port: int = 80
    ddp_port: int = 4048


@dataclass
class OutputConfig:
    fps: float = 30.0
    brightness: float = 0.5
    gamma: float = 2.2


def find_project_root(start=None) -> Path | None:
    """Walk up from start (default: cwd, or $XMASLIGHTS_PROJECT) looking for tree.toml."""
    if start is None:
        start = os.environ.get("XMASLIGHTS_PROJECT") or os.getcwd()
    p = Path(start).expanduser().resolve()
    if p.is_file():
        return p.parent
    for cand in [p, *p.parents]:
        if (cand / CONFIG_NAME).is_file():
            return cand
    return None


@dataclass
class Project:
    root: Path
    name: str = "tree"
    leds: int = 250
    strands: list[int] = field(default_factory=lambda: [250])
    layout_file: str = "layout.json"
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    saved: bool = False  # False for an in-memory project with no tree.toml

    # ------------------------------------------------------------------ paths
    @property
    def config_path(self) -> Path:
        return self.root / CONFIG_NAME

    @property
    def layout_path(self) -> Path:
        return self.root / self.layout_file

    @property
    def patterns_dir(self) -> Path:
        return self.root / "patterns"

    @property
    def captures_dir(self) -> Path:
        return self.root / "captures"

    @property
    def bakes_dir(self) -> Path:
        return self.root / "bakes"

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, start=None) -> "Project":
        root = find_project_root(start)
        if root is None:
            where = Path(start).resolve() if start else Path.cwd()
            raise FileNotFoundError(
                f"no {CONFIG_NAME} found in {where} or above it; run 'xmaslights init' there first"
            )
        with open(root / CONFIG_NAME, "rb") as f:
            raw = tomllib.load(f)
        tree = raw.get("tree", {})
        leds = int(tree.get("leds", 250))
        strands = [int(s) for s in tree.get("strands", [leds])]
        if sum(strands) != leds:
            raise ValueError(f"{root / CONFIG_NAME}: strands {strands} add up to {sum(strands)}, but leds = {leds}")
        c = raw.get("controller", {})
        o = raw.get("output", {})
        return cls(
            root=root,
            name=str(tree.get("name", root.name)),
            leds=leds,
            strands=strands,
            layout_file=str(tree.get("layout", "layout.json")),
            controller=ControllerConfig(
                host=str(c.get("host", "127.0.0.1")),
                http_port=int(c.get("http_port", 80)),
                ddp_port=int(c.get("ddp_port", 4048)),
            ),
            output=OutputConfig(
                fps=float(o.get("fps", 30.0)),
                brightness=float(o.get("brightness", 0.5)),
                gamma=float(o.get("gamma", 2.2)),
            ),
            saved=True,
        )

    @classmethod
    def ephemeral(cls, root=None, **kw) -> "Project":
        """A project that lives only in memory (used when there is no tree.toml)."""
        return cls(root=Path(root or os.getcwd()).resolve(), **kw)

    def write_config(self, overwrite: bool = False) -> Path:
        if self.config_path.exists() and not overwrite:
            raise FileExistsError(f"{self.config_path} already exists")
        self.root.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(
            TEMPLATE.format(
                name=self.name,
                leds=self.leds,
                strands=list(self.strands),
                host=self.controller.host,
                http_port=self.controller.http_port,
                ddp_port=self.controller.ddp_port,
            ),
            encoding="utf-8",
        )
        self.saved = True
        return self.config_path

    # ----------------------------------------------------------------- layout
    def load_layout(self) -> Layout:
        """The mapped layout if there is one that fits, otherwise a guessed spiral."""
        p = self.layout_path
        if p.is_file():
            lay = Layout.load(p)
            if lay.n == self.leds:
                if lay.strands != self.strands and sum(self.strands) == lay.n:
                    lay = lay.with_xyz(lay.xyz, strands=self.strands)
                return lay
        return Layout.guess(self.leds, self.strands)

    def layout_problem(self) -> str | None:
        """Why the saved layout is not being used, or None if all is well."""
        p = self.layout_path
        if not p.is_file():
            return None
        try:
            lay = Layout.load(p)
        except Exception as e:  # noqa: BLE001 - reported to the user verbatim
            return f"{p.name} could not be read: {e}"
        if lay.n != self.leds:
            return f"{p.name} has {lay.n} LEDs but tree.toml says {self.leds}; using a guessed layout"
        return None
