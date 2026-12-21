"""xmaslights: map, preview and run 3D light patterns on a WLED-driven tree."""

from . import fx
from .color import PALETTES, gradient, hsv, lerp, palette, parse_color
from .config import Project
from .controller import Controller
from .engine import Engine
from .layout import Layout, Status
from .patterns import Bool, Choice, Color, Float, Int, Pattern, pattern

__version__ = "0.1.0"

__all__ = [
    "fx",
    "hsv",
    "lerp",
    "gradient",
    "palette",
    "parse_color",
    "PALETTES",
    "Project",
    "Controller",
    "Engine",
    "Layout",
    "Status",
    "Pattern",
    "pattern",
    "Float",
    "Int",
    "Bool",
    "Color",
    "Choice",
]
