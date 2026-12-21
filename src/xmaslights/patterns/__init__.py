"""Patterns: functions of (where each LED is, what time it is) -> colour per LED.

The short form is a decorated function:

    from xmaslights import pattern, Float, hsv

    @pattern("Rainbow rise", speed=Float(0.25, 0, 2), period=lambda p: 1 / max(p["speed"], 1e-3))
    def rainbow_rise(tree, t, speed):
        return hsv(tree.h - t * speed)

'tree' is the Layout (tree.x, tree.y, tree.z, tree.r, tree.angle, tree.h,
tree.i, tree.u, ...), 't' is seconds.  Return an (N, 3) array of 0..1 floats.
Keyword arguments after 'period' declare parameters; they become sliders.

Patterns that need memory between frames subclass Pattern instead and
implement setup() and render().
"""

from __future__ import annotations

import inspect
import re
import sys
import traceback
import types
from pathlib import Path

import numpy as np

from ..color import parse_color, to_hex

__all__ = [
    "Pattern",
    "pattern",
    "Param",
    "Float",
    "Int",
    "Bool",
    "Color",
    "Choice",
    "register",
    "get",
    "all_patterns",
    "load_builtin",
    "load_user_dir",
    "slugify",
]


# --------------------------------------------------------------------- params
class Param:
    """A user-adjustable value on a pattern.  Reads as its current value on an instance."""

    kind = "param"

    def __init__(self, default, label: str | None = None, help: str = ""):
        self.default = default
        self.label = label
        self.help = help
        self.name = ""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return obj._values[self.name]

    def __set__(self, obj, value):
        obj._values[self.name] = self.coerce(value)

    def coerce(self, value):
        return value

    def to_json(self, value):
        return value

    def spec(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "label": self.label or self.name.replace("_", " ").capitalize(),
            "help": self.help,
            "default": self.to_json(self.coerce(self.default)),
        }


class Float(Param):
    kind = "float"

    def __init__(self, default: float, lo: float = 0.0, hi: float = 1.0, step: float | None = None, **kw):
        super().__init__(float(default), **kw)
        self.lo, self.hi = float(lo), float(hi)
        self.step = step if step is not None else (self.hi - self.lo) / 200.0

    def coerce(self, value):
        return float(min(max(float(value), self.lo), self.hi))

    def spec(self):
        return {**super().spec(), "min": self.lo, "max": self.hi, "step": self.step}


class Int(Param):
    kind = "int"

    def __init__(self, default: int, lo: int = 0, hi: int = 10, **kw):
        super().__init__(int(default), **kw)
        self.lo, self.hi = int(lo), int(hi)

    def coerce(self, value):
        return int(min(max(int(round(float(value))), self.lo), self.hi))

    def spec(self):
        return {**super().spec(), "min": self.lo, "max": self.hi, "step": 1}


class Bool(Param):
    kind = "bool"

    def coerce(self, value):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)


class Color(Param):
    """A colour.  The pattern receives float32[3] in 0..1; the UI shows a colour picker."""

    kind = "color"

    def coerce(self, value):
        return parse_color(value)

    def to_json(self, value):
        return to_hex(value)


class Choice(Param):
    kind = "choice"

    def __init__(self, default, options, **kw):
        super().__init__(default, **kw)
        self.options = list(options)
        if default not in self.options:
            raise ValueError(f"default {default!r} is not one of {self.options}")

    def coerce(self, value):
        if value in self.options:
            return value
        for o in self.options:
            if str(o) == str(value):
                return o
        raise ValueError(f"{value!r} is not one of {self.options}")

    def spec(self):
        return {**super().spec(), "options": self.options}


# -------------------------------------------------------------------- pattern
def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "pattern"


class Pattern:
    """Base class.  Set 'name', declare Param attributes, implement render()."""

    name: str = ""
    description: str = ""
    period: float | None = None  # seconds for one seamless loop, or None if it never repeats
    source: str = "builtin"
    params: dict[str, Param] = {}
    slug: str = ""

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        params: dict[str, Param] = {}
        for klass in reversed(cls.__mro__):
            for key, val in vars(klass).items():
                if isinstance(val, Param):
                    params[key] = val
        cls.params = params
        if "name" in vars(cls) and cls.name:
            cls.slug = slugify(cls.name)

    def __init__(self, **values):
        self._values = {k: p.coerce(p.default) for k, p in self.params.items()}
        self.set_many(values)

    # ---- parameters
    def set(self, name: str, value) -> None:
        if name not in self.params:
            raise KeyError(f"{self.name!r} has no parameter {name!r}")
        self._values[name] = self.params[name].coerce(value)

    def set_many(self, values: dict) -> None:
        for k, v in (values or {}).items():
            if k in self.params:
                self.set(k, v)

    @property
    def values(self) -> dict:
        return dict(self._values)

    def values_json(self) -> dict:
        return {k: self.params[k].to_json(v) for k, v in self._values.items()}

    @classmethod
    def describe(cls) -> dict:
        return {
            "slug": cls.slug,
            "name": cls.name,
            "description": cls.description,
            "source": cls.source,
            "loops": cls.period is not None,
            "params": [p.spec() for p in cls.params.values()],
        }

    # ---- behaviour
    def loop_seconds(self) -> float | None:
        """Length of one seamless loop with the current parameters, or None."""
        p = type(self).period
        if p is None:
            return None
        v = float(p(self._values) if callable(p) else p)
        return v if np.isfinite(v) and v > 0 else None

    def setup(self, tree) -> None:
        """Called once before the first frame and again whenever the layout changes."""

    def render(self, tree, t: float, dt: float) -> np.ndarray:
        raise NotImplementedError


_REGISTRY: dict[str, type[Pattern]] = {}
_current_source = ["builtin"]


def register(cls: type[Pattern]) -> type[Pattern]:
    if not cls.name:
        raise ValueError(f"{cls.__name__} needs a name")
    cls.slug = slugify(cls.name)
    cls.source = _current_source[0]
    _REGISTRY[cls.slug] = cls
    return cls


def pattern(name: str | None = None, *, period=None, description: str = "", **params):
    """Decorator: turn a function f(tree, t, **params) or a Pattern subclass into a registered pattern."""
    bad = [k for k, v in params.items() if not isinstance(v, Param)]
    if bad:
        raise TypeError(f"pattern parameters must be Float/Int/Bool/Color/Choice, got {bad}")

    def wrap(obj):
        if inspect.isclass(obj) and issubclass(obj, Pattern):
            if name:
                obj.name = name
            if not obj.name:
                obj.name = obj.__name__
            if period is not None:
                obj.period = period
            if description:
                obj.description = description
            return register(obj)
        fn = obj
        sig = inspect.signature(fn)
        accepts_kw = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
        wanted = set(sig.parameters)
        wants_dt = "dt" in wanted

        def render(self, tree, t, dt):
            kw = self._values if accepts_kw else {k: v for k, v in self._values.items() if k in wanted}
            if wants_dt:
                return fn(tree, t, dt=dt, **kw)
            return fn(tree, t, **kw)

        attrs = dict(params)
        attrs.update(
            name=name or fn.__name__.replace("_", " ").capitalize(),
            description=description or (inspect.getdoc(fn) or "").split("\n")[0],
            period=period,
            render=render,
            __doc__=fn.__doc__,
            __module__=fn.__module__,
        )
        cls = type(fn.__name__, (Pattern,), attrs)
        for key, p in params.items():
            p.__set_name__(cls, key)
        register(cls)
        fn.pattern = cls
        return fn

    return wrap


def get(name: str) -> type[Pattern]:
    """Look a pattern up by slug or display name."""
    load_builtin()
    key = slugify(name)
    if key in _REGISTRY:
        return _REGISTRY[key]
    raise KeyError(f"no pattern called {name!r}; known: {', '.join(sorted(_REGISTRY))}")


def all_patterns() -> list[type[Pattern]]:
    load_builtin()
    return sorted(_REGISTRY.values(), key=lambda c: (c.source != "builtin", c.name.lower()))


_builtin_loaded = [False]


def load_builtin() -> None:
    if _builtin_loaded[0]:
        return
    _builtin_loaded[0] = True
    _current_source[0] = "builtin"
    from . import builtin  # noqa: F401  (registers on import)


def load_user_dir(path) -> dict[str, str]:
    """(Re)load every *.py in a folder as user patterns.

    Returns {file name: error text} for files that failed; the rest are
    registered.  Patterns from files that have disappeared are dropped.
    """
    load_builtin()
    path = Path(path)
    errors: dict[str, str] = {}
    for slug in [s for s, c in _REGISTRY.items() if c.source.startswith("user:")]:
        del _REGISTRY[slug]
    if not path.is_dir():
        return errors
    for f in sorted(path.glob("*.py")):
        if f.name.startswith("_"):
            continue
        _current_source[0] = f"user:{f.name}"
        mod_name = f"xmaslights_user_patterns.{f.stem}"
        try:
            # Compile from the source text every time.  Going through the import system would reuse cached
            # bytecode when a file is saved twice within a second, and the edit would silently not show.
            module = types.ModuleType(mod_name)
            module.__file__ = str(f)
            sys.modules[mod_name] = module
            exec(compile(f.read_text(encoding="utf-8"), str(f), "exec"), module.__dict__)
        except Exception:  # noqa: BLE001 - shown to the user in the app
            errors[f.name] = traceback.format_exc(limit=6)
            for slug in [s for s, c in _REGISTRY.items() if c.source == f"user:{f.name}"]:
                del _REGISTRY[slug]
        finally:
            _current_source[0] = "builtin"
    return errors
