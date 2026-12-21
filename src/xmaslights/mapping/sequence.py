"""What the tree shows while it is being filmed, slot by slot.

One cycle:

    slot 0        every LED on      the "flash" a person can count
    slot 1        every LED off     lets the decoder find the start of the cycle
    slots 2..n+1  code bits         half the LEDs on, per the Codebook

The cycle repeats for as long as you like, so there is nothing to start or
stop in step with the camera: any stretch of video that contains one whole
cycle can be decoded.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from ..color import parse_color
from .codes import Codebook

__all__ = ["Sequence"]

SLOT_ON = 0
SLOT_OFF = 1
FIRST_CODE_SLOT = 2


@dataclass(frozen=True)
class Sequence:
    codebook: Codebook
    slot_ms: float = 200.0
    color: tuple[int, int, int] = (0, 255, 0)  # one channel fully on: no PWM flicker, a third of white's current

    @classmethod
    def for_leds(cls, n_leds: int, slot_ms: float = 200.0, color="#00ff00") -> "Sequence":
        c = tuple(int(v) for v in np.rint(parse_color(color) * 255))
        return cls(Codebook.build(n_leds), float(slot_ms), c)

    @property
    def n_leds(self) -> int:
        return self.codebook.n_leds

    @property
    def n_slots(self) -> int:
        return self.codebook.n_bits + FIRST_CODE_SLOT

    @property
    def slot_s(self) -> float:
        return self.slot_ms / 1000.0

    @property
    def cycle_s(self) -> float:
        return self.n_slots * self.slot_s

    @property
    def stream_fps(self) -> float:
        """How often to send while streaming the flash from a computer.

        The picture only changes once per slot, so this is about covering lost
        packets, not smoothness: four sends per slot.  A small controller on
        Wi-Fi copes far better with this than with a full-rate stream.
        """
        return float(min(50.0, max(10.0, 4.0 / self.slot_s)))

    def slot_at(self, t: float) -> int:
        return int(np.floor((t % self.cycle_s) / self.slot_s + 1e-9)) % self.n_slots

    @cached_property
    def lit_table(self) -> np.ndarray:
        """(n_slots, n_leds) bool."""
        table = np.zeros((self.n_slots, self.n_leds), bool)
        table[SLOT_ON] = True
        table[FIRST_CODE_SLOT:] = self.codebook.matrix.T
        return table

    def lit(self, slot: int) -> np.ndarray:
        return self.lit_table[slot % self.n_slots]

    @cached_property
    def frames(self) -> np.ndarray:
        """(n_slots, n_leds, 3) uint8 duty cycles."""
        return (self.lit_table[:, :, None] * np.array(self.color, np.uint8)[None, None, :]).astype(np.uint8)

    def frame(self, slot: int) -> np.ndarray:
        return self.frames[slot % self.n_slots]

    def frame_at(self, t: float) -> np.ndarray:
        return self.frames[self.slot_at(t)]

    # -------------------------------------------------------------------- I/O
    def to_dict(self) -> dict:
        return {"version": 1, "slot_ms": self.slot_ms, "color": list(self.color), "codebook": self.codebook.to_dict()}

    @classmethod
    def from_dict(cls, d: dict) -> "Sequence":
        return cls(Codebook.from_dict(d["codebook"]), float(d["slot_ms"]), tuple(int(v) for v in d["color"]))

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> "Sequence":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
