"""The flash code that lets a camera tell LEDs apart.

Every LED gets its own on/off word of n bits and blinks it out, one bit per
time slot.  The words are chosen so that mistakes show instead of producing a
wrong answer:

* Constant weight.  Every word has exactly n/2 ones.  Two LEDs whose images
  overlap are seen as "on" whenever either is on, which gives too many ones;
  an LED that is briefly hidden gives too few.  Both are rejected.
* Minimum distance 4 (Graham-Sloane construction: the bit positions of the
  ones add up to the same value modulo n).  No single misread bit can turn one
  valid word into another, and a single doubtful bit can be repaired.
* Complement pairs.  LED 2k and LED 2k+1, neighbours on the wire, get exact
  opposite words, so they are never lit together.  It also means exactly half
  the LEDs are lit in every slot: steady camera exposure, steady power draw.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations

import numpy as np

__all__ = ["Codebook", "bits_needed"]

_SIZES = (8, 12, 16, 20)  # word lengths tried, smallest first (multiples of 4 so complement pairs exist)


def _class_words(n: int) -> np.ndarray:
    """All weight-n/2 words of length n whose one-positions sum to n/4 (mod n), as integers."""
    w = n // 2
    target = n // 4
    out = []
    for ones in combinations(range(n), w):
        if sum(ones) % n == target:
            v = 0
            for i in ones:
                v |= 1 << i
            out.append(v)
    return np.array(sorted(out), np.int64)


_CLASS_CACHE: dict[int, np.ndarray] = {}


def _words(n: int) -> np.ndarray:
    if n not in _CLASS_CACHE:
        _CLASS_CACHE[n] = _class_words(n)
    return _CLASS_CACHE[n]


def bits_needed(n_leds: int) -> int:
    for n in _SIZES:
        if len(_words(n)) >= n_leds + (n_leds & 1):
            return n
    raise ValueError(f"{n_leds} LEDs is more than the flash code supports ({len(_words(_SIZES[-1]))})")


def _popcount(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.uint64)
    count = np.zeros(a.shape, np.int64)
    for shift in range(0, 24):
        count += ((a >> np.uint64(shift)) & np.uint64(1)).astype(np.int64)
    return count


@dataclass(frozen=True)
class Codebook:
    """words[i] is the integer whose bit b says whether LED i is lit in slot b."""

    n_leds: int
    n_bits: int
    words: tuple[int, ...]

    @classmethod
    def build(cls, n_leds: int, seed: int = 1) -> "Codebook":
        if n_leds < 1:
            raise ValueError("need at least one LED")
        n = bits_needed(n_leds)
        full = (1 << n) - 1
        pool = _words(n)
        # one representative of every complement pair
        reps = np.array(sorted({min(int(v), full ^ int(v)) for v in pool}), np.int64)
        rng = np.random.default_rng(seed)
        reps = reps[rng.permutation(len(reps))]
        pairs_needed = (n_leds + 1) // 2
        # chain the pairs so the word after a pair is as different as possible from the pair's second word:
        # LEDs 2k+1 and 2k+2 are neighbours on the wire too
        chosen: list[int] = []
        remaining = reps.copy()
        flip = rng.integers(0, 2, len(reps)).astype(bool)
        remaining = np.where(flip, full ^ remaining, remaining)
        last = None
        for _ in range(pairs_needed):
            if last is None:
                pick = 0
            else:
                d_direct = _popcount(remaining ^ last)
                d_flipped = _popcount((full ^ remaining) ^ last)
                better_flipped = d_flipped > d_direct
                remaining = np.where(better_flipped, full ^ remaining, remaining)
                pick = int(np.argmax(np.maximum(d_direct, d_flipped)[:256]))  # look at a window; keeps it quick
            first = int(remaining[pick])
            remaining = np.delete(remaining, pick)
            chosen += [first, full ^ first]
            last = full ^ first
        return cls(n_leds=n_leds, n_bits=n, words=tuple(chosen[:n_leds]))

    # ------------------------------------------------------------------ views
    @property
    def weight(self) -> int:
        return self.n_bits // 2

    @cached_property
    def matrix(self) -> np.ndarray:
        """(n_leds, n_bits) bool: matrix[i, b] is True when LED i is lit in slot b."""
        w = np.array(self.words, np.int64)
        return ((w[:, None] >> np.arange(self.n_bits)[None, :]) & 1).astype(bool)

    @cached_property
    def index(self) -> dict[int, int]:
        return {int(w): i for i, w in enumerate(self.words)}

    def lit(self, bit: int) -> np.ndarray:
        """Which LEDs are on in code slot 'bit', shape (n_leds,) bool."""
        return self.matrix[:, bit]

    # --------------------------------------------------------------- decoding
    def decode(self, on_fraction, doubt: float = 0.3) -> tuple[int, float]:
        """Turn per-slot evidence into an LED index.

        on_fraction[b] is the share of frames in slot b where the light was
        seen (NaN if that slot was never observed).  Returns (led, margin);
        led is -1 if the evidence is not a valid word.  Up to two doubtful
        slots are filled in from the constant-weight rule.
        """
        f = np.asarray(on_fraction, np.float64)
        if f.shape != (self.n_bits,):
            raise ValueError("wrong number of slots")
        unknown = ~np.isfinite(f) | (np.abs(f - 0.5) < doubt * 0.5)
        sure_on = (~unknown) & (f >= 0.5)
        n_unknown = int(unknown.sum())
        if n_unknown > 2:
            return -1, 0.0
        missing = self.weight - int(sure_on.sum())
        if missing < 0 or missing > n_unknown:
            return -1, 0.0
        base = 0
        for b in np.flatnonzero(sure_on):
            base |= 1 << int(b)
        slots = [int(b) for b in np.flatnonzero(unknown)]
        candidates = []
        for combo in combinations(slots, missing):
            word = base
            for b in combo:
                word |= 1 << b
            if word in self.index:
                candidates.append(word)
        if len(candidates) != 1:
            return -1, 0.0
        sure = np.abs(f[~unknown] - 0.5) * 2.0
        margin = float(sure.min()) if sure.size else 0.0
        return self.index[candidates[0]], margin * (1.0 if n_unknown == 0 else 0.6)

    def to_dict(self) -> dict:
        return {"n_leds": self.n_leds, "n_bits": self.n_bits, "words": list(self.words)}

    @classmethod
    def from_dict(cls, d: dict) -> "Codebook":
        return cls(int(d["n_leds"]), int(d["n_bits"]), tuple(int(w) for w in d["words"]))
