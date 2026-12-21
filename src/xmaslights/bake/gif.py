"""A small GIF89a writer and reader.

WLED 16 can replay a GIF stored on the controller ("Image" effect), mapping
one GIF pixel to one LED on a plain strip.  The writer here produces exactly
the plain structure that decoder wants: full opaque frames, no interlacing,
no frame cropping, an optional palette per frame.  The reader exists for the
simulator and for checking what was written.
"""

from __future__ import annotations

import heapq
import itertools
import struct
from dataclasses import dataclass, field

import numpy as np

__all__ = ["encode_gif", "decode_gif", "GifAnimation", "quantize", "lzw_encode", "lzw_decode"]


# ----------------------------------------------------------------- quantising
def quantize(rgb: np.ndarray, max_colors: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Reduce (P, 3) uint8 colours to a palette of at most max_colors.

    Returns (palette (K, 3) uint8, indices (P,) uint8).  Exact when the frame
    already has few enough colours; otherwise median cut.
    """
    rgb = np.ascontiguousarray(rgb, np.uint8).reshape(-1, 3)
    packed = (rgb[:, 0].astype(np.uint32) << 16) | (rgb[:, 1].astype(np.uint32) << 8) | rgb[:, 2]
    uniq, inverse = np.unique(packed, return_inverse=True)
    if len(uniq) <= max_colors:
        pal = np.column_stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255]).astype(np.uint8)
        return pal, inverse.astype(np.uint8)

    cols = np.column_stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255]).astype(np.float32)
    weights = np.bincount(inverse, minlength=len(uniq)).astype(np.float32)

    def entry(idx: np.ndarray):
        # heap entry: boxes with the widest, heaviest spread are split first
        c = cols[idx]
        spread = c.max(axis=0) - c.min(axis=0)
        ch = int(np.argmax(spread))
        score = float(spread[ch]) * float(weights[idx].sum()) ** 0.5 if len(idx) > 1 else 0.0
        return (-score, next(counter), ch, idx)

    counter = itertools.count()
    heap = [entry(np.arange(len(uniq)))]
    done = []
    while heap and len(heap) + len(done) < max_colors:
        neg_score, _, ch, idx = heapq.heappop(heap)
        if neg_score == 0.0:
            done.append(idx)
            continue
        order = idx[np.argsort(cols[idx, ch], kind="stable")]
        cw = np.cumsum(weights[order])
        cut = int(np.searchsorted(cw, cw[-1] * 0.5)) + 1
        cut = min(max(cut, 1), len(order) - 1)
        heapq.heappush(heap, entry(order[:cut]))
        heapq.heappush(heap, entry(order[cut:]))
    boxes = done + [e[3] for e in heap]
    label = np.empty(len(uniq), np.int64)
    for bi, idx in enumerate(boxes):
        label[idx] = bi
    wsum = np.bincount(label, weights=weights, minlength=len(boxes))
    pal = np.stack(
        [np.bincount(label, weights=weights * cols[:, ch], minlength=len(boxes)) / wsum for ch in range(3)], axis=1
    )
    pal_u8 = np.clip(np.rint(pal), 0, 255).astype(np.uint8)
    return pal_u8, label[inverse].astype(np.uint8)


# ------------------------------------------------------------------------ LZW
def lzw_encode(indices, min_code_size: int) -> bytes:
    """GIF-flavoured LZW: variable-width codes packed least significant bit first."""
    clear = 1 << min_code_size
    eoi = clear + 1
    out = bytearray()
    acc = 0
    nbits = 0
    code_size = min_code_size + 1
    next_code = eoi + 1
    table: dict[tuple[int, int], int] = {}

    def emit(code: int) -> None:
        nonlocal acc, nbits
        acc |= code << nbits
        nbits += code_size
        while nbits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            nbits -= 8

    emit(clear)
    it = iter(indices.tolist() if hasattr(indices, "tolist") else indices)
    try:
        prefix = next(it)
    except StopIteration:
        emit(eoi)
        if nbits:
            out.append(acc & 0xFF)
        return bytes(out)
    for px in it:
        key = (prefix, px)
        code = table.get(key)
        if code is not None:
            prefix = code
            continue
        emit(prefix)
        if next_code < 4096:
            table[key] = next_code
            next_code += 1
            if next_code > (1 << code_size) and code_size < 12:
                code_size += 1
        else:
            emit(clear)
            table.clear()
            code_size = min_code_size + 1
            next_code = eoi + 1
        prefix = px
    emit(prefix)
    emit(eoi)
    if nbits:
        out.append(acc & 0xFF)
    return bytes(out)


def lzw_decode(data: bytes, min_code_size: int, expected: int | None = None) -> list[int]:
    clear = 1 << min_code_size
    eoi = clear + 1
    out: list[int] = []
    code_size = min_code_size + 1
    next_code = eoi + 1
    table: list[tuple[int, ...] | None] = [(i,) for i in range(clear)] + [None, None]
    prev: tuple[int, ...] | None = None
    acc = 0
    nbits = 0
    pos = 0
    n = len(data)
    while True:
        while nbits < code_size and pos < n:
            acc |= data[pos] << nbits
            nbits += 8
            pos += 1
        if nbits < code_size:
            break
        code = acc & ((1 << code_size) - 1)
        acc >>= code_size
        nbits -= code_size
        if code == clear:
            del table[eoi + 1 :]
            code_size = min_code_size + 1
            next_code = eoi + 1
            prev = None
            continue
        if code == eoi:
            break
        if prev is None:
            entry = table[code]
            if entry is None:
                raise ValueError("corrupt LZW stream")
        elif code < next_code:
            entry = table[code]
            if entry is None:
                raise ValueError("corrupt LZW stream")
        elif code == next_code:
            entry = prev + (prev[0],)
        else:
            raise ValueError("corrupt LZW stream")
        out.extend(entry)
        if prev is not None and next_code < 4096:
            table.append(prev + (entry[0],))
            next_code += 1
            if next_code == (1 << code_size) and code_size < 12:
                code_size += 1
        prev = entry
        if expected is not None and len(out) >= expected:
            break
    return out


# -------------------------------------------------------------------- writing
def _table_bits(n_colors: int) -> int:
    bits = 1
    while (1 << bits) < n_colors:
        bits += 1
    return bits


def _color_table(pal: np.ndarray, bits: int) -> bytes:
    full = np.zeros((1 << bits, 3), np.uint8)
    full[: len(pal)] = pal
    return full.tobytes()


def _sub_blocks(data: bytes) -> bytes:
    out = bytearray()
    for i in range(0, len(data), 255):
        chunk = data[i : i + 255]
        out.append(len(chunk))
        out += chunk
    out.append(0)
    return bytes(out)


def encode_gif(
    frames,
    width: int,
    height: int,
    delay_cs: int | list[int] = 4,
    *,
    max_colors: int = 256,
    loop: int = 0,
) -> bytes:
    """Write an animated GIF.

    frames:    iterable of (width*height, 3) uint8 arrays, pixels in row order
               (pixel k is at x = k % width, y = k // width).
    delay_cs:  frame delay in hundredths of a second (one value or one per frame).
    max_colors: palette size limit per frame, 2..256.
    loop:      0 = repeat forever.

    If every frame fits one shared palette it is written once; otherwise each
    frame carries its own, so 256 colours are available per frame.
    """
    frames = [np.ascontiguousarray(f, np.uint8).reshape(-1, 3) for f in frames]
    if not frames:
        raise ValueError("no frames")
    if width < 1 or height < 1 or width > 65535 or height > 65535:
        raise ValueError("bad GIF size")
    npix = width * height
    for f in frames:
        if len(f) != npix:
            raise ValueError(f"frame has {len(f)} pixels, expected {width}x{height} = {npix}")
    max_colors = int(min(max(max_colors, 2), 256))
    delays = [int(delay_cs)] * len(frames) if isinstance(delay_cs, (int, np.integer)) else [int(d) for d in delay_cs]
    if len(delays) != len(frames):
        raise ValueError("one delay per frame, or a single delay")

    quantized = [quantize(f, max_colors) for f in frames]

    # can everything share one palette?
    global_pal = None
    seen: dict[int, int] = {}
    for pal, _ in quantized:
        for c in (pal[:, 0].astype(np.uint32) << 16 | pal[:, 1].astype(np.uint32) << 8 | pal[:, 2]).tolist():
            if c not in seen:
                seen[c] = len(seen)
        if len(seen) > max_colors:
            break
    if len(seen) <= max_colors:
        keys = np.fromiter(seen.keys(), np.uint32, len(seen))
        global_pal = np.column_stack([(keys >> 16) & 255, (keys >> 8) & 255, keys & 255]).astype(np.uint8)
        remapped = []
        for pal, idx in quantized:
            packed = pal[:, 0].astype(np.uint32) << 16 | pal[:, 1].astype(np.uint32) << 8 | pal[:, 2]
            lut = np.array([seen[int(c)] for c in packed], np.uint8)
            remapped.append(lut[idx])
        quantized = [(global_pal, idx) for idx in remapped]

    out = bytearray(b"GIF89a")
    if global_pal is not None:
        gbits = _table_bits(max(len(global_pal), 2))
        out += struct.pack("<HHBBB", width, height, 0x80 | 0x70 | (gbits - 1), 0, 0)
        out += _color_table(global_pal, gbits)
    else:
        out += struct.pack("<HHBBB", width, height, 0x70, 0, 0)
    out += b"\x21\xff\x0bNETSCAPE2.0\x03\x01" + struct.pack("<H", loop) + b"\x00"

    for (pal, idx), delay in zip(quantized, delays):
        out += b"\x21\xf9\x04" + struct.pack("<BHB", 0x04, max(delay, 0), 0) + b"\x00"  # disposal 1: leave in place
        bits = _table_bits(max(len(pal), 2))
        if global_pal is not None:
            out += b"\x2c" + struct.pack("<HHHHB", 0, 0, width, height, 0)
        else:
            out += b"\x2c" + struct.pack("<HHHHB", 0, 0, width, height, 0x80 | (bits - 1))
            out += _color_table(pal, bits)
        mcs = max(bits, 2)
        out.append(mcs)
        out += _sub_blocks(lzw_encode(idx, mcs))
    out.append(0x3B)
    return bytes(out)


# -------------------------------------------------------------------- reading
@dataclass
class GifAnimation:
    width: int
    height: int
    frames: list[np.ndarray] = field(default_factory=list)  # each (height, width, 3) uint8, fully composited
    delays_ms: list[int] = field(default_factory=list)
    loop: int | None = None  # None: no loop extension (play once); 0: forever

    @property
    def duration_ms(self) -> int:
        return int(sum(self.delays_ms))


def _read_sub_blocks(buf: bytes, pos: int) -> tuple[bytes, int]:
    out = bytearray()
    while True:
        n = buf[pos]
        pos += 1
        if n == 0:
            return bytes(out), pos
        out += buf[pos : pos + n]
        pos += n


def decode_gif(buf: bytes) -> GifAnimation:
    """Decode an animated GIF into fully drawn frames."""
    if buf[:6] not in (b"GIF89a", b"GIF87a"):
        raise ValueError("not a GIF file")
    width, height, packed, bg, _aspect = struct.unpack("<HHBBB", buf[6:13])
    pos = 13
    gct = None
    if packed & 0x80:
        size = 1 << ((packed & 7) + 1)
        gct = np.frombuffer(buf, np.uint8, size * 3, pos).reshape(size, 3)
        pos += size * 3
    anim = GifAnimation(width, height)
    canvas = np.zeros((height, width, 3), np.uint8)
    delay_cs, transparent, disposal = 0, None, 0
    while pos < len(buf):
        block = buf[pos]
        pos += 1
        if block == 0x3B:
            break
        if block == 0x21:
            label = buf[pos]
            pos += 1
            data, pos = _read_sub_blocks(buf, pos)
            if label == 0xF9 and len(data) >= 4:
                flags, delay_cs, tidx = struct.unpack("<BHB", data[:4])
                transparent = tidx if flags & 1 else None
                disposal = (flags >> 2) & 7
            elif label == 0xFF and data[:11] == b"NETSCAPE2.0" and len(data) >= 14:
                anim.loop = struct.unpack("<H", data[12:14])[0]
            continue
        if block != 0x2C:
            raise ValueError(f"unexpected GIF block 0x{block:02x}")
        left, top, w, h, ipacked = struct.unpack("<HHHHB", buf[pos : pos + 9])
        pos += 9
        table = gct
        if ipacked & 0x80:
            size = 1 << ((ipacked & 7) + 1)
            table = np.frombuffer(buf, np.uint8, size * 3, pos).reshape(size, 3)
            pos += size * 3
        if table is None:
            raise ValueError("GIF frame has no colour table")
        mcs = buf[pos]
        pos += 1
        data, pos = _read_sub_blocks(buf, pos)
        idx = np.asarray(lzw_decode(data, mcs, w * h), np.int64)
        if len(idx) < w * h:
            idx = np.concatenate([idx, np.zeros(w * h - len(idx), np.int64)])
        idx = idx[: w * h].reshape(h, w)
        if ipacked & 0x40:  # interlaced: rows arrive in four passes
            rows = list(range(0, h, 8)) + list(range(4, h, 8)) + list(range(2, h, 4)) + list(range(1, h, 2))
            deint = np.empty_like(idx)
            deint[rows] = idx
            idx = deint
        before = canvas.copy()
        region = canvas[top : top + h, left : left + w]
        colours = table[np.clip(idx, 0, len(table) - 1)][: region.shape[0], : region.shape[1]]
        if transparent is None:
            region[...] = colours
        else:
            mask = idx[: region.shape[0], : region.shape[1]] != transparent
            region[mask] = colours[mask]
        anim.frames.append(canvas.copy())
        anim.delays_ms.append(int(delay_cs) * 10)
        if disposal == 2:
            canvas[top : top + h, left : left + w] = 0
        elif disposal == 3:
            canvas = before
        delay_cs, transparent, disposal = 0, None, 0
    return anim
