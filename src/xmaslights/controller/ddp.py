"""DDP (Distributed Display Protocol): raw RGB frames over UDP.

Header (10 bytes), as WLED 16 reads it:

    0  flags      0x40 = protocol version 1, | 0x01 = PUSH (show the frame now)
    1  sequence   1..15, wraps (0 = not used)
    2  data type  0x0B = RGB, 8 bits per channel
    3  dest id    1 = default output
    4  offset     4 bytes big-endian, in bytes from the start of the frame
    8  length     2 bytes big-endian, bytes of pixel data in this packet

A frame bigger than one packet is split; only the last packet carries PUSH,
so the controller updates all LEDs at the same instant.
"""

from __future__ import annotations

import socket
import struct
from dataclasses import dataclass

import numpy as np

__all__ = ["DdpSender", "DdpPacket", "build_packets", "parse_packet", "DDP_PORT", "MAX_PIXELS_PER_PACKET"]

DDP_PORT = 4048
HEADER_LEN = 10
MAX_PIXELS_PER_PACKET = 480  # 1440 bytes of data keeps the datagram under a normal MTU

FLAG_VER1 = 0x40
FLAG_PUSH = 0x01
FLAG_QUERY = 0x02
FLAG_REPLY = 0x04
FLAG_STORAGE = 0x08
FLAG_TIME = 0x10
TYPE_RGB8 = 0x0B
DEST_DEFAULT = 1


@dataclass
class DdpPacket:
    flags: int
    sequence: int
    data_type: int
    dest: int
    offset: int  # in bytes
    data: bytes

    @property
    def push(self) -> bool:
        return bool(self.flags & FLAG_PUSH)

    @property
    def channels(self) -> int:
        return 4 if ((self.data_type & 0b00111000) >> 3) == 0b011 else 3


def build_packets(data: bytes, sequence: int = 1, *, offset: int = 0, dest: int = DEST_DEFAULT) -> list[bytes]:
    """Split one frame of RGB bytes into DDP datagrams.  Sequence numbers run on from 'sequence'."""
    chunk = MAX_PIXELS_PER_PACKET * 3
    total = len(data)
    packets = []
    pos = 0
    seq = sequence
    while True:
        part = data[pos : pos + chunk]
        last = pos + len(part) >= total
        flags = FLAG_VER1 | (FLAG_PUSH if last else 0)
        packets.append(struct.pack(">BBBBIH", flags, seq, TYPE_RGB8, dest, offset + pos, len(part)) + part)
        pos += len(part)
        seq = seq % 15 + 1
        if last:
            return packets


def parse_packet(packet: bytes) -> DdpPacket | None:
    """Decode a datagram the way WLED does; None if it is not a usable pixel packet."""
    if len(packet) < HEADER_LEN:
        return None
    flags, seq, dtype, dest, offset, length = struct.unpack(">BBBBIH", packet[:HEADER_LEN])
    if (flags & 0xC0) != FLAG_VER1:
        return None
    if flags & (FLAG_QUERY | FLAG_REPLY):
        return None
    start = HEADER_LEN + (4 if flags & FLAG_TIME else 0)
    if len(packet) < start + length:
        return None
    return DdpPacket(flags, seq & 0x0F, dtype, dest, offset, packet[start : start + length])


class DdpSender:
    """Sends frames to one controller.  Cheap to create; safe to call from one thread."""

    def __init__(self, host: str, port: int = DDP_PORT):
        self.host = host
        self.port = int(port)
        self._addr = None
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._seq = 1
        self.frames_sent = 0
        self.last_error: str | None = None

    def _resolve(self):
        if self._addr is None:
            self._addr = (socket.gethostbyname(self.host), self.port)
        return self._addr

    def send(self, rgb) -> bool:
        """Send one frame.  'rgb' is (N, 3) uint8 or raw bytes.  Returns False if the send failed."""
        data = rgb if isinstance(rgb, (bytes, bytearray)) else np.ascontiguousarray(rgb, np.uint8).tobytes()
        try:
            addr = self._resolve()
            for pkt in build_packets(bytes(data), self._seq):
                self._sock.sendto(pkt, addr)
                self._seq = self._seq % 15 + 1
        except OSError as e:
            self.last_error = str(e)
            self._addr = None  # re-resolve next time (the controller may have changed address)
            return False
        self.frames_sent += 1
        self.last_error = None
        return True

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass
