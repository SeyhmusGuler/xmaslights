"""Talking to the LED controller: realtime pixels over DDP, everything else over WLED's JSON API."""

from .ddp import DdpSender, build_packets, parse_packet
from .wled import WledClient, WledError

__all__ = ["DdpSender", "build_packets", "parse_packet", "WledClient", "WledError", "Controller"]


class Controller:
    """One LED controller: a DDP sender for frames plus a WLED client for the rest."""

    def __init__(self, host: str, http_port: int = 80, ddp_port: int = 4048, timeout: float = 3.0):
        self.host = host
        self.http_port = int(http_port)
        self.ddp_port = int(ddp_port)
        self.ddp = DdpSender(host, ddp_port)
        self.wled = WledClient(host, http_port, timeout=timeout)

    @classmethod
    def from_project(cls, project) -> "Controller":
        c = project.controller
        return cls(c.host, c.http_port, c.ddp_port)

    def show(self, rgb_u8) -> None:
        """Send one frame of LED duty cycles, shape (N, 3) uint8."""
        self.ddp.send(rgb_u8)

    def release(self) -> None:
        """Hand the LEDs back to the controller's own preset straight away."""
        try:
            self.wled.post_state({"live": False})
        except WledError:
            pass  # it times out of realtime mode by itself after a couple of seconds

    def close(self) -> None:
        self.ddp.close()

    def __repr__(self) -> str:
        return f"Controller({self.host}, http={self.http_port}, ddp={self.ddp_port})"
