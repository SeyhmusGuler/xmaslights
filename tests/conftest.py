import time

import pytest

from xmaslights.controller import Controller
from xmaslights.sim import FakeWled


def wait_for(predicate, timeout=3.0, interval=0.01):
    """Poll until predicate() is truthy; return its value (or the last falsy one)."""
    deadline = time.monotonic() + timeout
    value = predicate()
    while not value and time.monotonic() < deadline:
        time.sleep(interval)
        value = predicate()
    return value


@pytest.fixture
def device(tmp_path):
    """A fake WLED with 60 LEDs on two strands, listening on free localhost ports."""
    dev = FakeWled(leds=60, strands=[30, 30], fs_dir=tmp_path / "fs", fps=100)
    dev.start()
    yield dev
    dev.close()


@pytest.fixture
def controller(device):
    c = Controller(device.host, device.http_port, device.ddp_port)
    yield c
    c.close()
