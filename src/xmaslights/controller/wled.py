"""Client for WLED's HTTP/JSON API (written against the WLED 16.0 source).

Only the parts xmaslights needs: reading info/state/config, uploading files to
the controller's filesystem, and creating presets.  Nothing here streams
pixels; that is DDP's job (see ddp.py).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
import uuid

__all__ = ["WledClient", "WledError"]


class WledError(RuntimeError):
    """The controller could not be reached or refused a request."""


class WledClient:
    def __init__(self, host: str, port: int = 80, timeout: float = 3.0):
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)

    @property
    def base(self) -> str:
        return f"http://{self.host}" if self.port == 80 else f"http://{self.host}:{self.port}"

    # ------------------------------------------------------------- transport
    def request(self, method: str, path: str, body: bytes | None = None, headers=None, timeout=None) -> bytes:
        req = urllib.request.Request(self.base + path, data=body, method=method, headers=dict(headers or {}))
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            detail = e.read()[:200].decode("utf-8", "replace").strip()
            hint = " (is a settings PIN locking the controller?)" if e.code == 401 else ""
            raise WledError(f"{method} {path}: HTTP {e.code} {detail}{hint}") from None
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            reason = getattr(e, "reason", e)
            raise WledError(f"cannot reach controller at {self.base}: {reason}") from None

    def get_json(self, path: str):
        raw = self.request("GET", path)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise WledError(f"GET {path}: controller sent something that is not JSON ({e})") from None

    def post_json(self, path: str, obj, timeout=None):
        raw = self.request(
            "POST", path, json.dumps(obj).encode("utf-8"), {"Content-Type": "application/json"}, timeout=timeout
        )
        try:
            return json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return {"raw": raw.decode("utf-8", "replace")}

    # ------------------------------------------------------------------ reads
    def ping(self) -> bool:
        try:
            self.info()
            return True
        except WledError:
            return False

    def info(self) -> dict:
        return self.get_json("/json/info")

    def state(self) -> dict:
        return self.get_json("/json/state")

    def cfg(self) -> dict:
        return self.get_json("/json/cfg")

    def effects(self) -> list[str]:
        return list(self.get_json("/json/eff"))

    def effect_id(self, name: str) -> int | None:
        """Index of a built-in effect by its display name, or None if this build lacks it."""
        for i, n in enumerate(self.effects()):
            if str(n).strip().lower() == name.lower():
                return i
        return None

    def presets(self) -> dict:
        try:
            return self.get_json("/presets.json")
        except WledError:
            return {}

    def filesystem(self) -> tuple[int, int]:
        """(used, total) space on the controller in kB."""
        fs = self.info().get("fs", {})
        return int(fs.get("u", 0)), int(fs.get("t", 0))

    def list_files(self) -> list[dict]:
        return list(self.get_json("/edit?list=/"))

    def read_file(self, name: str) -> bytes:
        return self.request("GET", "/" + name.lstrip("/"))

    # ----------------------------------------------------------------- writes
    def post_state(self, obj: dict, timeout=None) -> dict:
        return self.post_json("/json/state", obj, timeout=timeout)

    def post_cfg(self, obj: dict) -> dict:
        return self.post_json("/json/cfg", obj)

    def upload(self, name: str, data: bytes, timeout: float = 60.0) -> None:
        """Write a file to the root of the controller's filesystem."""
        name = "/" + name.lstrip("/")
        if "cfg.json" in name:
            raise ValueError("refusing to upload a config file: the controller would restore it and reboot")
        boundary = "----xmaslights" + uuid.uuid4().hex
        head = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="data"; filename="{name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8")
        body = head + bytes(data) + f"\r\n--{boundary}--\r\n".encode("utf-8")
        self.request(
            "POST",
            "/upload",
            body,
            {"Content-Type": f"multipart/form-data; boundary={boundary}", "Content-Length": str(len(body))},
            timeout=timeout,
        )

    def delete_file(self, name: str) -> None:
        path = urllib.parse.quote("/" + name.lstrip("/"))
        self.request("GET", f"/edit?func=delete&path={path}")

    def save_preset(self, preset_id: int, name: str, content: dict, *, boot: bool = False) -> None:
        """Store 'content' (a JSON API command) as a preset.

        With boot=True the controller also loads it at power-up.
        """
        if not 1 <= int(preset_id) <= 250:
            raise ValueError("preset id must be 1..250")
        body = dict(content)
        body.update({"psave": int(preset_id), "n": name[:32], "o": True})
        if boot:
            body["bootps"] = int(preset_id)
        self.post_state(body, timeout=15.0)

    def delete_preset(self, preset_id: int) -> None:
        self.post_state({"pdel": int(preset_id)})

    def apply_preset(self, preset_id: int) -> None:
        self.post_state({"ps": int(preset_id)})

    def set_boot_preset(self, preset_id: int) -> None:
        self.post_cfg({"def": {"ps": int(preset_id)}})

    def reboot(self) -> None:
        self.post_state({"rb": True})
