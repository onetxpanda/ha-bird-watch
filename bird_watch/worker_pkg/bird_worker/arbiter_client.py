"""Minimal stdlib client for the local GPU lease arbiter (/run/arbiter/arbiter.sock)."""

from __future__ import annotations

import http.client
import json
import os
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

DEFAULT_SOCKET = "/run/arbiter/arbiter.sock"
DEFAULT_CARDS = ("cuda1", "cuda0")


class ArbiterError(Exception):
    pass


class ArbiterUnavailable(ArbiterError):
    pass


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float | None = 5.0) -> None:
        super().__init__("arbiter", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if self.timeout is not None:
            s.settimeout(self.timeout)
        s.connect(self._path)
        self.sock = s


class ArbiterClient:
    def __init__(self, socket_path: str = DEFAULT_SOCKET) -> None:
        self.socket_path = socket_path

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 5.0) -> tuple[int, dict[str, Any]]:
        raw = json.dumps(body).encode("utf-8") if body is not None else None
        hdrs = {"Content-Type": "application/json"} if raw is not None else {}
        conn = _UnixHTTPConnection(self.socket_path, timeout=timeout)
        try:
            conn.request(method, path, body=raw, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read()
        except (OSError, http.client.HTTPException) as exc:
            raise ArbiterUnavailable(str(exc)) from exc
        finally:
            conn.close()
        try:
            parsed = json.loads(data.decode("utf-8")) if data else {}
        except ValueError:
            parsed = {}
        return resp.status, parsed

    def state(self) -> dict[str, Any]:
        code, body = self._req("GET", "/state")
        if code != 200:
            raise ArbiterError(body.get("error") or f"state HTTP {code}")
        return body

    def register(self, *, label: str, release: dict[str, Any], status: dict[str, Any]) -> dict[str, Any]:
        code, body = self._req("POST", "/register", {"label": label, "release": release, "status": status})
        if code not in (200, 201):
            raise ArbiterError(body.get("error") or f"register HTTP {code}")
        return body

    def acquire(self, resources: list[str], *, label: str, release: dict[str, Any], status: dict[str, Any], timeout: float = 2.0) -> dict[str, Any]:
        code, body = self._req(
            "POST",
            "/acquire",
            {"resources": resources, "label": label, "release": release, "status": status, "timeout": timeout},
            timeout=timeout + 3.0,
        )
        if code not in (200, 201):
            raise ArbiterError(body.get("error") or f"acquire HTTP {code}")
        return body

    def release(self, resources: list[str] | None = None) -> None:
        body = {"resources": resources} if resources is not None else {}
        try:
            self._req("POST", "/release", body)
        except ArbiterError:
            pass


class OpportunisticGPU:
    """Takes a free GPU card via /run/arbiter/arbiter.sock and yields immediately if requested."""

    def __init__(self, label: str = "bird-watch-worker", cards: tuple[str, ...] = DEFAULT_CARDS) -> None:
        self.label = label
        self.cards = cards
        self.arb = ArbiterClient(DEFAULT_SOCKET)
        self.available = os.path.exists(DEFAULT_SOCKET)
        self.token = secrets.token_hex(16)
        self.held_card: str | None = None
        self.yield_requested = threading.Event()
        self._last_try = 0.0
        self._on_release_cb: Callable[[], None] | None = None
        self.status_text = "no arbiter (direct)" if not self.available else "idle"

        me = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _auth(self) -> bool:
                if self.headers.get("X-BW-Token") != me.token:
                    self.send_response(403)
                    self.end_headers()
                    return False
                n = int(self.headers.get("Content-Length") or 0)
                if n:
                    self.rfile.read(n)
                return True

            def do_GET(self) -> None:
                if not self._auth():
                    return
                body = json.dumps({"holding": [me.held_card] if me.held_card else [], "label": me.label}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                if not self._auth():
                    return
                me.yield_requested.set()
                me.status_text = "yielding GPU on request"
                body = b'{"accepted":true}'
                self.send_response(202)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        port = self._httpd.server_address[1]
        self._cb_release = {"url": f"http://127.0.0.1:{port}/release", "method": "POST", "headers": {"X-BW-Token": self.token}}
        self._cb_status = {"url": f"http://127.0.0.1:{port}/status", "method": "GET", "headers": {"X-BW-Token": self.token}}
        if self.available:
            try:
                self.arb.register(label=self.label, release=self._cb_release, status=self._cb_status)
                self.status_text = "registered (waiting)"
            except ArbiterError:
                self.available = False
                self.status_text = "arbiter unavailable (direct)"

    def ensure_device(self, cuda_available: bool, release_models: Callable[[], None]) -> str:
        """Return 'cuda:N' if we hold a free card (or no arbiter), else 'cpu'."""
        if not cuda_available:
            self.status_text = "cpu only"
            return "cpu"
        if not self.available:
            self.status_text = "direct cuda:0"
            return "cuda:0"

        # If someone asked us to yield, immediately drop the GPU
        if self.held_card and self.yield_requested.is_set():
            release_models()
            self.arb.release([self.held_card])
            self.held_card = None
            self.yield_requested.clear()
            self._last_try = time.monotonic()
            self.status_text = "yielded -> cpu"
            return "cpu"

        if self.held_card:
            return "cuda:" + self.held_card.replace("cuda", "")

        # Try opportunistically at most every 15s
        now = time.monotonic()
        if now - self._last_try < 15.0:
            return "cpu"
        self._last_try = now

        try:
            st = self.arb.state()
            holders = st.get("holders") or {}
            busy = set()
            if isinstance(holders, dict):
                for res_name, info in holders.items():
                    if info:
                        busy.add(res_name)
            for card in self.cards:
                if card in busy:
                    continue
                try:
                    self.arb.acquire([card], label=self.label, release=self._cb_release, status=self._cb_status, timeout=1.0)
                    self.held_card = card
                    self.yield_requested.clear()
                    self.status_text = f"leased {card}"
                    return "cuda:" + card.replace("cuda", "")
                except ArbiterError:
                    continue
            self.status_text = "all GPUs busy -> cpu"
        except ArbiterUnavailable:
            self.available = False
            self.status_text = "arbiter gone -> direct cuda:0"
            return "cuda:0"
        except ArbiterError as exc:
            self.status_text = f"arbiter err -> cpu ({exc})"
        return "cpu"

    def close(self, release_models: Callable[[], None]) -> None:
        if self.held_card:
            try:
                release_models()
            except Exception:
                pass
            self.arb.release([self.held_card])
            self.held_card = None
        try:
            self._httpd.shutdown()
        except Exception:
            pass
