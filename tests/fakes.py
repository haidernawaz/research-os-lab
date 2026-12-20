"""A scriptable stand-in for Transport, used by the Run tests."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from lab.transport import Result

KINDS = ("start", "log", "heartbeat", "finish", "error", "update")


def kind_of(path: str) -> str:
    return "start" if path.endswith("/start") else path.rsplit("/", 1)[-1]


class FakeServer:
    """Records every call. Per endpoint kind, behaviour is "ok", "down"
    (network failure) or an int HTTP 4xx status. down_for[kind] = n makes the
    first n calls of that kind fail before the configured behaviour applies."""

    def __init__(self, delay: float = 0.0) -> None:
        self.calls: List[Tuple[str, str, Any]] = []
        self.accepted: List[Tuple[str, str, Any]] = []  # calls that got a 2xx
        self.attempts_used: List[Tuple[str, Optional[int]]] = []
        self.behaviour: Dict[str, Any] = {k: "ok" for k in KINDS}
        self.down_for: Dict[str, int] = {}
        self.start_status = "running"
        self.delay = delay
        self.closed = False
        self._lock = threading.Lock()

    # Transport interface
    def post(
        self,
        path: str,
        payload: Optional[dict] = None,
        *,
        deadline: Optional[float] = None,
        attempts: Optional[int] = None,
    ) -> Result:
        kind = kind_of(path)
        with self._lock:
            self.calls.append((kind, path, payload))
            self.attempts_used.append((kind, attempts))
            n = self.down_for.get(kind, 0)
            if n > 0:
                self.down_for[kind] = n - 1
                behaviour: Any = "down"
            else:
                behaviour = self.behaviour[kind]
        if self.delay:
            time.sleep(self.delay)
        if behaviour == "down":
            return Result("failed", error="ConnectionError: connection refused")
        if isinstance(behaviour, int):
            return Result("client_error", behaviour, {"error": {"code": "x", "message": "rejected"}}, f"HTTP {behaviour}")
        with self._lock:
            self.accepted.append((kind, path, payload))
        if kind == "start":
            return Result("ok", 201, {"run_id": (payload or {}).get("id"), "status": self.start_status})
        return Result("ok", 200, {})

    def close(self) -> None:
        self.closed = True

    # helpers
    def of(self, kind: str) -> List[Tuple[str, str, Any]]:
        with self._lock:
            return [c for c in self.calls if c[0] == kind]

    def kinds(self) -> List[str]:
        with self._lock:
            return [c[0] for c in self.calls]

    def delivered(self) -> List[Tuple[int, str, float]]:
        """Metrics the server accepted (failed attempts are not counted)."""
        with self._lock:
            accepted = [c for c in self.accepted if c[0] == "log"]
        out = []
        for _, _, payload in accepted:
            out.extend((m["step"], m["key"], m["value"]) for m in payload["metrics"])
        return out


def wait_until(cond, timeout: float = 3.0, interval: float = 0.01) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(interval)
    return cond()
