"""HTTP to the Research OS API. Never raises: every call returns a Result."""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import requests

from lab import __version__

logger = logging.getLogger("lab")

CONNECT_TIMEOUT_S = 5.0
READ_TIMEOUT_S = 15.0
ATTEMPTS = 3
BACKOFF_BASE_S = 1.0


@dataclass(frozen=True)
class Result:
    """outcome: "ok" (2xx), "client_error" (4xx, not retried) or "failed" (network/5xx after retries)."""

    outcome: str
    status: Optional[int] = None
    data: Any = None
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.outcome == "ok"


class Transport:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        attempts: int = ATTEMPTS,
        backoff_base: float = BACKOFF_BASE_S,
        sleep: Callable[[float], None] = time.sleep,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.attempts = max(1, attempts)
        self.backoff_base = backoff_base
        self._sleep = sleep
        # Own RNG: jitter must never advance the user's seeded global `random`.
        self._rng = random.Random()
        # requests.Session is not guaranteed thread-safe, and one shared lock would
        # let a slow flush hold up the heartbeat. So each thread (caller, flush,
        # heartbeat) gets its own session. Tests may inject one shared session.
        self._fixed_session = session
        self._local = threading.local()
        self._sessions: list = []
        self._sessions_lock = threading.Lock()

    def _session(self) -> requests.Session:
        if self._fixed_session is not None:
            return self._fixed_session
        s = getattr(self._local, "session", None)
        if s is None:
            s = requests.Session()
            self._local.session = s
            with self._sessions_lock:
                self._sessions.append(s)
        return s

    def _backoff(self, attempt: int) -> float:
        """1s, 2s, 4s, ... plus up to 25% jitter."""
        base = self.backoff_base * (2**attempt)
        return base + self._rng.uniform(0, base * 0.25)

    def post(
        self,
        path: str,
        payload: Optional[dict] = None,
        *,
        deadline: Optional[float] = None,
        attempts: Optional[int] = None,
    ) -> Result:
        """POST JSON to path. deadline is a time.monotonic() value after which we stop
        trying; attempts overrides the default number of tries for this call."""
        tries = self.attempts if attempts is None else max(1, attempts)
        url = f"{self.base_url}{path}"
        headers = {"X-API-Key": self._api_key, "User-Agent": f"research-os-lab/{__version__}"}
        last = Result("failed", error="not attempted")

        for attempt in range(tries):
            timeout = (CONNECT_TIMEOUT_S, READ_TIMEOUT_S)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.05:
                    return Result("failed", last.status, error=last.error or "deadline reached")
                timeout = (min(CONNECT_TIMEOUT_S, remaining), min(READ_TIMEOUT_S, remaining))

            try:
                resp = self._session().post(url, json=payload or {}, headers=headers, timeout=timeout)
                data = _json_or_none(resp)
                if 200 <= resp.status_code < 300:
                    return Result("ok", resp.status_code, data)
                message = _error_message(data) or resp.reason or ""
                if 400 <= resp.status_code < 500:
                    return Result("client_error", resp.status_code, data, f"HTTP {resp.status_code}: {message}")
                last = Result("failed", resp.status_code, data, f"HTTP {resp.status_code}: {message}")
            except requests.RequestException as err:
                last = Result("failed", error=f"{type(err).__name__}: {_short(err)}")
            except Exception as err:  # never let anything escape into training code
                last = Result("failed", error=f"unexpected {type(err).__name__}: {_short(err)}")

            if attempt < tries - 1:
                wait = self._backoff(attempt)
                if deadline is not None and time.monotonic() + wait >= deadline:
                    break
                self._sleep(wait)
        return last

    def close(self) -> None:
        with self._sessions_lock:
            sessions, self._sessions = self._sessions, []
        for s in sessions:
            try:
                s.close()
            except Exception:
                pass


def _json_or_none(resp: requests.Response) -> Any:
    try:
        return resp.json()
    except Exception:
        return None


def _error_message(data: Any) -> str:
    if isinstance(data, dict) and isinstance(data.get("error"), dict):
        err = data["error"]
        return f"{err.get('code', '')}: {err.get('message', '')}".strip(": ")
    return ""


def _short(err: BaseException) -> str:
    text = str(err)
    return text if len(text) <= 300 else text[:300] + "..."
