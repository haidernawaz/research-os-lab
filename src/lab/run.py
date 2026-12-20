"""A tracked run. The one rule: nothing here may crash or slow down training.

log() only appends to an in-memory buffer. Two daemon threads do the network:
one flushes metrics and summary values (every flush_interval seconds or when
flush_size are waiting), one sends heartbeats and samples sys/ metrics. If the server is unreachable at start, the run
is "offline": metrics keep buffering and the flush thread retries start with the
same client-side run id until it works.
"""

from __future__ import annotations

import atexit
import collections
import logging
import math
import operator
import threading
import time
import uuid
import weakref
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Set, Tuple

from lab import hooks
from lab.environment import SystemSampler
from lab.transport import Result, Transport

logger = logging.getLogger("lab")

FLUSH_INTERVAL_S = 10.0
FLUSH_SIZE = 500
HEARTBEAT_INTERVAL_S = 60.0
START_RETRY_INTERVAL_S = 60.0
START_TIMEOUT_S = 10.0
FINISH_TIMEOUT_S = 30.0
MAX_BUFFER = 100_000
MAX_KEY_LEN = 200
MAX_TRACEBACK_CHARS = 100_000
FINAL_SAMPLE_WAIT_S = 6.0  # finish()/error(): wait at most this for a sample in progress (nvidia-smi timeout + 1)
FLUSH_JOIN_S = 10.0  # finish()/error(): wait at most this for the batch the flush thread is sending
MAX_SUMMARY_KEYS = 200  # per request (server limit); more are sent in several requests

Metric = Tuple[int, str, float]

_active: "weakref.WeakSet[Run]" = weakref.WeakSet()


def _flush_all_at_exit() -> None:
    for run in list(_active):
        try:
            run._flush_at_exit()
        except Exception:
            pass


atexit.register(_flush_all_at_exit)


def record_seed_on_active_runs(seed: int) -> None:
    """lab.seed_everything() after init(): record the seed on the open runs."""
    for run in list(_active):
        try:
            run._record_seed(seed)
        except Exception:
            pass


def _to_value(value: Any) -> float:
    if isinstance(value, (str, bytes)):
        raise TypeError("strings are not metric values")
    item = getattr(value, "item", None)  # numpy scalars, 1-element torch tensors
    if callable(item):
        value = item()
    return float(value)


def _to_step(step: Any) -> int:
    if isinstance(step, bool):
        raise TypeError("bool is not a step")
    item = getattr(step, "item", None)  # numpy ints, 0-d torch tensors
    if callable(item) and not isinstance(step, int):
        step = item()
        if isinstance(step, bool):
            raise TypeError("bool is not a step")
    try:
        n = operator.index(step)
    except TypeError:
        f = float(step)
        if not f.is_integer():
            raise ValueError("step must be a whole number") from None
        n = int(f)
    if n < 0:
        raise ValueError("step must be >= 0")
    return n


class Run:
    """Created by lab.init(). Use run.log(), run.finish(), or `with lab.init(...) as run:`."""

    def __init__(
        self,
        transport: Transport,
        start_payload: Dict[str, Any],
        *,
        run_id: Optional[str] = None,
        capture_exceptions: bool = True,
        flush_interval: float = FLUSH_INTERVAL_S,
        flush_size: int = FLUSH_SIZE,
        heartbeat_interval: float = HEARTBEAT_INTERVAL_S,
        start_retry_interval: float = START_RETRY_INTERVAL_S,
        start_timeout: float = START_TIMEOUT_S,
        finish_timeout: float = FINISH_TIMEOUT_S,
        max_buffer: int = MAX_BUFFER,
        system_metrics: bool = True,
        sampler_factory: Callable[[], Any] = SystemSampler,
    ) -> None:
        self.id: str = run_id or str(uuid.uuid4())
        self.project: str = start_payload.get("project", "")
        self.name: str = start_payload.get("name", "")
        self.capture_exceptions = capture_exceptions
        self._transport = transport
        self._payload = {**start_payload, "id": self.id}

        self.flush_interval = flush_interval
        self.flush_size = flush_size
        self.heartbeat_interval = heartbeat_interval
        self.start_retry_interval = start_retry_interval
        self.finish_timeout = finish_timeout
        self.max_buffer = max_buffer

        self._lock = threading.Lock()  # buffer, step counter, state
        self._start_lock = threading.Lock()  # one start attempt at a time
        self._buffer: Deque[Metric] = collections.deque()
        self._next_step = 0
        self._closing = False
        self._status: Optional[str] = None  # "finished" | "error" once closed
        self._started = False  # the server knows this run
        self._disabled = False  # permanent problem (bad key, ...): stop talking to the server
        self._last_start_attempt = 0.0
        self._warned: Set[str] = set()
        self._dropped = 0
        self.metrics_sent = 0
        self._t0 = time.monotonic()
        self._summary: Dict[str, float] = {}  # everything set with summary()
        self._pending_summary: Dict[str, float] = {}  # not yet on the server
        self._pending_seed: Optional[int] = None
        self._sampler: Optional[Any] = None
        self._sample_lock = threading.Lock()  # one sys/ sample at a time (heartbeat thread vs finish/error)
        if system_metrics:
            try:
                self._sampler = sampler_factory()
            except Exception:
                self._sampler = None

        self._wake = threading.Event()
        self._stop = threading.Event()

        # One quick try only: if the server is down, init() must not hold up
        # training. The flush thread keeps retrying in the background.
        self._try_start(deadline=time.monotonic() + start_timeout, attempts=1)
        if not self._started and not self._disabled:
            self._warn(
                "offline",
                f"server not reachable, running offline. Metrics are buffered and start is retried every "
                f"{start_retry_interval:g}s with the same run id ({self.id}). Training continues.",
            )

        self._flush_thread = threading.Thread(target=self._flush_loop, name="lab-flush", daemon=True)
        self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, name="lab-heartbeat", daemon=True)
        self._flush_thread.start()
        self._heartbeat_thread.start()
        _active.add(self)
        if capture_exceptions:
            hooks.register(self)

    # ------------------------------------------------------------------ public

    @property
    def status(self) -> Optional[str]:
        """None while running; "finished" or "error" after finish()/error()."""
        return self._status

    @property
    def offline(self) -> bool:
        """True while the server has not acknowledged the run yet."""
        return not self._started

    def log(self, metrics: Mapping[str, Any], step: Optional[int] = None) -> None:
        """Queue metrics. Returns immediately; never raises, never touches the network."""
        try:
            if not isinstance(metrics, Mapping):
                self._warn("log_type", f"log() expects a dict of metrics, got {type(metrics).__name__}; ignored")
                return
            if self._closing:  # quick check; repeated under the lock below
                self._warn("log_closed", "log() after finish()/error() is ignored")
                return
            # Convert and validate outside the lock: value.item() on a CUDA tensor waits for
            # the GPU, and the flush and heartbeat threads must not wait behind that.
            explicit_step: Optional[int] = None
            if step is not None:
                try:
                    explicit_step = _to_step(step)
                except (TypeError, ValueError) as err:
                    self._warn(f"step:{step!r}", f"invalid step {step!r} ({err}); these metrics were skipped")
                    return
            points: List[Tuple[str, float]] = []
            for raw_key, raw_value in metrics.items():
                key = str(raw_key).strip()
                if not key or len(key) > MAX_KEY_LEN:
                    self._warn(f"key:{key[:50]}", f"metric key must be 1-{MAX_KEY_LEN} characters; {key[:50]!r} skipped")
                    continue
                try:
                    value = _to_value(raw_value)
                except Exception:
                    self._warn(f"type:{key}", f"metric {key!r} is not a number ({type(raw_value).__name__}); skipped")
                    continue
                if not math.isfinite(value):
                    self._warn(f"nan:{key}", f"metric {key!r} is NaN/inf; skipping such values for this key")
                    continue
                points.append((key, value))

            with self._lock:
                if self._closing:
                    self._warn("log_closed", "log() after finish()/error() is ignored")
                    return
                s = self._next_step if explicit_step is None else explicit_step
                self._next_step = max(self._next_step, s + 1)
                for key, value in points:
                    self._buffer.append((s, key, value))
                while len(self._buffer) > self.max_buffer:
                    self._buffer.popleft()
                    self._dropped += 1
                if self._dropped:
                    self._warn(
                        "overflow",
                        f"buffer full ({self.max_buffer} metrics, server unreachable); dropping the oldest",
                    )
                if len(self._buffer) >= self.flush_size:
                    self._wake.set()
        except Exception as err:  # never break the training loop
            self._warn("log_internal", f"internal error in log(): {err!r}")

    def summary(self, values: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> Dict[str, float]:
        """Set final numbers for the run, e.g. run.summary({"test/f1": 0.92}) or run.summary(test_acc=91.2).

        Calls merge: a key given again is overwritten. Values must be numbers.
        Returns all summary values set so far. Sent in the background (and at
        finish()); never raises, never touches the network here.
        """
        try:
            merged: Dict[str, Any] = {}
            if values is not None:
                if not isinstance(values, Mapping):
                    self._warn("summary_type", f"summary() expects a dict, got {type(values).__name__}; ignored")
                else:
                    merged.update(values)
            merged.update(kwargs)
            clean: Dict[str, float] = {}
            for raw_key, raw_value in merged.items():
                key = str(raw_key).strip()
                if not key or len(key) > MAX_KEY_LEN:
                    self._warn(f"skey:{key[:50]}", f"summary key must be 1-{MAX_KEY_LEN} characters; {key[:50]!r} skipped")
                    continue
                try:
                    value = _to_value(raw_value)
                except Exception:
                    self._warn(f"stype:{key}", f"summary {key!r} is not a number ({type(raw_value).__name__}); skipped")
                    continue
                if not math.isfinite(value):
                    self._warn(f"snan:{key}", f"summary {key!r} is NaN/inf; skipped")
                    continue
                clean[key] = value
            with self._lock:
                if self._closing:
                    self._warn("summary_closed", "summary() after finish()/error() is ignored; call it before finish()")
                    return dict(self._summary)
                self._summary.update(clean)
                self._pending_summary.update(clean)
                out = dict(self._summary)
            if clean:
                self._wake.set()
            return out
        except Exception as err:
            self._warn("summary_internal", f"internal error in summary(): {err!r}")
            return {}

    def finish(self) -> None:
        """Flush and mark the run finished. A second call does nothing."""
        self._complete("finished", None)

    def error(self, traceback: Optional[str] = None) -> None:
        """Flush and mark the run failed with a traceback. A second call does nothing."""
        self._complete("error", traceback or "(no traceback)")

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, etype: Any, evalue: Any, tb: Any) -> bool:
        if etype is None:
            self.finish()
        else:
            self.error(hooks.format_exception(etype, evalue, tb))
        return False  # re-raise

    def __repr__(self) -> str:
        state = self._status or ("offline" if self.offline else "running")
        return f"<lab.Run {self.project}/{self.name} id={self.id} {state}>"

    # ---------------------------------------------------------------- internals

    def _warn(self, key: str, message: str) -> None:
        if key in self._warned:
            return
        self._warned.add(key)
        logger.warning("lab: %s", message)

    def _try_start(self, deadline: Optional[float] = None, attempts: Optional[int] = None) -> None:
        with self._start_lock:
            if self._started or self._disabled:
                return
            self._last_start_attempt = time.monotonic()
            res = self._transport.post(
                "/api/runs/start", _jsonable(self._payload), deadline=deadline, attempts=attempts
            )
            if res.ok:
                status = (res.data or {}).get("status") if isinstance(res.data, dict) else None
                if status in ("finished", "error"):
                    self._disabled = True
                    self._warn("start_done", f"run {self.id} is already {status} on the server; nothing more is sent")
                    return
                self._started = True
                if "offline" in self._warned:
                    logger.warning("lab: back online, run %s started on the server", self.id)
            elif res.outcome == "client_error":
                self._disabled = True
                self._warn("start_rejected", f"server rejected the run ({_explain(res)}); tracking is off for this run")
            # "failed": stay offline; the flush thread retries later

    def _record_seed(self, seed: int) -> None:
        with self._lock:
            if self._closing:
                return
            self._payload["seed"] = seed  # an offline run still sends it with start
            self._pending_seed = seed
        self._wake.set()

    def _log_system(self, metrics: Mapping[str, float]) -> None:
        """sys/ metrics, step = whole seconds since init(). Does not move log()'s step counter.

        Accepted while finish()/error() is still sending (its last sample, or a
        heartbeat sample that was in progress); dropped once the run is closed.
        """
        if not metrics:
            return
        step = int(time.monotonic() - self._t0)
        with self._lock:
            if self._status is not None:
                return
            for key, value in metrics.items():
                if math.isfinite(value):
                    self._buffer.append((step, key, float(value)))
            while len(self._buffer) > self.max_buffer:
                self._buffer.popleft()
                self._dropped += 1

    def _send_meta(self, deadline: Optional[float] = None) -> bool:
        """Send pending summary values and seed. Returns False if delivery is failing (kept for later)."""
        while not self._disabled:
            with self._lock:
                seed = self._pending_seed
                keys = list(self._pending_summary)[:MAX_SUMMARY_KEYS]
                part = {k: self._pending_summary[k] for k in keys}
                if seed is None and not part:
                    return True
                self._pending_seed = None
                for k in keys:
                    del self._pending_summary[k]
            body: Dict[str, Any] = {}
            if part:
                body["summary"] = part
            if seed is not None:
                body["seed"] = seed
            res = self._transport.post(f"/api/runs/{self.id}/update", body, deadline=deadline)
            if res.ok:
                continue
            if res.outcome == "client_error":
                if res.status == 401:
                    self._disabled = True
                self._warn(f"update_{res.status}", f"server rejected the summary/seed ({_explain(res)}); dropped")
                continue
            with self._lock:  # put back, unless a newer value was set meanwhile
                for k, v in part.items():
                    self._pending_summary.setdefault(k, v)
                if seed is not None and self._pending_seed is None:
                    self._pending_seed = seed
            self._warn("update_failed", f"could not send the summary/seed ({res.error}); retrying")
            return False
        return True

    def _take_batch(self) -> list:
        with self._lock:
            n = min(self.flush_size, len(self._buffer))
            return [self._buffer.popleft() for _ in range(n)]

    def _requeue(self, batch: list) -> None:
        with self._lock:
            self._buffer.extendleft(reversed(batch))
            while len(self._buffer) > self.max_buffer:
                self._buffer.pop()  # newest go first here: the batch being retried is older
                self._dropped += 1

    def _send_pending(self, deadline: Optional[float] = None, stop: Optional[threading.Event] = None) -> bool:
        """Send everything buffered. Returns False if delivery is failing (data kept)."""
        while not self._disabled:
            if stop is not None and stop.is_set():
                return True
            batch = self._take_batch()
            if not batch:
                return True
            payload = {"metrics": [{"step": s, "key": k, "value": v} for s, k, v in batch]}
            res = self._transport.post(f"/api/runs/{self.id}/log", payload, deadline=deadline)
            if res.ok:
                self.metrics_sent += len(batch)
                continue
            if res.outcome == "client_error":
                if res.status == 401:
                    self._disabled = True
                self._warn(f"log_{res.status}", f"server rejected metrics ({_explain(res)}); {len(batch)} dropped")
                continue
            self._requeue(batch)
            self._warn("log_failed", f"could not send metrics ({res.error}); keeping them and retrying")
            return False
        return True

    def _flush_loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self.flush_interval)
            self._wake.clear()
            if self._stop.is_set():
                break
            try:
                if not self._started and not self._disabled:
                    if time.monotonic() - self._last_start_attempt >= self.start_retry_interval:
                        self._try_start()
                if self._started:
                    self._send_pending(stop=self._stop)
                    if not self._stop.is_set():
                        self._send_meta()
            except Exception as err:
                self._warn("flush_internal", f"internal error in flush thread: {err!r}")

    def _sample_system(self, final: bool = False) -> None:
        """Take one sys/ sample into the buffer. Never raises.

        The heartbeat thread waits its turn; finish()/error() waits at most a few
        seconds for a sample in progress, then goes on without its own.
        """
        if self._sampler is None or self._disabled:
            return
        if not self._sample_lock.acquire(timeout=FINAL_SAMPLE_WAIT_S if final else -1):
            return
        try:
            sampler = self._sampler
            if sampler is not None:
                self._log_system(sampler.sample())
        except Exception as err:
            self._warn("sys_internal", f"system metrics turned off: {err!r}")
            self._sampler = None
        finally:
            self._sample_lock.release()

    def _heartbeat_loop(self) -> None:
        # First sample right away (here, not in init(), so init() never waits for
        # nvidia-smi): runs shorter than one interval still get a record.
        self._sample_system()
        while not self._stop.wait(self.heartbeat_interval):
            if self._disabled:
                return
            self._sample_system()
            if not self._started:
                continue
            try:
                res = self._transport.post(
                    f"/api/runs/{self.id}/heartbeat", deadline=time.monotonic() + self.heartbeat_interval
                )
                if res.outcome == "client_error":
                    self._warn("heartbeat_stop", f"heartbeat stopped ({_explain(res)})")
                    return
            except Exception as err:
                self._warn("heartbeat_internal", f"internal error in heartbeat thread: {err!r}")

    def _complete(self, kind: str, traceback: Optional[str]) -> None:
        with self._lock:
            if self._closing:
                return
            self._closing = True
        try:
            deadline = time.monotonic() + self.finish_timeout
            self._stop.set()
            self._wake.set()
            # Last sys/ sample: GPU memory just before the end (an OOM error shows how full it was).
            self._sample_system(final=True)
            # Let the batch the flush thread is sending finish (or requeue itself), so it is
            # not lost when the script ends right after finish(). Bounded: at most
            # FLUSH_JOIN_S, and never more than half of what is left of finish_timeout.
            self._flush_thread.join(timeout=max(0.0, min(FLUSH_JOIN_S, (deadline - time.monotonic()) / 2)))

            if self._disabled:
                return
            if not self._started:
                self._try_start(deadline=deadline, attempts=1)  # still offline: one last quick try
            if not self._started:
                if not self._disabled:
                    self._warn("never_started", f"server never reachable; run {self.id} was not recorded")
                return

            delivered = self._send_pending(deadline=deadline)
            if not self._send_meta(deadline=deadline):
                self._warn("summary_undelivered", "summary/seed could not be delivered")
            if kind == "finished":
                res = self._transport.post(f"/api/runs/{self.id}/finish", deadline=deadline)
            else:
                tb = (traceback or "")[-MAX_TRACEBACK_CHARS:]
                res = self._transport.post(f"/api/runs/{self.id}/error", {"traceback": tb}, deadline=deadline)

            if res.ok:
                logger.info("lab: run %s marked %s", self.id, kind)
            else:
                self._warn(
                    "complete_failed",
                    f"could not mark run {kind} ({_explain(res)}); it will show as dead once heartbeats stop",
                )
            if not delivered or self._buffer:
                self._warn("undelivered", f"{len(self._buffer)} metrics could not be delivered")
        except Exception as err:
            self._warn("complete_internal", f"internal error in {kind}(): {err!r}")
        finally:
            with self._lock:
                self._status = kind
            hooks.unregister(self)
            _active.discard(self)
            self._transport.close()

    def _flush_at_exit(self) -> None:
        if self._closing or not self._started or self._disabled:
            return
        self._send_pending(deadline=time.monotonic() + 5.0)


def _explain(res: Result) -> str:
    if res.status == 401:
        return "HTTP 401: LAB_API_KEY is wrong"
    return res.error or f"HTTP {res.status}"


def _jsonable(value: Any, _depth: int = 0) -> Any:
    """config may hold Paths, dtypes, numpy values, NaN...: make it JSON-safe."""
    if _depth > 20:
        return str(value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v, _depth + 1) for v in value]
    item = getattr(value, "item", None)  # numpy / torch scalars
    if callable(item):
        try:
            return _jsonable(item(), _depth + 1)
        except Exception:
            pass
    return str(value)
