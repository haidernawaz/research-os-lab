import logging
import math
import threading
import time
import uuid
from pathlib import Path

import pytest

from lab import hooks
from lab.run import Run, _jsonable
from tests.fakes import FakeServer, wait_until

PAYLOAD = {"project": "MDocAgent", "name": "papertab-t4-run1", "platform": "colab", "config": {"lr": 1e-4}}


def make_run(server, **kw):
    opts = dict(
        flush_interval=0.05,
        heartbeat_interval=60,
        start_retry_interval=0.05,
        finish_timeout=3,
        capture_exceptions=False,
    )
    opts.update(kw)
    return Run(server, dict(PAYLOAD), **opts)


@pytest.fixture
def server():
    return FakeServer()


def lab_warnings(caplog, text):
    return [r for r in caplog.records if r.name == "lab" and r.levelno == logging.WARNING and text in r.getMessage()]


# ------------------------------------------------------------------ start


def test_start_sends_client_uuid_and_payload(server):
    run = make_run(server)
    (_, path, payload), = server.of("start")
    assert path == "/api/runs/start"
    assert payload["id"] == run.id and uuid.UUID(run.id).version == 4
    assert payload["project"] == "MDocAgent" and payload["config"] == {"lr": 1e-4}
    assert not run.offline
    run.finish()


def test_offline_start_retries_with_the_same_id_and_delivers_buffered_metrics(server, caplog):
    server.down_for["start"] = 3
    run = make_run(server)
    assert run.offline
    assert lab_warnings(caplog, "running offline")
    run.log({"loss": 1.0}, step=0)  # logged while offline
    assert wait_until(lambda: not run.offline)
    assert wait_until(lambda: server.delivered() == [(0, "loss", 1.0)])
    ids = {payload["id"] for _, _, payload in server.of("start")}
    assert ids == {run.id} and len(server.of("start")) == 4
    run.finish()


def test_init_tries_start_once_and_background_retries_use_full_attempts(server):
    server.down_for["start"] = 2
    run = make_run(server)
    assert wait_until(lambda: not run.offline)
    starts = [a for k, a in server.attempts_used if k == "start"]
    assert starts[0] == 1  # init(): a single quick try
    assert all(a is None for a in starts[1:])  # background: transport default (3 with backoff)
    run.finish()


def test_start_rejected_with_401_disables_the_run(server, caplog):
    server.behaviour["start"] = 401
    run = make_run(server)
    run.log({"loss": 1.0})
    run.finish()
    assert server.kinds() == ["start"]  # nothing else is sent
    assert lab_warnings(caplog, "LAB_API_KEY is wrong")
    assert run.status == "finished"


def test_start_for_an_already_finished_run_sends_nothing_more(server, caplog):
    server.start_status = "finished"
    run = make_run(server)
    run.log({"loss": 1.0})
    run.finish()
    assert server.kinds() == ["start"]
    assert lab_warnings(caplog, "already finished")


# --------------------------------------------------------------- batching


def test_flush_size_triggers_a_batch_and_batches_are_capped(server):
    run = make_run(server, flush_interval=60, flush_size=500)
    for i in range(1200):
        run.log({"loss": float(i)}, step=i)
    assert wait_until(lambda: len(server.delivered()) >= 1000)
    assert all(len(p["metrics"]) <= 500 for _, _, p in server.of("log"))
    run.finish()
    assert len(server.delivered()) == 1200


def test_time_based_flush_without_finish(server):
    run = make_run(server, flush_interval=0.05)
    run.log({"loss": 0.5, "acc": 0.8}, step=3)
    assert wait_until(lambda: sorted(server.delivered()) == [(3, "acc", 0.8), (3, "loss", 0.5)])
    run.finish()


def test_finish_flushes_the_buffer_before_finishing(server):
    run = make_run(server, flush_interval=60)
    for i in range(10):
        run.log({"loss": 1.0 / (i + 1)}, step=i)
    assert server.of("log") == []  # nothing sent yet
    run.finish()
    assert len(server.delivered()) == 10
    kinds = server.kinds()
    assert kinds[-1] == "finish" and kinds.index("log") < kinds.index("finish")


def test_failed_batch_is_kept_and_delivered_once_later(server):
    server.down_for["log"] = 2
    run = make_run(server)
    for i in range(5):
        run.log({"loss": float(i)}, step=i)
    assert wait_until(lambda: len(server.delivered()) == 5)
    run.finish()
    assert sorted(server.delivered()) == [(i, "loss", float(i)) for i in range(5)]


def test_4xx_on_log_drops_the_batch_and_continues(server, caplog):
    server.behaviour["log"] = 400
    run = make_run(server)
    run.log({"loss": 1.0})
    assert wait_until(lambda: len(server.of("log")) == 1)
    run.log({"loss": 2.0})
    run.finish()
    assert len(server.of("log")) == 2  # not retried; the next batch still went
    assert lab_warnings(caplog, "server rejected metrics")
    assert server.kinds()[-1] == "finish"


def test_buffer_is_bounded_when_the_server_stays_down(server, caplog):
    server.down_for["start"] = 10**6
    run = make_run(server, max_buffer=100, start_retry_interval=60)
    for i in range(250):
        run.log({"x": float(i)}, step=i)
    assert len(run._buffer) == 100
    assert [m[0] for m in run._buffer][:3] == [150, 151, 152]  # oldest were dropped
    assert lab_warnings(caplog, "buffer full")
    run.finish()


# ----------------------------------------------------- never stop training


def test_server_down_does_not_slow_or_stop_training():
    server = FakeServer(delay=0.3)  # every request hangs, then fails
    for k in ("start", "log", "heartbeat", "finish", "error"):
        server.behaviour[k] = "down"
    t0 = time.monotonic()
    run = make_run(server, finish_timeout=1.0)
    init_time = time.monotonic() - t0

    worst = 0.0
    t1 = time.monotonic()
    for step in range(10_000):
        s = time.perf_counter()
        run.log({"loss": 1.0 / (step + 1), "acc": 0.5}, step=step)
        worst = max(worst, time.perf_counter() - s)
    loop_time = time.monotonic() - t1

    t2 = time.monotonic()
    run.finish()
    finish_time = time.monotonic() - t2

    assert init_time < 1.0  # one failed attempt, then offline
    assert loop_time < 2.0 and worst < 0.05  # log() never waits on the network
    assert finish_time < 3.5  # bounded by finish_timeout (+ the 2s join cap)
    assert run.status == "finished"


def test_log_never_raises_on_garbage(server):
    run = make_run(server)

    class Weird:
        def __float__(self):
            raise RuntimeError("no")

    run.log(None)  # type: ignore[arg-type]
    run.log([1, 2])  # type: ignore[arg-type]
    run.log({"a": Weird(), "b": "0.5", "c": object(), "": 1, "k" * 201: 1})
    run.log({"ok": 1}, step=-1)
    run.log({"ok": 1}, step=1.5)
    run.log({"ok": 1}, step=True)
    run.finish()
    assert server.delivered() == []


# ---------------------------------------------------------------- values


def test_nan_and_inf_are_skipped_with_one_warning_per_key(server, caplog):
    run = make_run(server, flush_interval=60)
    run.log({"loss": math.nan, "acc": 0.9}, step=0)
    run.log({"loss": math.inf, "acc": 0.91}, step=1)
    run.log({"loss": -math.inf}, step=2)
    run.finish()
    assert sorted(server.delivered()) == [(0, "acc", 0.9), (1, "acc", 0.91)]
    assert len(lab_warnings(caplog, "'loss' is NaN/inf")) == 1


def test_numpy_like_scalars_and_ints_are_accepted(server):
    class Scalar:  # like numpy.float32 / a 1-element torch tensor
        def __init__(self, v):
            self.v = v

        def item(self):
            return self.v

    run = make_run(server, flush_interval=60)
    run.log({"loss": Scalar(0.25), "epoch": 3, "flag": True}, step=Scalar(7))  # type: ignore[arg-type]
    run.finish()
    assert sorted(server.delivered()) == [(7, "epoch", 3.0), (7, "flag", 1.0), (7, "loss", 0.25)]


def test_auto_step_counts_up_and_follows_explicit_steps(server):
    run = make_run(server, flush_interval=60)
    run.log({"a": 1})
    run.log({"a": 2})
    run.log({"a": 3}, step=10)
    run.log({"a": 4})
    run.finish()
    assert [s for s, _, _ in server.delivered()] == [0, 1, 10, 11]


def test_config_is_made_json_safe():
    assert _jsonable({"path": Path("a/b"), "nan": math.nan, "t": (1, 2), "nested": {1: math.inf}}) == {
        "path": str(Path("a/b")),
        "nan": None,
        "t": [1, 2],
        "nested": {"1": None},
    }


# ------------------------------------------------------- finish and error


def test_duplicate_finish_and_error_do_nothing(server):
    run = make_run(server)
    run.finish()
    run.finish()
    run.error("late traceback")
    assert server.kinds().count("finish") == 1 and "error" not in server.kinds()
    assert run.status == "finished"


def test_concurrent_finish_sends_once(server):
    run = make_run(server)
    threads = [threading.Thread(target=run.finish) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert server.kinds().count("finish") == 1


def test_log_after_finish_is_ignored(server, caplog):
    run = make_run(server)
    run.finish()
    run.log({"loss": 1.0})
    assert server.delivered() == []
    assert lab_warnings(caplog, "after finish")


def test_error_sends_traceback(server):
    run = make_run(server)
    run.error("Traceback...\nValueError: x")
    (_, path, payload), = server.of("error")
    assert path == f"/api/runs/{run.id}/error"
    assert payload == {"traceback": "Traceback...\nValueError: x"}
    assert run.status == "error"


def test_context_manager_success_finishes(server):
    with make_run(server) as run:
        run.log({"loss": 0.1})
    assert server.kinds()[-1] == "finish" and run.status == "finished"


def test_context_manager_exception_sends_error_and_reraises(server):
    with pytest.raises(ValueError, match="bad batch"):
        with make_run(server) as run:
            run.log({"loss": 0.1})
            raise ValueError("bad batch")
    (_, _, payload), = server.of("error")
    assert "ValueError: bad batch" in payload["traceback"]
    assert "Traceback (most recent call last)" in payload["traceback"]
    assert server.delivered() == [(0, "loss", 0.1)]
    assert "finish" not in server.kinds()


def test_context_manager_keyboard_interrupt(server):
    with pytest.raises(KeyboardInterrupt):
        with make_run(server):
            raise KeyboardInterrupt
    (_, _, payload), = server.of("error")
    assert payload == {"traceback": "Interrupted by user"}


def test_finish_while_offline_starts_then_finishes(server):
    server.down_for["start"] = 1
    run = make_run(server, start_retry_interval=60, flush_interval=60)
    assert run.offline
    run.log({"loss": 1.0})
    run.finish()
    assert server.kinds() == ["start", "start", "log", "finish"]


def test_complete_failure_warns_and_still_closes(server, caplog):
    server.behaviour["finish"] = "down"
    run = make_run(server)
    run.finish()
    assert run.status == "finished" and server.closed
    assert lab_warnings(caplog, "will show as dead")


# ------------------------------------------------------- heartbeat, threads


def test_heartbeat_runs_on_its_own_thread_and_stops_on_409(server):
    server.behaviour["heartbeat"] = "ok"
    run = make_run(server, heartbeat_interval=0.05)
    assert wait_until(lambda: len(server.of("heartbeat")) >= 3)
    server.behaviour["heartbeat"] = 409
    n = len(server.of("heartbeat"))
    time.sleep(0.3)
    assert len(server.of("heartbeat")) == n + 1  # one 409, then it stopped
    run.finish()


def test_heartbeat_keeps_going_while_a_flush_hangs():
    server = FakeServer()
    run = make_run(server, heartbeat_interval=0.05)
    server.delay = 0.0
    server.behaviour["log"] = "down"
    slow = threading.Event()
    original = server.post

    def post(path, payload=None, *, deadline=None, attempts=None):
        if path.endswith("/log"):
            slow.wait(1.0)  # flush thread stuck in a long request
        return original(path, payload, deadline=deadline, attempts=attempts)

    server.post = post  # type: ignore[assignment]
    run.log({"loss": 1.0})
    assert wait_until(lambda: len(server.of("heartbeat")) >= 3, timeout=0.9)
    slow.set()
    run.finish()


def test_logging_from_many_threads_loses_nothing(server):
    run = make_run(server, flush_size=200)

    def worker(t):
        for i in range(1000):
            run.log({f"w{t}": float(i)}, step=i)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    run.finish()
    got = server.delivered()
    assert len(got) == 8000 and len(set(got)) == 8000


def test_capture_exceptions_registers_with_hooks_until_finished(server):
    run = make_run(server, capture_exceptions=True)
    assert run in hooks._runs
    run.finish()
    assert run not in hooks._runs
    assert hooks.mode() is None
