import time

import pytest
import requests
import responses

from lab.transport import Transport

BASE = "https://api.example.test"
PATH = "/api/runs/start"


@pytest.fixture
def sleeps():
    return []


@pytest.fixture
def transport(sleeps):
    return Transport(BASE, "test-key", sleep=sleeps.append)


@responses.activate
def test_success_sends_key_and_json(transport):
    responses.post(BASE + PATH, json={"run_id": "r1"}, status=201)
    res = transport.post(PATH, {"project": "p"})
    assert res.ok and res.status == 201 and res.data == {"run_id": "r1"}
    call = responses.calls[0].request
    assert call.headers["X-API-Key"] == "test-key"
    assert call.headers["User-Agent"].startswith("research-os-lab/")
    assert call.body == b'{"project": "p"}'


@responses.activate
@pytest.mark.parametrize("status", [500, 502, 503])
def test_5xx_retries_three_times_with_exponential_backoff(transport, sleeps, status):
    responses.post(BASE + PATH, json={"error": {"code": "x", "message": "down"}}, status=status)
    res = transport.post(PATH)
    assert res.outcome == "failed" and res.status == status
    assert len(responses.calls) == 3
    assert len(sleeps) == 2  # no sleep after the last attempt
    assert 1.0 <= sleeps[0] <= 1.25 and 2.0 <= sleeps[1] <= 2.5


@responses.activate
def test_network_error_retries_then_fails(transport, sleeps):
    responses.post(BASE + PATH, body=requests.ConnectionError("connection refused"))
    res = transport.post(PATH)
    assert res.outcome == "failed"
    assert "ConnectionError" in res.error
    assert len(responses.calls) == 3


@responses.activate
def test_recovers_when_a_retry_succeeds(transport, sleeps):
    responses.post(BASE + PATH, status=503)
    responses.post(BASE + PATH, json={"ok": True}, status=200)
    assert transport.post(PATH).ok
    assert len(responses.calls) == 2 and len(sleeps) == 1


@responses.activate
@pytest.mark.parametrize("status", [400, 401, 404, 409, 413])
def test_4xx_is_not_retried(transport, sleeps, status):
    responses.post(BASE + PATH, json={"error": {"code": "bad", "message": "nope"}}, status=status)
    res = transport.post(PATH)
    assert res.outcome == "client_error" and res.status == status
    assert res.error == f"HTTP {status}: bad: nope"
    assert len(responses.calls) == 1 and sleeps == []


@responses.activate
def test_non_json_error_body_is_fine(transport):
    responses.post(BASE + PATH, body="<html>Bad Gateway</html>", status=502)
    res = transport.post(PATH)
    assert res.outcome == "failed" and res.data is None


def test_deadline_stops_retrying():
    calls = []

    class SlowSession:
        def post(self, *a, **k):
            calls.append(k["timeout"])
            raise requests.Timeout("read timed out")

        def close(self):
            pass

    t = Transport(BASE, "k", session=SlowSession(), sleep=lambda s: None, backoff_base=10)
    start = time.monotonic()
    res = t.post(PATH, deadline=time.monotonic() + 1.0)
    assert res.outcome == "failed"
    assert len(calls) == 1  # a 10s backoff would pass the deadline, so no second attempt
    assert calls[0][0] <= 1.0 and calls[0][1] <= 1.0  # timeouts clipped to the deadline
    assert time.monotonic() - start < 1.0


def test_unexpected_exception_never_escapes():
    class Broken:
        def post(self, *a, **k):
            raise ValueError("weird")

        def close(self):
            pass

    t = Transport(BASE, "k", session=Broken(), sleep=lambda s: None)
    res = t.post(PATH)
    assert res.outcome == "failed" and "ValueError" in res.error


def test_each_thread_gets_its_own_session():
    import threading

    t = Transport(BASE, "k")
    seen = []
    th = threading.Thread(target=lambda: seen.append(t._session()))
    th.start()
    th.join()
    assert t._session() is t._session()
    assert seen[0] is not t._session()
    t.close()
    assert t._sessions == []


@responses.activate
def test_attempts_can_be_overridden_per_call(transport, sleeps):
    responses.post(BASE + PATH, status=503)
    assert transport.post(PATH, attempts=1).outcome == "failed"
    assert len(responses.calls) == 1 and sleeps == []


@responses.activate
def test_retry_backoff_does_not_touch_global_random(transport):
    """Retry jitter must not advance the user's seeded global `random` state."""
    import random

    responses.post(BASE + PATH, status=503)
    random.seed(42)
    expected = [random.random() for _ in range(3)]
    random.seed(42)
    res = transport.post(PATH)  # 3 attempts -> 2 backoffs
    assert res.outcome == "failed"
    assert [random.random() for _ in range(3)] == expected
