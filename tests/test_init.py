"""lab.init() end to end: real Transport, HTTP faked with `responses`."""

import functools
import json
import re
import sys
import time
import uuid

import pytest
import requests
import responses

import lab
from lab.transport import Transport

URL = "https://research-os.example.test"
KEY = "test-key-123"


@pytest.fixture(autouse=True)
def fast_backoff(monkeypatch):
    monkeypatch.setattr(lab, "Transport", functools.partial(Transport, sleep=lambda s: None))
    monkeypatch.setattr(lab, "detect_gpu", lambda: None)
    monkeypatch.setattr(lab.seeding, "_last_seed", None)


def body(call):
    return json.loads(call.request.body)


def paths():
    return [c.request.url.replace(URL, "") for c in responses.calls]


@responses.activate
def test_full_flow():
    responses.post(f"{URL}/api/runs/start", json={"status": "running", "created": True}, status=201)
    responses.post(re.compile(rf"{URL}/api/runs/[^/]+/log"), json={})
    responses.post(re.compile(rf"{URL}/api/runs/[^/]+/finish"), json={"notification": "sent"})

    run = lab.init(
        project="MDocAgent",
        name="papertab-t4-run1",
        config={"lr": 1e-4, "batch_size": 8},
        api_url=URL + "/",
        api_key=KEY,
        platform="kaggle",
        gpu="Tesla T4 x2",
        capture_exceptions=False,
    )
    for epoch in range(3):
        run.log({"loss": 0.42 - epoch / 10, "acc": 0.81}, step=epoch)
    run.finish()

    start = body(responses.calls[0])
    assert uuid.UUID(start["id"]) and start["id"] == run.id
    env = start.pop("env")
    assert env["lab"] == lab.__version__ and env["python"] and env["gpu"] == "Tesla T4 x2"
    assert start == {
        "id": run.id,
        "project": "MDocAgent",
        "name": "papertab-t4-run1",
        "platform": "kaggle",
        "gpu": "Tesla T4 x2",
        "config": {"lr": 1e-4, "batch_size": 8},
        "notify": True,
    }
    assert responses.calls[0].request.headers["X-API-Key"] == KEY
    assert paths() == ["/api/runs/start", f"/api/runs/{run.id}/log", f"/api/runs/{run.id}/finish"]
    assert len(body(responses.calls[1])["metrics"]) == 6
    assert run.status == "finished"


@responses.activate
def test_start_after_a_503_reuses_the_same_id():
    responses.post(f"{URL}/api/runs/start", status=503)
    responses.post(f"{URL}/api/runs/start", json={"status": "running"}, status=201)
    responses.post(re.compile(rf"{URL}/api/runs/[^/]+/finish"), json={})
    run = lab.init("p", "r", api_url=URL, api_key=KEY, platform="local", capture_exceptions=False)
    assert run.offline  # init() tries once, then goes offline instead of waiting
    run.finish()  # still offline at finish: one more start try, which now succeeds
    starts = [body(c)["id"] for c in responses.calls if c.request.url.endswith("/start")]
    assert starts == [run.id, run.id]
    assert paths()[-1] == f"/api/runs/{run.id}/finish"


@responses.activate
def test_server_down_everything_still_returns_quickly():
    responses.post(re.compile(rf"{URL}/.*"), body=requests.ConnectionError("Failed to establish a new connection"))
    t0 = time.monotonic()
    run = lab.init("p", "r", api_url=URL, api_key=KEY, platform="colab", capture_exceptions=False)
    assert run.offline
    for i in range(5000):
        run.log({"loss": 1.0}, step=i)
    run.finish()
    assert time.monotonic() - t0 < 5
    assert run.status == "finished"


def test_config_error_before_training(monkeypatch):
    monkeypatch.delenv("LAB_API_URL", raising=False)
    monkeypatch.delenv("LAB_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "google.colab", None)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", None)
    with pytest.raises(lab.ConfigError, match="LAB_API_URL was not found"):
        lab.init("p", "r")


def test_env_vars_are_used(monkeypatch):
    monkeypatch.setenv("LAB_API_URL", URL)
    monkeypatch.setenv("LAB_API_KEY", KEY)
    with responses.RequestsMock() as rsps:
        rsps.post(f"{URL}/api/runs/start", json={"status": "running"}, status=201)
        rsps.post(re.compile(rf"{URL}/api/runs/[^/]+/finish"), json={})
        run = lab.init("p", "r", platform="local", capture_exceptions=False)
        run.finish()
        assert rsps.calls[0].request.headers["X-API-Key"] == KEY


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"project": "", "name": "r"}, "project must be a non-empty string"),
        ({"project": "p", "name": "   "}, "name must be a non-empty string"),
        ({"project": "p" * 201, "name": "r"}, "at most 200"),
        ({"project": "p", "name": "r", "platform": "aws"}, "platform must be one of"),
        ({"project": "p", "name": "r", "config": [1]}, "config must be a dict"),
        ({"project": "p", "name": "r", "notify": "no"}, "notify must be True or False"),
        ({"project": "p", "name": "r", "notify": 0}, "notify must be True or False"),
        ({"project": "p", "name": "r", "group": ""}, "group must be a non-empty string"),
        ({"project": "p", "name": "r", "group": "g" * 201}, "at most 200"),
        ({"project": "p", "name": "r", "seed": "42"}, "seed must be an int"),
        ({"project": "p", "name": "r", "seed": True}, "seed must be an int"),
        ({"project": "p", "name": "r", "seed": 2**60}, "seed must be an int"),
        ({"project": "p", "name": "r", "capture_env": "yes"}, "capture_env must be True or False"),
        ({"project": "p", "name": "r", "system_metrics": 1}, "system_metrics must be True or False"),
    ],
)
def test_bad_arguments_raise_value_error(kwargs, match):
    with pytest.raises(ValueError, match=match):
        lab.init(api_url=URL, api_key=KEY, **kwargs)


@responses.activate
def test_platform_and_gpu_are_detected_when_not_given(monkeypatch):
    monkeypatch.setattr(lab, "detect_platform", lambda: "colab")
    monkeypatch.setattr(lab, "detect_gpu", lambda: "Tesla T4")
    responses.post(f"{URL}/api/runs/start", json={"status": "running"}, status=201)
    responses.post(re.compile(rf"{URL}/api/runs/[^/]+/finish"), json={})
    run = lab.init("p", "r", api_url=URL, api_key=KEY, capture_exceptions=False)
    run.finish()
    start = body(responses.calls[0])
    assert start["platform"] == "colab" and start["gpu"] == "Tesla T4"


@responses.activate
def test_no_gpu_means_no_gpu_field():
    responses.post(f"{URL}/api/runs/start", json={"status": "running"}, status=201)
    responses.post(re.compile(rf"{URL}/api/runs/[^/]+/finish"), json={})
    run = lab.init("p", "r", api_url=URL, api_key=KEY, platform="local", capture_exceptions=False)
    run.finish()
    assert "gpu" not in body(responses.calls[0])


@responses.activate
def test_notify_false_is_sent_with_start():
    responses.post(f"{URL}/api/runs/start", json={"status": "running", "created": True}, status=201)
    responses.post(re.compile(rf"{URL}/api/runs/[^/]+/finish"), json={"notification": "muted"})
    run = lab.init(project="p", name="quiet", api_url=URL, api_key=KEY, notify=False, capture_exceptions=False)
    run.finish()
    assert body(responses.calls[0])["notify"] is False
    assert run.status == "finished"


@responses.activate
def test_group_seed_and_summary_reach_the_server():
    responses.post(f"{URL}/api/runs/start", json={"status": "running"}, status=201)
    responses.post(re.compile(rf"{URL}/api/runs/[^/]+/update"), json={})
    responses.post(re.compile(rf"{URL}/api/runs/[^/]+/finish"), json={})
    run = lab.init("p", "lr-3e-4", api_url=URL, api_key=KEY, platform="local", group=" lr-sweep ", seed=1234,
                   capture_exceptions=False, system_metrics=False)
    assert run.summary({"test/f1": 0.92}) == {"test/f1": 0.92}
    assert run.summary(test_acc=91.2, **{"test/f1": 0.93}) == {"test/f1": 0.93, "test_acc": 91.2}
    run.finish()
    start = body(responses.calls[0])
    assert start["group"] == "lr-sweep" and start["seed"] == 1234
    updates = [body(c) for c in responses.calls if c.request.url.endswith("/update")]
    merged = {}
    for u in updates:
        merged.update(u["summary"])
    assert merged == {"test/f1": 0.93, "test_acc": 91.2}
    assert paths()[-1].endswith("/finish")  # the summary is sent before finish


@responses.activate
def test_seed_everything_before_init_is_recorded():
    responses.post(f"{URL}/api/runs/start", json={"status": "running"}, status=201)
    responses.post(re.compile(rf"{URL}/api/runs/[^/]+/finish"), json={})
    lab.seed_everything(7)
    run = lab.init("p", "r", api_url=URL, api_key=KEY, platform="local", capture_exceptions=False, system_metrics=False)
    run.finish()
    assert body(responses.calls[0])["seed"] == 7


@responses.activate
def test_no_seed_is_sent_unless_given_and_capture_env_false_sends_no_env():
    responses.post(f"{URL}/api/runs/start", json={"status": "running"}, status=201)
    responses.post(re.compile(rf"{URL}/api/runs/[^/]+/finish"), json={})
    run = lab.init("p", "r", api_url=URL, api_key=KEY, platform="local", capture_env=False, capture_exceptions=False)
    run.finish()
    start = body(responses.calls[0])
    assert "seed" not in start and "env" not in start and "group" not in start


def test_version():
    assert lab.__version__ == "0.3.0"
