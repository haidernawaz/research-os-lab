import random
import sys
import types

import pytest

import lab
from lab import seeding
from lab.run import Run
from tests.fakes import FakeServer, wait_until


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(seeding, "_last_seed", None)
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)


@pytest.fixture
def fake_libs(monkeypatch):
    """Fake numpy and torch in sys.modules that record what was set."""
    calls = {}
    np = types.ModuleType("numpy")
    np.random = types.SimpleNamespace(seed=lambda s: calls.__setitem__("numpy", s))
    torch = types.ModuleType("torch")
    torch.manual_seed = lambda s: calls.__setitem__("torch", s)
    torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(deterministic=False, benchmark=True))
    torch.use_deterministic_algorithms = lambda on, warn_only=False: calls.__setitem__("deterministic", (on, warn_only))
    monkeypatch.setitem(sys.modules, "numpy", np)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    return calls, torch


def test_seeds_random_numpy_and_torch(fake_libs):
    calls, torch = fake_libs
    assert lab.seed_everything(42) == {"random": True, "numpy": True, "torch": True}
    assert calls == {"numpy": 42, "torch": 42}
    a = random.random()
    random.seed(42)
    assert a == random.random()
    assert seeding._last_seed == 42
    assert torch.backends.cudnn.benchmark is True  # untouched without deterministic=True


def test_deterministic_asks_torch_for_deterministic_kernels(fake_libs, monkeypatch):
    calls, torch = fake_libs
    lab.seed_everything(3, deterministic=True)
    assert torch.backends.cudnn.deterministic is True and torch.backends.cudnn.benchmark is False
    assert calls["deterministic"] == (True, True)
    import os

    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_missing_libraries_are_skipped(monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)  # import fails
    monkeypatch.setattr(seeding, "_optional", lambda name: None)
    assert lab.seed_everything(1) == {"random": True}


@pytest.mark.parametrize("bad", ["1", 1.0, True, -1, 2**32])
def test_bad_seed_raises_before_anything_is_set(bad, fake_libs):
    calls, _ = fake_libs
    with pytest.raises(ValueError, match="seed"):
        lab.seed_everything(bad)
    assert calls == {} and seeding._last_seed is None


def test_seed_everything_after_init_records_the_seed_on_the_run(fake_libs):
    server = FakeServer()
    run = Run(server, {"project": "p", "name": "r", "platform": "local", "config": {}},
              flush_interval=0.05, capture_exceptions=False, system_metrics=False)
    lab.seed_everything(99)
    assert wait_until(lambda: any(c[2] == {"seed": 99} for c in server.of("update")))
    run.finish()


def test_init_never_sets_a_seed(monkeypatch):
    """lab.init() only records; the global random state is not touched."""
    import lab as lab_mod

    random.seed(5)
    expected = random.random()
    random.seed(5)
    monkeypatch.setattr(lab_mod, "Transport", lambda url, key: FakeServer())
    run = lab_mod.init("p", "r", seed=123, api_url="https://x.test", api_key="k", platform="local",
                       capture_env=False, system_metrics=False, capture_exceptions=False)
    assert random.random() == expected
    run.finish()
