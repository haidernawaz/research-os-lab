import subprocess
import types

import pytest

from lab import environment
from lab.environment import detect_gpu, detect_platform


@pytest.mark.parametrize(
    "env,modules,expected",
    [
        ({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, {}, "kaggle"),
        ({"KAGGLE_URL_BASE": "https://www.kaggle.com"}, {}, "kaggle"),
        ({"COLAB_RELEASE_TAG": "release-colab_20261201"}, {}, "colab"),
        ({"COLAB_GPU": ""}, {}, "colab"),
        ({}, {"google.colab": object()}, "colab"),
        ({}, {}, "local"),
    ],
)
def test_detect_platform(env, modules, expected):
    assert detect_platform(env=env, modules=modules) == expected


def fake_smi(monkeypatch, stdout, returncode=0):
    monkeypatch.setattr(environment.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        environment.subprocess,
        "run",
        lambda *a, **k: types.SimpleNamespace(stdout=stdout, returncode=returncode),
    )


def test_gpu_from_nvidia_smi(monkeypatch):
    fake_smi(monkeypatch, "Tesla T4\n")
    assert detect_gpu(modules={}) == "Tesla T4"


def test_two_identical_gpus_are_counted(monkeypatch):
    fake_smi(monkeypatch, "Tesla T4\nTesla T4\n")
    assert detect_gpu(modules={}) == "Tesla T4 x2"


def fake_torch(initialized=True, available=True, name="NVIDIA A100-SXM4-40GB", count=1):
    cuda = types.SimpleNamespace(
        is_initialized=lambda: initialized,
        is_available=lambda: available,
        device_count=lambda: count,
        get_device_name=lambda i: name,
    )
    return types.SimpleNamespace(cuda=cuda)


def test_falls_back_to_torch_when_cuda_is_already_initialised(monkeypatch):
    monkeypatch.setattr(environment.shutil, "which", lambda _: None)
    assert detect_gpu(modules={"torch": fake_torch()}) == "NVIDIA A100-SXM4-40GB"


def test_does_not_initialise_cuda_itself(monkeypatch):
    monkeypatch.setattr(environment.shutil, "which", lambda _: None)
    torch = fake_torch(initialized=False)
    torch.cuda.get_device_name = lambda i: pytest.fail("must not touch CUDA")
    assert detect_gpu(modules={"torch": torch}) is None


def test_none_when_no_gpu_anywhere(monkeypatch):
    monkeypatch.setattr(environment.shutil, "which", lambda _: None)
    assert detect_gpu(modules={}) is None


def test_never_raises_on_nvidia_smi_trouble(monkeypatch):
    monkeypatch.setattr(environment.shutil, "which", lambda _: "/usr/bin/nvidia-smi")

    def boom(*a, **k):
        raise subprocess.TimeoutExpired("nvidia-smi", 5)

    monkeypatch.setattr(environment.subprocess, "run", boom)
    assert detect_gpu(modules={}) is None


def test_nvidia_smi_failure_exit_code(monkeypatch):
    fake_smi(monkeypatch, "NVIDIA-SMI has failed", returncode=9)
    assert detect_gpu(modules={}) is None


# ------------------------------------------------------------------ 0.3.0: env + system metrics

import subprocess as _subprocess
from types import SimpleNamespace

from lab import environment as envmod


def test_collect_env_never_raises_and_leaves_out_failing_probes(monkeypatch):
    def boom(*a, **k):
        raise OSError("nope")

    monkeypatch.setattr(envmod, "_package_versions", boom)
    monkeypatch.setattr(envmod, "_git_info", boom)
    monkeypatch.setattr(envmod, "_nvidia_driver", boom)
    env = envmod.collect_env(None, "0.3.0", modules={})
    assert env["lab"] == "0.3.0" and env["python"]
    for key in ("packages", "git", "nvidia_driver", "gpu", "torch_cuda"):
        assert key not in env


def test_collect_env_reads_torch_cuda_only_from_an_imported_torch():
    torch = SimpleNamespace(version=SimpleNamespace(cuda="12.4"))
    assert envmod.collect_env("T4", "0.3.0", modules={"torch": torch})["torch_cuda"] == "12.4"
    assert "torch_cuda" not in envmod.collect_env("T4", "0.3.0", modules={})


def test_git_info_outside_a_repo_is_none(tmp_path):
    assert envmod._git_info(cwd=str(tmp_path)) is None


def fake_smi(monkeypatch, stdout, returncode=0):
    monkeypatch.setattr(envmod.shutil, "which", lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(stdout=stdout, returncode=returncode)

    monkeypatch.setattr(envmod.subprocess, "run", run)
    return calls


def test_sampler_parses_nvidia_smi_for_each_gpu(monkeypatch):
    fake_smi(monkeypatch, "97, 10240, 15360, 71, 65.5\n3, 512, 15360, 40, [N/A]\n")
    out = envmod.SystemSampler()._gpu()
    assert out["sys/gpu0/util_pct"] == 97 and out["sys/gpu0/mem_used_mb"] == 10240
    assert out["sys/gpu0/mem_pct"] == 66.7 and out["sys/gpu0/temp_c"] == 71 and out["sys/gpu0/power_w"] == 65.5
    assert out["sys/gpu1/util_pct"] == 3 and "sys/gpu1/power_w" not in out


def test_sampler_turns_nvidia_smi_off_after_repeated_failures(monkeypatch):
    calls = fake_smi(monkeypatch, "", returncode=9)
    s = envmod.SystemSampler()
    for _ in range(5):
        assert s._gpu() == {}
    assert len(calls) == envmod.GPU_FAILURES_BEFORE_OFF


def test_sampler_timeout_counts_as_a_failure(monkeypatch):
    fake_smi(monkeypatch, "")

    def slow(cmd, **kw):
        raise _subprocess.TimeoutExpired(cmd, 5)

    monkeypatch.setattr(envmod.subprocess, "run", slow)
    assert envmod.SystemSampler().sample() is not None  # never raises


def test_sampler_cpu_and_memory_from_proc(monkeypatch):
    times = iter([(100, 1000), (150, 1100)])
    monkeypatch.setattr(envmod, "_cpu_times", lambda: next(times))
    monkeypatch.setattr(envmod, "_meminfo", lambda: {"MemTotal": 4 * 1024 * 1024, "MemAvailable": 1024 * 1024})
    monkeypatch.setattr(envmod, "_rss_mb", lambda: 512.0)
    monkeypatch.setattr(envmod.shutil, "which", lambda name: None)
    s = envmod.SystemSampler()
    assert s.sample() == {"sys/cpu_pct": 50.0, "sys/ram_used_mb": 3072.0, "sys/ram_pct": 75.0, "sys/proc_rss_mb": 512.0}


def test_sampler_without_proc_or_gpu_is_empty(monkeypatch):
    monkeypatch.setattr(envmod, "_cpu_times", lambda: None)
    monkeypatch.setattr(envmod, "_meminfo", lambda: None)
    monkeypatch.setattr(envmod, "_rss_mb", lambda: None)
    monkeypatch.setattr(envmod.shutil, "which", lambda name: None)
    assert envmod.SystemSampler().sample() == {}
