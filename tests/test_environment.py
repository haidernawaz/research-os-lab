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
