"""Detect where we run (colab / kaggle / local) and which GPU is present."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections import Counter
from typing import Any, Mapping, Optional

NVIDIA_SMI_TIMEOUT_S = 5


def detect_platform(env: Optional[Mapping[str, str]] = None, modules: Optional[Mapping[str, Any]] = None) -> str:
    env = os.environ if env is None else env
    modules = sys.modules if modules is None else modules
    if env.get("KAGGLE_KERNEL_RUN_TYPE") or env.get("KAGGLE_URL_BASE"):
        return "kaggle"
    if "google.colab" in modules or env.get("COLAB_RELEASE_TAG") or env.get("COLAB_GPU") is not None:
        return "colab"
    return "local"


def _gpu_from_nvidia_smi() -> Optional[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    out = subprocess.run(
        [exe, "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=NVIDIA_SMI_TIMEOUT_S,
        check=False,
    )
    names = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    if out.returncode != 0 or not names:
        return None
    # Kaggle's "T4 x2" shows two identical lines: report "Tesla T4 x2".
    parts = [name if n == 1 else f"{name} x{n}" for name, n in Counter(names).items()]
    return ", ".join(parts)


def _gpu_from_torch(modules: Mapping[str, Any]) -> Optional[str]:
    # Never import torch ourselves (slow), and never be the one to initialise
    # CUDA (that can break fork-based DataLoader workers). Only ask torch when the
    # user's code already has CUDA running.
    torch = modules.get("torch")
    if torch is None:
        return None
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_initialized() or not cuda.is_available():
        return None
    count = cuda.device_count()
    name = cuda.get_device_name(0)
    return name if count <= 1 else f"{name} x{count}"


def detect_gpu(modules: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """GPU name from nvidia-smi, else from an already-initialised torch, else None. Never raises."""
    modules = sys.modules if modules is None else modules
    for probe in (_gpu_from_nvidia_smi, lambda: _gpu_from_torch(modules)):
        try:
            name = probe()
        except Exception:
            name = None
        if name:
            return name[:100]
    return None
