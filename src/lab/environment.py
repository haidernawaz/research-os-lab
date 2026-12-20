"""Detect where we run (colab / kaggle / local), the GPU, the run environment and system metrics."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from collections import Counter
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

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


# ---------------------------------------------------------------------------
# Run environment (sent once with start)
# ---------------------------------------------------------------------------

# Installed versions are read from package metadata: nothing is imported.
KNOWN_PACKAGES = (
    "torch", "torchvision", "torchaudio", "numpy", "scipy", "pandas", "scikit-learn",
    "transformers", "datasets", "accelerate", "peft", "tokenizers", "sentence-transformers",
    "timm", "diffusers", "lightning", "pytorch-lightning", "bitsandbytes", "xformers",
    "flash-attn", "deepspeed", "jax", "jaxlib", "flax", "tensorflow", "keras", "research-os-lab",
)
GIT_TIMEOUT_S = 2


def _package_versions() -> Dict[str, str]:
    from importlib import metadata

    out: Dict[str, str] = {}
    for name in KNOWN_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except Exception:
            pass
    return out


def _nvidia_driver() -> Optional[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    out = subprocess.run(
        [exe, "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT_S, check=False,
    )
    lines = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    return lines[0] if out.returncode == 0 and lines else None


def _git(*args: str, cwd: Optional[str] = None) -> Optional[str]:
    exe = shutil.which("git")
    if not exe:
        return None
    out = subprocess.run([exe, *args], capture_output=True, text=True, timeout=GIT_TIMEOUT_S, cwd=cwd, check=False)
    return out.stdout.strip() if out.returncode == 0 else None


def _git_info(cwd: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Commit, branch and whether there are uncommitted changes. No remote URL (may be private)."""
    commit = _git("rev-parse", "HEAD", cwd=cwd)
    if not commit:
        return None
    info: Dict[str, Any] = {"commit": commit}
    branch = _git("rev-parse", "--abbrev-ref", "HEAD", cwd=cwd)
    if branch:
        info["branch"] = branch
    status = _git("status", "--porcelain", "--untracked-files=no", cwd=cwd)
    if status is not None:
        info["dirty"] = status != ""
    return info


def _ram_total_gb() -> Optional[float]:
    mem = _meminfo()
    return round(mem["MemTotal"] / 1024 / 1024, 1) if mem and "MemTotal" in mem else None


def collect_env(
    gpu: Optional[str],
    lab_version: str,
    modules: Optional[Mapping[str, Any]] = None,
    cwd: Optional[str] = None,
) -> Dict[str, Any]:
    """Where the run runs. Each part is best effort: a failing probe is left out. Never raises."""
    modules = sys.modules if modules is None else modules
    env: Dict[str, Any] = {"lab": lab_version}
    probes: List[Tuple[str, Callable[[], Any]]] = [
        ("python", platform.python_version),
        ("os", lambda: platform.platform(terse=True)),
        ("cpu_count", os.cpu_count),
        ("ram_gb", _ram_total_gb),
        ("gpu", lambda: gpu),
        ("nvidia_driver", _nvidia_driver),
        # Only from an already imported torch: never import it (slow) or touch CUDA.
        ("torch_cuda", lambda: getattr(getattr(modules.get("torch"), "version", None), "cuda", None)),
        ("packages", _package_versions),
        ("git", lambda: _git_info(cwd)),
    ]
    for key, probe in probes:
        try:
            value = probe()
        except Exception:
            value = None
        if value not in (None, {}, ""):
            env[key] = value
    return env


# ---------------------------------------------------------------------------
# System metrics (sampled by the heartbeat thread, logged as sys/...)
# ---------------------------------------------------------------------------

GPU_QUERY = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
GPU_FAILURES_BEFORE_OFF = 3


def _meminfo() -> Optional[Dict[str, int]]:
    """/proc/meminfo in kB (Linux: Colab, Kaggle). None elsewhere."""
    try:
        with open("/proc/meminfo") as f:
            out = {}
            for line in f:
                name, _, rest = line.partition(":")
                parts = rest.split()
                if parts and parts[0].isdigit():
                    out[name] = int(parts[0])
            return out
    except OSError:
        return None


def _cpu_times() -> Optional[Tuple[int, int]]:
    """(busy, total) jiffies from /proc/stat. None elsewhere."""
    try:
        with open("/proc/stat") as f:
            fields = [int(x) for x in f.readline().split()[1:]]
    except (OSError, ValueError):
        return None
    if len(fields) < 4:
        return None
    idle = fields[3] + (fields[4] if len(fields) > 4 else 0)  # idle + iowait
    total = sum(fields[:8])
    return total - idle, total


def _rss_mb() -> Optional[float]:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _num(text: str) -> Optional[float]:
    try:
        v = float(text.strip())
    except ValueError:  # "[N/A]", "[Not Supported]"
        return None
    return v


class SystemSampler:
    """GPU (nvidia-smi), CPU, RAM and process memory as sys/... metrics.

    No extra dependency: nvidia-smi and /proc only. A probe that is not there
    gives nothing; nvidia-smi is switched off after a few failures in a row.
    sample() never raises.
    """

    def __init__(self) -> None:
        self._smi = shutil.which("nvidia-smi")
        self._gpu_failures = 0
        self._prev_cpu = _cpu_times()

    def sample(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for part in (self._gpu, self._cpu, self._memory):
            try:
                out.update(part())
            except Exception:
                pass
        return out

    def _gpu(self) -> Dict[str, float]:
        if not self._smi:
            return {}
        try:
            res = subprocess.run(
                [self._smi, f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT_S, check=False,
            )
            lines = [line for line in res.stdout.splitlines() if line.strip()]
            if res.returncode != 0 or not lines:
                raise RuntimeError("nvidia-smi failed")
        except Exception:
            self._gpu_failures += 1
            if self._gpu_failures >= GPU_FAILURES_BEFORE_OFF:
                self._smi = None
            return {}
        self._gpu_failures = 0
        out: Dict[str, float] = {}
        for i, line in enumerate(lines):
            util, used, total, temp, power = (_num(x) for x in (line.split(",") + [""] * 5)[:5])
            p = f"sys/gpu{i}/"
            if util is not None:
                out[p + "util_pct"] = util
            if used is not None:
                out[p + "mem_used_mb"] = used
                if total:
                    out[p + "mem_pct"] = round(100 * used / total, 1)
            if temp is not None:
                out[p + "temp_c"] = temp
            if power is not None:
                out[p + "power_w"] = power
        return out

    def _cpu(self) -> Dict[str, float]:
        now = _cpu_times()
        prev, self._prev_cpu = self._prev_cpu, now
        if not now or not prev or now[1] <= prev[1]:
            return {}
        return {"sys/cpu_pct": round(100 * (now[0] - prev[0]) / (now[1] - prev[1]), 1)}

    def _memory(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        mem = _meminfo()
        if mem and "MemTotal" in mem and "MemAvailable" in mem:
            used_kb = mem["MemTotal"] - mem["MemAvailable"]
            out["sys/ram_used_mb"] = round(used_kb / 1024, 1)
            out["sys/ram_pct"] = round(100 * used_kb / mem["MemTotal"], 1)
        rss = _rss_mb()
        if rss is not None:
            out["sys/proc_rss_mb"] = round(rss, 1)
        return out
