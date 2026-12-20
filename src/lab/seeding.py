"""lab.seed_everything(): set seeds, but only when the user asks.

lab.init() never sets a seed. Paper code usually sets its own seed (often in a
specific order, or per worker), and the SDK must not interfere with training.
init(seed=...) only records the seed the code used. seed_everything() is an
opt-in helper that sets them and records the seed on the run.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import random
import sys
from typing import Any, Dict, Optional

MAX_SEED = 2**32 - 1  # numpy's limit

# The seed last set with seed_everything() in this process. lab.init() records
# it when no seed= is given (seed_everything() was called before init()).
_last_seed: Optional[int] = None


def _optional(name: str) -> Optional[Any]:
    """The module if it is installed (imported now if needed), else None."""
    if name in sys.modules:
        return sys.modules[name]
    try:
        if importlib.util.find_spec(name) is None:
            return None
        return importlib.import_module(name)
    except Exception:
        return None


def check_seed(seed: Any, where: str) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"{where}: seed must be an int")
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"{where}: seed must be between 0 and {MAX_SEED}")
    return seed


def seed_everything(seed: int, *, deterministic: bool = False) -> Dict[str, bool]:
    """Seed Python's random, numpy and torch (all GPUs) with `seed`, and record it.

    deterministic=True also asks torch for deterministic kernels (slower;
    cudnn.benchmark off). Returns which libraries were seeded. Raises ValueError
    for a bad seed, before anything is set.
    """
    global _last_seed
    seed = check_seed(seed, "lab.seed_everything()")
    seeded: Dict[str, bool] = {}

    # Only affects processes started from now on (e.g. DataLoader workers with spawn).
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    seeded["random"] = True

    np = _optional("numpy")
    if np is not None:
        np.random.seed(seed)
        seeded["numpy"] = True

    torch = _optional("torch")
    if torch is not None:
        torch.manual_seed(seed)  # all devices; CUDA is seeded lazily, not initialised here
        seeded["torch"] = True
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)

    tf = sys.modules.get("tensorflow")  # only if the user already uses it
    if tf is not None:
        try:
            tf.random.set_seed(seed)
            seeded["tensorflow"] = True
        except Exception:
            pass

    _last_seed = seed
    from lab.run import record_seed_on_active_runs

    record_seed_on_active_runs(seed)
    return seeded
