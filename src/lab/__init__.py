"""lab: send experiment metrics to a Research OS server from Colab, Kaggle or local scripts.

    import lab
    run = lab.init(project="MDocAgent", name="papertab-t4-run1", config={"lr": 1e-4})
    run.log({"loss": 0.42, "acc": 0.81}, step=epoch)
    run.summary(test_acc=91.2)
    run.finish()

The SDK never crashes or slows down training: network problems only produce warnings.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

__version__ = "0.3.1"

from lab.config import ConfigError, resolve  # noqa: E402
from lab import seeding  # noqa: E402
from lab.environment import collect_env, detect_gpu, detect_platform  # noqa: E402
from lab.run import Run  # noqa: E402
from lab.seeding import seed_everything  # noqa: E402
from lab.transport import Transport  # noqa: E402

__all__ = ["init", "seed_everything", "Run", "ConfigError", "__version__"]

MAX_RECORDED_SEED = 2**53 - 1  # JSON numbers are exact up to here

_PLATFORMS = ("colab", "kaggle", "local")


def _text(name: str, value: Any, max_len: int, required: bool = True) -> Optional[str]:
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"lab.init(): {name} must be a non-empty string")
    value = value.strip()
    if len(value) > max_len:
        raise ValueError(f"lab.init(): {name} must be at most {max_len} characters")
    return value


def init(
    project: str,
    name: str,
    config: Optional[Dict[str, Any]] = None,
    *,
    notes: Optional[str] = None,
    platform: Optional[str] = None,
    gpu: Optional[str] = None,
    paper_title: Optional[str] = None,
    paper_url: Optional[str] = None,
    project_description: Optional[str] = None,
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    capture_exceptions: bool = True,
    notify: bool = True,
    group: Optional[str] = None,
    seed: Optional[int] = None,
    capture_env: bool = True,
    system_metrics: bool = True,
) -> Run:
    """Start a tracked run and return it.

    Raises ConfigError (missing LAB_API_URL / LAB_API_KEY) or ValueError (bad
    arguments) right away, before training starts. After that, nothing raises:
    if the server is down the run goes offline and keeps retrying in the background.

    capture_exceptions=False: do not mark the run as failed when a notebook cell
    (or the script) raises, e.g. while debugging interactively.

    notify=False: no alert emails for this run (FINISHED, ERROR, DEAD, REVIVED).
    The run is tracked as usual and the dashboard lists its alerts as muted.

    group="lr-sweep": put runs of one sweep or ablation together (filter and
    compare them in the dashboard).

    seed=42: record the seed your code uses. The SDK never sets a seed itself;
    use lab.seed_everything(42) for that (it records the seed too, so seed= is
    then not needed).

    capture_env=False: do not record Python/package versions, GPU driver and git
    commit. system_metrics=False: no sys/ GPU, CPU and RAM metrics (sampled every
    60 s with the heartbeat).
    """
    cfg = resolve(api_url, api_key)
    project = _text("project", project, 200)  # type: ignore[assignment]
    name = _text("name", name, 200)  # type: ignore[assignment]
    if config is not None and not isinstance(config, dict):
        raise ValueError("lab.init(): config must be a dict")
    if platform is not None and platform not in _PLATFORMS:
        raise ValueError(f"lab.init(): platform must be one of {_PLATFORMS}")
    for flag_name, flag in (("notify", notify), ("capture_env", capture_env), ("system_metrics", system_metrics)):
        if not isinstance(flag, bool):
            raise ValueError(f"lab.init(): {flag_name} must be True or False")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int) or abs(seed) > MAX_RECORDED_SEED:
            raise ValueError(f"lab.init(): seed must be an int between -{MAX_RECORDED_SEED} and {MAX_RECORDED_SEED}")
    elif seeding._last_seed is not None:
        seed = seeding._last_seed  # set with lab.seed_everything() before init()

    payload: Dict[str, Any] = {
        "project": project,
        "name": name,
        "platform": platform or detect_platform(),
        "config": config or {},
        "notify": notify,
    }
    detected_gpu = gpu if gpu is not None else detect_gpu()
    for key, value, limit in [
        ("gpu", detected_gpu, 100),
        ("notes", notes, 10_000),
        ("paper_title", paper_title, 500),
        ("paper_url", paper_url, 2000),
        ("project_description", project_description, 5000),
        ("group", group, 200),
    ]:
        if value is not None:
            payload[key] = _text(key, value, limit, required=False)
    if seed is not None:
        payload["seed"] = seed
    if capture_env:
        payload["env"] = collect_env(detected_gpu, __version__)

    return Run(
        Transport(cfg.api_url, cfg.api_key),
        payload,
        capture_exceptions=capture_exceptions,
        system_metrics=system_metrics,
    )
