"""lab: send experiment metrics to a Research OS server from Colab, Kaggle or local scripts.

    import lab
    run = lab.init(project="MDocAgent", name="papertab-t4-run1", config={"lr": 1e-4})
    run.log({"loss": 0.42, "acc": 0.81}, step=epoch)
    run.finish()

The SDK never crashes or slows down training: network problems only produce warnings.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

__version__ = "0.2.0"

from lab.config import ConfigError, resolve  # noqa: E402
from lab.environment import detect_gpu, detect_platform  # noqa: E402
from lab.run import Run  # noqa: E402
from lab.transport import Transport  # noqa: E402

__all__ = ["init", "Run", "ConfigError", "__version__"]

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
) -> Run:
    """Start a tracked run and return it.

    Raises ConfigError (missing LAB_API_URL / LAB_API_KEY) or ValueError (bad
    arguments) right away, before training starts. After that, nothing raises:
    if the server is down the run goes offline and keeps retrying in the background.

    capture_exceptions=False: do not mark the run as failed when a notebook cell
    (or the script) raises, e.g. while debugging interactively.

    notify=False: no alert emails for this run (FINISHED, ERROR, DEAD, REVIVED).
    The run is tracked as usual and the dashboard lists its alerts as muted.
    """
    cfg = resolve(api_url, api_key)
    project = _text("project", project, 200)  # type: ignore[assignment]
    name = _text("name", name, 200)  # type: ignore[assignment]
    if config is not None and not isinstance(config, dict):
        raise ValueError("lab.init(): config must be a dict")
    if platform is not None and platform not in _PLATFORMS:
        raise ValueError(f"lab.init(): platform must be one of {_PLATFORMS}")
    if not isinstance(notify, bool):
        raise ValueError("lab.init(): notify must be True or False")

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
    ]:
        if value is not None:
            payload[key] = _text(key, value, limit, required=False)

    return Run(Transport(cfg.api_url, cfg.api_key), payload, capture_exceptions=capture_exceptions)
