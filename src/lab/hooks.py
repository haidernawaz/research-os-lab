"""Report uncaught exceptions to active runs.

Notebooks (Colab, Kaggle, Jupyter) never call sys.excepthook, so there we use
IPython's set_custom_exc. Plain scripts use sys.excepthook. Either way the
normal traceback is still shown, and the previous hook is restored once no run
needs it.
"""

from __future__ import annotations

import sys
import threading
import traceback
from typing import Any, List, Optional, Tuple

INTERRUPTED = "Interrupted by user"

_lock = threading.Lock()
_runs: List[Any] = []
_mode: Optional[str] = None  # "ipython" | "sys" | None
_prev_sys_hook: Any = None
_prev_ipython: Optional[Tuple[Any, Any, Any]] = None  # (shell, custom_exceptions, CustomTB)


def format_exception(etype: Any, evalue: Any, tb: Any) -> str:
    if etype is not None and issubclass(etype, KeyboardInterrupt):
        return INTERRUPTED
    return "".join(traceback.format_exception(etype, evalue, tb))


def report(etype: Any, evalue: Any, tb: Any) -> None:
    """Send the exception to every registered run. Never raises."""
    with _lock:
        runs = list(_runs)
    if not runs:
        return
    try:
        text = format_exception(etype, evalue, tb)
    except Exception:
        text = f"{getattr(etype, '__name__', etype)}: {evalue}"
    for run in runs:
        try:
            run.error(text)
        except Exception:
            pass


def _get_ipython() -> Any:
    # Only look for IPython if it is already loaded: importing it in a plain
    # script is slow and pointless.
    if "IPython" not in sys.modules:
        return None
    try:
        from IPython import get_ipython

        return get_ipython()
    except Exception:
        return None


def _ipython_handler(shell: Any, etype: Any, evalue: Any, tb: Any, tb_offset: Any = None) -> Any:
    # Read the previous handler BEFORE reporting: report() -> run.error() unregisters
    # the run, and the last unregister resets _prev_ipython to None.
    prev = _prev_ipython
    try:
        report(etype, evalue, tb)
    except Exception:
        pass
    if prev is not None and prev[1] and issubclass(etype, prev[1]) and prev[2] is not None:
        prev[2](etype, evalue, tb, tb_offset)
    else:
        shell.showtraceback((etype, evalue, tb), tb_offset=tb_offset)


def _sys_hook(etype: Any, evalue: Any, tb: Any) -> None:
    prev = _prev_sys_hook  # before report(): the last unregister clears it
    try:
        report(etype, evalue, tb)
    finally:
        (prev or sys.__excepthook__)(etype, evalue, tb)


def _install() -> None:
    global _mode, _prev_sys_hook, _prev_ipython
    shell = _get_ipython()
    if shell is not None and hasattr(shell, "set_custom_exc"):
        _prev_ipython = (shell, getattr(shell, "custom_exceptions", ()), getattr(shell, "CustomTB", None))
        shell.set_custom_exc((BaseException,), _ipython_handler)
        _mode = "ipython"
    else:
        _prev_sys_hook = sys.excepthook
        sys.excepthook = _sys_hook
        _mode = "sys"


def _uninstall() -> None:
    global _mode, _prev_sys_hook, _prev_ipython
    if _mode == "ipython" and _prev_ipython is not None:
        shell, exceptions, custom_tb = _prev_ipython
        shell.custom_exceptions = exceptions
        shell.CustomTB = custom_tb
    elif _mode == "sys" and sys.excepthook is _sys_hook:
        sys.excepthook = _prev_sys_hook or sys.__excepthook__
    _mode, _prev_sys_hook, _prev_ipython = None, None, None


def register(run: Any) -> None:
    try:
        with _lock:
            if run not in _runs:
                _runs.append(run)
            if _mode is None:
                _install()
    except Exception:
        pass


def unregister(run: Any) -> None:
    try:
        with _lock:
            if run in _runs:
                _runs.remove(run)
            if not _runs and _mode is not None:
                _uninstall()
    except Exception:
        pass


def mode() -> Optional[str]:
    return _mode
