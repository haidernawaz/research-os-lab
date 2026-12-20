import sys

import pytest

from lab import hooks


class DummyRun:
    def __init__(self, fail=False):
        self.errors = []
        self.fail = fail

    def error(self, text):
        if self.fail:
            raise RuntimeError("reporting broke")
        self.errors.append(text)


@pytest.fixture(autouse=True)
def clean_hooks():
    yield
    for run in list(hooks._runs):
        hooks.unregister(run)


def exc_info(exc):
    try:
        raise exc
    except BaseException:
        return sys.exc_info()


# ---------------------------------------------------------------- scripts


@pytest.fixture
def no_ipython(monkeypatch):
    monkeypatch.setattr(hooks, "_get_ipython", lambda: None)


def test_script_hook_reports_and_chains_previous(no_ipython, monkeypatch):
    seen = []
    monkeypatch.setattr(sys, "excepthook", lambda *a: seen.append(a[0]))
    previous = sys.excepthook
    run = DummyRun()
    hooks.register(run)
    assert hooks.mode() == "sys" and sys.excepthook is not previous

    sys.excepthook(*exc_info(ValueError("bad lr")))
    assert "ValueError: bad lr" in run.errors[0]
    assert "Traceback (most recent call last)" in run.errors[0]
    assert seen == [ValueError]  # the normal handler still ran

    hooks.unregister(run)
    assert sys.excepthook is previous and hooks.mode() is None


def test_script_keyboard_interrupt(no_ipython, monkeypatch):
    monkeypatch.setattr(sys, "excepthook", lambda *a: None)
    run = DummyRun()
    hooks.register(run)
    sys.excepthook(*exc_info(KeyboardInterrupt()))
    assert run.errors == ["Interrupted by user"]


def test_report_never_raises_even_if_a_run_does(no_ipython, monkeypatch):
    seen = []
    monkeypatch.setattr(sys, "excepthook", lambda *a: seen.append(a[0]))
    bad, good = DummyRun(fail=True), DummyRun()
    hooks.register(bad)
    hooks.register(good)
    sys.excepthook(*exc_info(RuntimeError("x")))
    assert good.errors and seen == [RuntimeError]


def test_hook_stays_until_last_run_unregisters(no_ipython, monkeypatch):
    monkeypatch.setattr(sys, "excepthook", lambda *a: None)
    a, b = DummyRun(), DummyRun()
    hooks.register(a)
    hooks.register(b)
    hooks.unregister(a)
    assert hooks.mode() == "sys"
    hooks.unregister(b)
    assert hooks.mode() is None


# ---------------------------------------------------------------- notebooks


@pytest.fixture
def shell():
    from IPython.core.interactiveshell import InteractiveShell

    sh = InteractiveShell.instance()
    yield sh
    sh.set_custom_exc((), None)


def test_ipython_cell_exception_is_reported_and_traceback_still_shown(shell, capsys):
    run = DummyRun()
    hooks.register(run)
    assert hooks.mode() == "ipython"

    result = shell.run_cell("def train():\n    return 1 / 0\ntrain()")
    assert isinstance(result.error_in_exec, ZeroDivisionError)
    assert "ZeroDivisionError" in run.errors[0]
    assert "train()" in run.errors[0]
    out = capsys.readouterr()
    assert "ZeroDivisionError" in out.out + out.err  # IPython's normal traceback


def test_ipython_keyboard_interrupt(shell):
    run = DummyRun()
    hooks.register(run)
    shell.run_cell("raise KeyboardInterrupt")
    assert run.errors == ["Interrupted by user"]


def test_ipython_handler_keeps_working_if_reporting_fails(shell, capsys):
    hooks.register(DummyRun(fail=True))
    shell.run_cell("raise ValueError('boom')")
    out = capsys.readouterr()
    assert "Custom TB Handler failed" not in out.out + out.err
    assert "ValueError" in out.out + out.err
    assert shell.custom_exceptions == (BaseException,)


def test_ipython_previous_handler_restored(shell):
    original = (shell.custom_exceptions, shell.CustomTB)
    run = DummyRun()
    hooks.register(run)
    hooks.unregister(run)
    assert (shell.custom_exceptions, shell.CustomTB) == original
    shell.run_cell("raise ValueError('after')")
    assert run.errors == []


# ------------------------------------------- the real Run.error() unregisters


class UnregisteringRun(DummyRun):
    """Like lab.Run: error() finishes the run, which unregisters it from the hooks."""

    def error(self, text):
        super().error(text)
        hooks.unregister(self)


def test_script_previous_hook_still_runs_when_error_unregisters_the_run(no_ipython, monkeypatch):
    seen = []
    monkeypatch.setattr(sys, "excepthook", lambda *a: seen.append(a[0]))
    previous = sys.excepthook
    run = UnregisteringRun()
    hooks.register(run)
    installed = sys.excepthook

    installed(*exc_info(ValueError("bad lr")))
    assert "ValueError: bad lr" in run.errors[0]
    assert seen == [ValueError], "the previous excepthook (Rich, a debugger...) must still be called"
    assert sys.excepthook is previous and hooks.mode() is None


def test_ipython_previous_custom_handler_still_runs_when_error_unregisters_the_run(shell, capsys):
    calls = []

    def theirs(sh, etype, value, tb, tb_offset=None):
        calls.append((etype, tb_offset))
        return ["their traceback"]

    shell.set_custom_exc((ValueError,), theirs)
    original = (shell.custom_exceptions, shell.CustomTB)
    run = UnregisteringRun()
    hooks.register(run)

    shell.run_cell("raise ValueError('boom')")
    assert "ValueError: boom" in run.errors[0]
    assert [c[0] for c in calls] == [ValueError], "the notebook's own handler must still be called"
    # Review claim "CustomTB is called with the wrong signature": not reproduced. IPython stores
    # CustomTB as a bound method (types.MethodType), so (etype, value, tb, tb_offset) is right;
    # a wrong call would make IPython print "Custom TB Handler failed".
    out = capsys.readouterr()
    assert "Custom TB Handler failed" not in out.out + out.err
    assert (shell.custom_exceptions, shell.CustomTB) == original
