import sys
import types

import pytest


ACCESS_OFF = "<notebook access off>"


class SecretNotFoundError(Exception):
    pass


class NotebookAccessError(Exception):
    pass


@pytest.fixture
def fake_colab(monkeypatch):
    """Install a fake google.colab.userdata. Returns the dict of secrets; set a
    secret to ACCESS_OFF to simulate its 'Notebook access' toggle being off."""
    secrets = {}

    def get(name):
        if name not in secrets:
            raise SecretNotFoundError(name)
        if secrets[name] == ACCESS_OFF:
            raise NotebookAccessError(name)
        return secrets[name]

    userdata = types.SimpleNamespace(get=get)
    colab = types.ModuleType("google.colab")
    colab.userdata = userdata
    google = types.ModuleType("google")
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    return secrets


@pytest.fixture
def fake_kaggle(monkeypatch):
    """Install a fake kaggle_secrets. Returns the dict of attached secrets."""
    secrets = {}

    class BackendError(Exception):
        pass

    class UserSecretsClient:
        def get_secret(self, name):
            if name not in secrets:
                raise BackendError(f"Unexpected response from the service: {name}")
            return secrets[name]

    mod = types.ModuleType("kaggle_secrets")
    mod.UserSecretsClient = UserSecretsClient
    monkeypatch.setitem(sys.modules, "kaggle_secrets", mod)
    return secrets


@pytest.fixture
def no_platform_secrets(monkeypatch):
    """Make sure real google.colab / kaggle_secrets (if any) are not importable."""
    monkeypatch.setitem(sys.modules, "google.colab", None)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", None)
