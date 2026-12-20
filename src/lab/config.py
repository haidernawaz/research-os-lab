"""Find LAB_API_URL and LAB_API_KEY.

Order, per variable: function argument -> environment variable -> Colab Secrets
-> Kaggle Secrets. The first non-empty value wins.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, List, Mapping, Optional, Tuple

URL_VAR = "LAB_API_URL"
KEY_VAR = "LAB_API_KEY"


class ConfigError(Exception):
    """LAB_API_URL / LAB_API_KEY could not be found or are invalid."""


@dataclass(frozen=True)
class Config:
    api_url: str
    api_key: str
    url_source: str
    key_source: str


def _colab_secret(name: str) -> Tuple[Optional[str], str]:
    """Return (value, note). note explains why nothing was found."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except Exception:
        return None, "not running in Colab"
    try:
        value = userdata.get(name)
    except Exception as err:  # SecretNotFoundError, NotebookAccessError, ...
        kind = type(err).__name__
        if "Access" in kind:
            return None, f"secret '{name}' exists but 'Notebook access' is off (turn it on in the key panel)"
        if "NotFound" in kind:
            return None, f"no secret named '{name}'"
        return None, f"could not read secret '{name}' ({kind})"
    return (value or None), ("empty" if not value else "")


def _kaggle_secret(name: str) -> Tuple[Optional[str], str]:
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
    except Exception:
        return None, "not running on Kaggle"
    try:
        value = UserSecretsClient().get_secret(name)
    except Exception as err:
        return None, (
            f"no secret named '{name}' attached to this notebook "
            f"(Add-ons -> Secrets, and tick it for this notebook) [{type(err).__name__}]"
        )
    return (value or None), ("empty" if not value else "")


SecretReader = Callable[[str], Tuple[Optional[str], str]]


def _find(
    name: str,
    arg: Optional[str],
    arg_label: str,
    env: Mapping[str, str],
    readers: List[Tuple[str, SecretReader]],
) -> Tuple[Optional[str], str, List[str]]:
    tried: List[str] = []
    if arg is not None and str(arg).strip():
        return str(arg).strip(), arg_label, tried
    tried.append(f"lab.init({arg_label}=...): not given")

    value = env.get(name, "").strip()
    if value:
        return value, f"environment variable {name}", tried
    tried.append(f"environment variable {name}: not set")

    for label, reader in readers:
        value, note = reader(name)
        if value and value.strip():
            return value.strip(), label, tried
        tried.append(f"{label}: {note or 'not found'}")
    return None, "", tried


def resolve(
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
    readers: Optional[List[Tuple[str, SecretReader]]] = None,
) -> Config:
    """Resolve the server URL and API key, or raise ConfigError with a clear message."""
    env = os.environ if env is None else env
    readers = [("Colab Secrets", _colab_secret), ("Kaggle Secrets", _kaggle_secret)] if readers is None else readers

    url, url_source, url_tried = _find(URL_VAR, api_url, "api_url", env, readers)
    key, key_source, key_tried = _find(KEY_VAR, api_key, "api_key", env, readers)

    problems: List[str] = []
    if url is None:
        problems.append(f"{URL_VAR} was not found. Looked in:\n  - " + "\n  - ".join(url_tried))
    elif not url.startswith(("http://", "https://")):
        problems.append(f"{URL_VAR} must start with http:// or https:// (from {url_source}).")
    if key is None:
        problems.append(f"{KEY_VAR} was not found. Looked in:\n  - " + "\n  - ".join(key_tried))

    if problems:
        raise ConfigError(
            "lab could not start.\n\n"
            + "\n\n".join(problems)
            + "\n\nSet them as Colab Secrets (key icon in the left sidebar), Kaggle Secrets "
            "(Add-ons -> Secrets), environment variables, or pass api_url=/api_key= to lab.init()."
        )
    assert url is not None and key is not None
    return Config(api_url=normalize_url(url), api_key=key, url_source=url_source, key_source=key_source)


def normalize_url(url: str) -> str:
    """https://your-app.vercel.app/ and https://your-app.vercel.app/api both become https://your-app.vercel.app."""
    url = url.strip().rstrip("/")
    if url.endswith("/api"):
        url = url[: -len("/api")]
    return url
