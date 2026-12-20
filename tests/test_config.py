import pytest

from lab.config import ConfigError, normalize_url, resolve

URL = "https://example.test"


def test_argument_wins_over_everything(fake_colab, fake_kaggle):
    fake_colab.update(LAB_API_URL="https://colab.test", LAB_API_KEY="colab-key")
    fake_kaggle.update(LAB_API_URL="https://kaggle.test", LAB_API_KEY="kaggle-key")
    env = {"LAB_API_URL": "https://env.test", "LAB_API_KEY": "env-key"}
    cfg = resolve("https://arg.test", "arg-key", env=env)
    assert (cfg.api_url, cfg.api_key) == ("https://arg.test", "arg-key")
    assert cfg.url_source == "api_url"


def test_env_beats_colab_and_kaggle(fake_colab, fake_kaggle):
    fake_colab.update(LAB_API_URL="https://colab.test", LAB_API_KEY="colab-key")
    fake_kaggle.update(LAB_API_URL="https://kaggle.test", LAB_API_KEY="kaggle-key")
    cfg = resolve(env={"LAB_API_URL": "https://env.test", "LAB_API_KEY": "env-key"})
    assert (cfg.api_url, cfg.api_key) == ("https://env.test", "env-key")
    assert cfg.key_source == "environment variable LAB_API_KEY"


def test_colab_beats_kaggle(fake_colab, fake_kaggle):
    fake_colab.update(LAB_API_URL="https://colab.test", LAB_API_KEY="colab-key")
    fake_kaggle.update(LAB_API_URL="https://kaggle.test", LAB_API_KEY="kaggle-key")
    cfg = resolve(env={})
    assert (cfg.api_url, cfg.api_key, cfg.url_source) == ("https://colab.test", "colab-key", "Colab Secrets")


def test_kaggle_used_last(fake_kaggle, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "google.colab", None)
    fake_kaggle.update(LAB_API_URL="https://kaggle.test", LAB_API_KEY="kaggle-key")
    cfg = resolve(env={})
    assert (cfg.api_url, cfg.key_source) == ("https://kaggle.test", "Kaggle Secrets")


def test_each_variable_resolved_independently(fake_colab):
    fake_colab.update(LAB_API_KEY="colab-key")
    cfg = resolve(env={"LAB_API_URL": URL})
    assert cfg.url_source == "environment variable LAB_API_URL"
    assert cfg.key_source == "Colab Secrets"


def test_blank_values_are_skipped(fake_colab):
    fake_colab.update(LAB_API_URL="https://colab.test", LAB_API_KEY="k")
    cfg = resolve("  ", None, env={"LAB_API_URL": " "})
    assert cfg.api_url == "https://colab.test"


def test_clear_error_lists_every_place_looked(no_platform_secrets):
    with pytest.raises(ConfigError) as exc:
        resolve(env={})
    msg = str(exc.value)
    for part in [
        "LAB_API_URL was not found",
        "LAB_API_KEY was not found",
        "lab.init(api_url=...): not given",
        "environment variable LAB_API_KEY: not set",
        "Colab Secrets: not running in Colab",
        "Kaggle Secrets: not running on Kaggle",
    ]:
        assert part in msg


def test_error_explains_colab_notebook_access(fake_colab, fake_kaggle):
    fake_colab.update(LAB_API_URL=URL, LAB_API_KEY="<notebook access off>")
    with pytest.raises(ConfigError, match="Notebook access' is off"):
        resolve(env={})


def test_error_explains_missing_kaggle_secret(fake_kaggle, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "google.colab", None)
    with pytest.raises(ConfigError, match="no secret named 'LAB_API_KEY' attached"):
        resolve(env={"LAB_API_URL": URL})


def test_rejects_url_without_scheme(no_platform_secrets):
    with pytest.raises(ConfigError, match="must start with http"):
        resolve("example.test", "k", env={})


def test_error_never_contains_the_key(no_platform_secrets):
    with pytest.raises(ConfigError) as exc:
        resolve("ftp://bad", "super-secret-key", env={})
    assert "super-secret-key" not in str(exc.value)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("https://a.test", "https://a.test"),
        ("https://a.test/", "https://a.test"),
        ("https://a.test/api", "https://a.test"),
        ("https://a.test/api/", "https://a.test"),
        (" https://a.test ", "https://a.test"),
    ],
)
def test_normalize_url(raw, expected):
    assert normalize_url(raw) == expected
