"""config.py loads .env itself, so no entry point can import it too early.

Every entry point used to call load_dotenv() before importing config, and
config reads the environment once at import: importing it first silently ran
on defaults. Tests disable the loading (conftest sets RAG_LOAD_DOTENV=0) so a
developer's real .env never leaks into them.
"""

import importlib

import config
import pytest

pytest.importorskip("dotenv")


@pytest.fixture
def reload_config(monkeypatch, tmp_path):
    # setenv first so monkeypatch restores LLM_MODEL's absence afterwards;
    # load_dotenv writes os.environ directly.
    monkeypatch.setenv("LLM_MODEL", "placeholder")
    monkeypatch.delenv("LLM_MODEL")

    def load(dotenv_text, enabled="1"):
        path = tmp_path / ".env"
        path.write_text(dotenv_text, encoding="utf-8")
        monkeypatch.setenv("RAG_DOTENV_PATH", str(path))
        monkeypatch.setenv("RAG_LOAD_DOTENV", enabled)
        return importlib.reload(config)

    yield load
    monkeypatch.undo()
    importlib.reload(config)


def test_importing_config_loads_the_dotenv_file(reload_config):
    assert reload_config("LLM_MODEL=from-dotenv\n").LLM_MODEL == "from-dotenv"


def test_real_environment_variables_win_over_dotenv(reload_config, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "from-environment")
    assert reload_config("LLM_MODEL=from-dotenv\n").LLM_MODEL == "from-environment"


def test_loading_can_be_disabled(reload_config):
    assert reload_config("LLM_MODEL=from-dotenv\n", enabled="0").LLM_MODEL != "from-dotenv"
