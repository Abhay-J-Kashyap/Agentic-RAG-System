"""Provider factory tests.

No network: these check the registry, error messages and rate-limiter wiring.
Actual provider capability is verified by scripts/check_provider.py, which
needs a live key.
"""

import importlib

import pytest


@pytest.fixture
def factory(monkeypatch):
    def _load(**env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        import config
        importlib.reload(config)
        from core import llm_factory
        importlib.reload(llm_factory)
        return llm_factory, config

    return _load


def test_default_provider_is_openrouter(factory, monkeypatch):
    # Mistral's free plan stopped including API access (402, code 2314), so a
    # fresh clone defaults to a provider that has free models.
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    _, config = factory()
    assert config.LLM_PROVIDER == "openrouter"


def test_each_provider_has_a_default_model(factory):
    llm_factory, config = factory()
    for name in llm_factory.CHAT_PROVIDERS:
        if name == "openai_compatible":
            continue  # intentionally has no default
        assert config._DEFAULT_MODELS.get(name), f"{name} lacks a default model"


def test_every_provider_spec_is_complete(factory):
    llm_factory, _ = factory()
    for name, spec in llm_factory.CHAT_PROVIDERS.items():
        for field in ("package", "module", "attr", "required_env", "key_arg", "key_env"):
            assert field in spec, f"{name} spec missing '{field}'"


def test_missing_package_error_gives_the_pip_command(factory):
    llm_factory, _ = factory()
    with pytest.raises(llm_factory.ProviderError) as exc:
        llm_factory._load({"module": "definitely_not_installed_xyz", "package": "some-pkg", "attr": "X"})
    assert "pip install some-pkg" in str(exc.value)


def test_unset_model_is_reported_clearly(factory, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:1234/v1")
    llm_factory, _ = factory(LLM_PROVIDER="openai_compatible", LLM_MODEL="")
    with pytest.raises(llm_factory.ProviderError) as exc:
        llm_factory.build_chat_model()
    assert "LLM_MODEL" in str(exc.value)


def test_unknown_provider_names_the_valid_options(factory):
    llm_factory, _ = factory(LLM_PROVIDER="not-a-provider", LLM_MODEL="x")
    with pytest.raises(llm_factory.ProviderError) as exc:
        llm_factory.build_chat_model()
    message = str(exc.value)
    assert "not-a-provider" in message
    for name in ("mistral", "google", "groq"):
        assert name in message


def test_missing_key_error_names_the_variable(factory, monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    llm_factory, _ = factory(LLM_PROVIDER="mistral", LLM_MODEL="mistral-large-latest")
    with pytest.raises(llm_factory.ProviderError) as exc:
        llm_factory.build_chat_model()
    assert "MISTRAL_API_KEY" in str(exc.value)


def test_openai_compatible_requires_base_url(factory, monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    llm_factory, _ = factory(LLM_PROVIDER="openai_compatible", LLM_MODEL="some-model")
    with pytest.raises(llm_factory.ProviderError) as exc:
        llm_factory.build_chat_model()
    assert "OPENAI_BASE_URL" in str(exc.value)


def test_rate_limiter_built_when_configured(factory):
    llm_factory, _ = factory(LLM_REQUESTS_PER_SECOND="0.9")
    limiter = llm_factory._rate_limiter()
    assert limiter is not None
    assert limiter.requests_per_second == pytest.approx(0.9)


def test_rate_limiter_disabled_at_zero(factory):
    llm_factory, _ = factory(LLM_REQUESTS_PER_SECOND="0")
    assert llm_factory._rate_limiter() is None


def test_embedding_defaults_pair_model_with_dimension(factory):
    _, config = factory(EMBEDDING_PROVIDER="local", EMBEDDING_MODEL="", EMBEDDING_DIM="")
    assert config.EMBEDDING_MODEL == "sentence-transformers/all-mpnet-base-v2"
    assert config.EMBEDDING_DIM == 768

    _, config = factory(EMBEDDING_PROVIDER="mistral", EMBEDDING_MODEL="", EMBEDDING_DIM="")
    assert config.EMBEDDING_MODEL == "mistral-embed"
    assert config.EMBEDDING_DIM == 1024


def test_unknown_embedding_provider_rejected(factory):
    llm_factory, _ = factory(EMBEDDING_PROVIDER="nope", EMBEDDING_MODEL="", EMBEDDING_DIM="")
    llm_factory.build_embeddings.cache_clear()
    with pytest.raises(llm_factory.ProviderError):
        llm_factory.build_embeddings()
    llm_factory.build_embeddings.cache_clear()


def test_embeddings_are_cached(factory):
    llm_factory, _ = factory()
    assert hasattr(llm_factory.build_embeddings, "cache_clear")


def test_openrouter_needs_only_its_own_key(factory, monkeypatch):
    pytest.importorskip("langchain_openai")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    llm_factory, config = factory(LLM_PROVIDER="openrouter", OPENROUTER_API_KEY="sk-or-test")
    model = llm_factory.build_chat_model()
    assert str(model.openai_api_base).rstrip("/") == "https://openrouter.ai/api/v1"
    assert model.model_name == config.LLM_MODEL == "z-ai/glm-5.3:free"
    assert model.openai_api_key.get_secret_value() == "sk-or-test"


def test_openrouter_missing_key_names_the_variable(factory, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    llm_factory, _ = factory(LLM_PROVIDER="openrouter")
    with pytest.raises(llm_factory.ProviderError) as exc:
        llm_factory.build_chat_model()
    assert "OPENROUTER_API_KEY" in str(exc.value)


@pytest.mark.parametrize(
    "model, expected_rps",
    [("z-ai/glm-5.3:free", 0.3), ("mistralai/mistral-5-flash", 0.9)],
)
def test_free_models_get_the_free_tier_throttle_by_default(factory, monkeypatch, model, expected_rps):
    # OpenRouter allows 20 requests/minute on :free models; 0.9 req/s would exceed it.
    monkeypatch.delenv("LLM_REQUESTS_PER_SECOND", raising=False)
    _, config = factory(LLM_PROVIDER="openrouter", LLM_MODEL=model)
    assert config.LLM_REQUESTS_PER_SECOND == expected_rps


class _StatusError(Exception):
    """Shaped like openai.APIStatusError: carries .status_code."""

    def __init__(self, status_code, message="boom"):
        super().__init__(message)
        self.status_code = status_code


class _Response:
    def __init__(self, status_code):
        self.status_code = status_code


class _HttpxStyleError(Exception):
    """Shaped like httpx.HTTPStatusError: carries .response.status_code."""

    def __init__(self, status_code):
        super().__init__("Error response")
        self.response = _Response(status_code)


@pytest.mark.parametrize(
    "exc, expected",
    [
        (_StatusError(429), "rate_limited"),
        (_HttpxStyleError(429), "rate_limited"),
        (Exception("Error code: 429 - temporarily rate-limited upstream"), "rate_limited"),
        (_HttpxStyleError(402), "account"),
        (_StatusError(401), "account"),
        (Exception('{"type":"tier_not_allowed","raw_status_code":403}'), "account"),
        (Exception("model returned malformed tool call"), "failed"),
        (_StatusError(500), "failed"),
    ],
)
def test_provider_errors_are_classified(factory, exc, expected):
    llm_factory, _ = factory()
    assert llm_factory.classify_provider_error(exc) == expected


def _openrouter(factory, monkeypatch, fallbacks, model="nvidia/nemotron-3.5-super-vl:free", provider="openrouter"):
    pytest.importorskip("langchain_openai")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:1234/v1")
    llm_factory, config = factory(
        LLM_PROVIDER=provider,
        LLM_MODEL=model,
        LLM_FALLBACK_MODELS=fallbacks,
        OPENROUTER_API_KEY="sk-or-test",
    )
    return llm_factory.build_chat_model(), config


def test_fallback_models_are_sent_in_priority_order(factory, monkeypatch):
    model, _ = _openrouter(factory, monkeypatch, " z-ai/glm-5.3:free , other/m:free ")
    assert model.extra_body == {
        "models": ["nvidia/nemotron-3.5-super-vl:free", "z-ai/glm-5.3:free", "other/m:free"]
    }


def test_fallbacks_skip_duplicates_of_the_primary(factory, monkeypatch):
    model, _ = _openrouter(factory, monkeypatch, "nvidia/nemotron-3.5-super-vl:free,z-ai/glm-5.3:free")
    assert model.extra_body["models"] == ["nvidia/nemotron-3.5-super-vl:free", "z-ai/glm-5.3:free"]


def test_no_fallbacks_means_no_models_field(factory, monkeypatch):
    model, _ = _openrouter(factory, monkeypatch, "")
    assert not (model.extra_body or {}).get("models")


def test_fallbacks_are_not_sent_to_providers_that_do_not_support_them(factory, monkeypatch):
    model, _ = _openrouter(factory, monkeypatch, "z-ai/glm-5.3:free", provider="openai_compatible")
    assert not (model.extra_body or {}).get("models")


def test_paid_fallback_behind_a_free_model_is_warned_about(factory, monkeypatch, caplog):
    with caplog.at_level("WARNING"):
        _openrouter(factory, monkeypatch, "mistralai/mistral-5-flash")
    assert "billed" in caplog.text and "mistralai/mistral-5-flash" in caplog.text
