"""Model construction.

Every chat model and embedding model in the system is built here, from
`config`. Nothing else instantiates a provider directly — that is what let the
codebase drift into claiming LM Studio in the README while running Gemini in
`rag_system.py`.

Hard requirements for any chat provider used with this agent:

- ``bind_tools()``  — the whole research loop depends on it
- ``with_structured_output()`` — ``rewrite_query`` depends on it
- streaming — the Gradio transcript depends on it

Plenty of cheap/free models fail one of these. Run
``python scripts/check_provider.py`` to verify before committing to one.
"""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache

import config

logger = logging.getLogger(__name__)


class ProviderError(RuntimeError):
    """Raised when a provider is misconfigured or its package is missing."""


def _require_key(env_var: str, provider: str) -> str:
    key = os.getenv(env_var)
    if not key:
        raise ProviderError(
            f"{env_var} is not set, but LLM_PROVIDER='{provider}'. "
            "Copy .env.example to .env and fill it in."
        )
    return key


_RATE_LIMITED_CODES = {429}
_ACCOUNT_CODES = {401, 402, 403}


def classify_provider_error(exc: Exception) -> str:
    """Sort a provider error into 'rate_limited', 'account' or 'failed'.

    'rate_limited' (429) and 'account' (401/402/403: bad key, no plan, model
    not in tier) say nothing about whether a model can run the agent; only
    'failed' does. Reads the HTTP status the way openai (`.status_code`) and
    httpx (`.response.status_code`) errors carry it, else from the message.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is None:
        match = re.search(r"\b(401|402|403|429)\b", str(exc))
        status = int(match.group(1)) if match else None
    if status in _RATE_LIMITED_CODES:
        return "rate_limited"
    if status in _ACCOUNT_CODES:
        return "account"
    return "failed"


def _rate_limiter():
    """Throttle outbound requests to stay under a free tier's RPS ceiling.

    The agent fans out one subgraph per sub-question via `Send`, so a single
    user turn can burst several concurrent requests. Free tiers allow roughly
    one request every 1-3 seconds; without a limiter that burst returns 429 and
    the turn fails. Shared process-wide so the whole fan-out draws on one bucket.
    """
    if not config.LLM_REQUESTS_PER_SECOND:
        return None

    from langchain_core.rate_limiters import InMemoryRateLimiter

    return InMemoryRateLimiter(
        requests_per_second=config.LLM_REQUESTS_PER_SECOND,
        check_every_n_seconds=0.1,
        max_bucket_size=config.LLM_RATE_LIMIT_BURST,
    )


# --- Chat models -------------------------------------------------------------
# Declared as data so requirements can be validated *before* the import is
# attempted: otherwise a missing package masks a missing API key, and the user
# sees ModuleNotFoundError when the real problem is an unset variable.
CHAT_PROVIDERS = {
    # OpenAI-shaped API with free models; its own key name, so an OpenRouter
    # key never has to be pasted into OPENAI_API_KEY.
    "openrouter": {
        "package": "langchain-openai",
        "module": "langchain_openai",
        "attr": "ChatOpenAI",
        "required_env": ["OPENROUTER_API_KEY"],
        "key_arg": "api_key",
        "key_env": "OPENROUTER_API_KEY",
        "fixed": {"base_url": "https://openrouter.ai/api/v1"},
        "supports_fallbacks": True,
    },
    "mistral": {
        "package": "langchain-mistralai",
        "module": "langchain_mistralai",
        "attr": "ChatMistralAI",
        "required_env": ["MISTRAL_API_KEY"],
        "key_arg": "api_key",
        "key_env": "MISTRAL_API_KEY",
    },
    "google": {
        "package": "langchain-google-genai",
        "module": "langchain_google_genai",
        "attr": "ChatGoogleGenerativeAI",
        "required_env": ["GOOGLE_API_KEY"],
        "key_arg": "google_api_key",
        "key_env": "GOOGLE_API_KEY",
    },
    "groq": {
        "package": "langchain-groq",
        "module": "langchain_groq",
        "attr": "ChatGroq",
        "required_env": ["GROQ_API_KEY"],
        "key_arg": "api_key",
        "key_env": "GROQ_API_KEY",
    },
    # Covers OpenRouter, Together, Cerebras, DeepSeek, vLLM, Ollama and anything
    # else exposing an OpenAI-shaped /v1/chat/completions endpoint.
    "openai_compatible": {
        "package": "langchain-openai",
        "module": "langchain_openai",
        "attr": "ChatOpenAI",
        "required_env": ["OPENAI_BASE_URL"],
        "key_arg": "api_key",
        # Local servers usually accept any non-empty string.
        "key_env": "OPENAI_API_KEY",
        "key_default": "not-needed",
        "extra": {"base_url": "OPENAI_BASE_URL"},
    },
}


def _load(spec):
    import importlib

    try:
        module = importlib.import_module(spec["module"])
    except ImportError as exc:
        raise ProviderError(
            f"{spec['module']} is not installed. Run: pip install {spec['package']}"
        ) from exc
    return getattr(module, spec["attr"])


def _model_chain(provider: str, spec: dict) -> list:
    """LLM_MODEL followed by LLM_FALLBACK_MODELS, deduplicated, in priority order.

    Only providers that implement model fallbacks get more than one entry; any
    other server would reject the extra `models` field.
    """
    chain = [config.LLM_MODEL]
    if not config.LLM_FALLBACK_MODELS:
        return chain
    if not spec.get("supports_fallbacks"):
        logger.warning(
            "LLM_FALLBACK_MODELS is ignored: provider '%s' does not support model fallbacks.",
            provider,
        )
        return chain

    for model in config.LLM_FALLBACK_MODELS:
        if model not in chain:
            chain.append(model)
    if config.LLM_MODEL.endswith(":free"):
        paid = [m for m in chain[1:] if not m.endswith(":free")]
        if paid:
            logger.warning(
                "Paid fallback model(s) %s behind a free LLM_MODEL: requests that fall "
                "back to them are billed at their paid rate.",
                ", ".join(paid),
            )
    return chain


def build_chat_model(streaming: bool = True, temperature: float = None):
    provider = config.LLM_PROVIDER
    spec = CHAT_PROVIDERS.get(provider)
    if spec is None:
        raise ProviderError(
            f"Unknown LLM_PROVIDER '{provider}'. "
            f"Choose one of: {', '.join(sorted(CHAT_PROVIDERS))}"
        )

    if not config.LLM_MODEL:
        raise ProviderError(
            f"LLM_MODEL is not set and provider '{provider}' has no default. "
            "Set LLM_MODEL in .env."
        )

    # Environment first — before any import, so the error names the real cause.
    for env_var in spec["required_env"]:
        _require_key(env_var, provider)

    kwargs = {
        "model": config.LLM_MODEL,
        "temperature": config.LLM_TEMPERATURE if temperature is None else temperature,
        "streaming": streaming,
        "max_retries": config.LLM_MAX_RETRIES,
        spec["key_arg"]: os.getenv(spec["key_env"], spec.get("key_default", "")),
    }
    for arg, env_var in spec.get("extra", {}).items():
        kwargs[arg] = os.getenv(env_var)
    kwargs.update(spec.get("fixed", {}))

    models = _model_chain(provider, spec)
    if len(models) > 1:
        kwargs["extra_body"] = {"models": models}

    limiter = _rate_limiter()
    if limiter is not None:
        kwargs["rate_limiter"] = limiter

    cls = _load(spec)
    logger.info("Chat model: %s / %s", provider, " -> ".join(models))
    return cls(**kwargs)


# --- Embeddings --------------------------------------------------------------
EMBEDDING_PROVIDERS = {
    "local": {"package": "langchain-huggingface", "module": "langchain_huggingface"},
    "mistral": {
        "package": "langchain-mistralai",
        "module": "langchain_mistralai",
        "required_env": ["MISTRAL_API_KEY"],
    },
    "google": {
        "package": "langchain-google-genai",
        "module": "langchain_google_genai",
        "required_env": ["GOOGLE_API_KEY"],
    },
}


@lru_cache(maxsize=1)
def build_embeddings():
    """Cached: the local model is ~420 MB and must not be loaded twice."""
    provider = config.EMBEDDING_PROVIDER
    spec = EMBEDDING_PROVIDERS.get(provider)
    if spec is None:
        raise ProviderError(
            f"Unknown EMBEDDING_PROVIDER '{provider}'. "
            f"Choose one of: {', '.join(sorted(EMBEDDING_PROVIDERS))}"
        )

    for env_var in spec.get("required_env", []):
        _require_key(env_var, provider)

    if provider == "local":
        # Runs on CPU via sentence-transformers, already a dependency for the
        # guardrail. No key, no rate limit, no per-token cost — which matters
        # most during ingestion, where tens of thousands of child chunks would
        # otherwise burn a full day of hosted quota in a single run.
        cls = _load({**spec, "attr": "HuggingFaceEmbeddings"})
        logger.info(
            "Embeddings: local / %s (first run downloads the model)", config.EMBEDDING_MODEL
        )
        return cls(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={"device": config.EMBEDDING_DEVICE},
            encode_kwargs={"normalize_embeddings": True},
        )

    if provider == "mistral":
        cls = _load({**spec, "attr": "MistralAIEmbeddings"})
        logger.info("Embeddings: mistral / %s", config.EMBEDDING_MODEL)
        return cls(model=config.EMBEDDING_MODEL, api_key=os.getenv("MISTRAL_API_KEY"))

    cls = _load({**spec, "attr": "GoogleGenerativeAIEmbeddings"})
    logger.info("Embeddings: google / %s", config.EMBEDDING_MODEL)
    return cls(model=config.EMBEDDING_MODEL, google_api_key=os.getenv("GOOGLE_API_KEY"))
