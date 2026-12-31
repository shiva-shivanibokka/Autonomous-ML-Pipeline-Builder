"""
core.providers — unified LLM provider factory.

Replaces the copy-pasted `_get_llm()` / `PROVIDERS` dict that appears in 6+
repos across this portfolio. One place to add a new provider; every agent
module imports from here.

Supports:
  - Anthropic Claude  (claude-sonnet-5, claude-opus-4-8, claude-haiku-4-5)
  - OpenAI GPT        (gpt-4o, gpt-4o-mini)
  - Groq              (llama-3.3-70b, llama-3.1-8b)

Usage:
    from core.providers import get_llm, PROVIDER_MODELS

    llm = get_llm("anthropic", api_key="sk-ant-...", model="claude-haiku-4-5-20251001")
    response = llm.invoke("Hello")
"""

from __future__ import annotations

import re
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from core.token_ledger import get_ledger

# ── Provider model catalogue ───────────────────────────────────────────────────
PROVIDER_MODELS: dict[str, list[str]] = {
    "anthropic": [
        "claude-sonnet-5",
        "claude-opus-4-8",
        "claude-haiku-4-5-20251001",
    ],
    "openai": [
        "gpt-4o",
        "gpt-4o-mini",
    ],
    "groq": [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
    ],
}

# Default model for each provider — used when no model is specified
PROVIDER_DEFAULTS: dict[str, str] = {
    "anthropic": "claude-sonnet-5",
    "openai": "gpt-4o",
    "groq": "llama-3.3-70b-versatile",
}

# Models that are cost-efficient for high-volume code generation tasks
CODEGEN_MODELS: dict[str, str] = {
    "anthropic": "claude-haiku-4-5-20251001",
    "openai": "gpt-4o-mini",
    "groq": "llama-3.1-8b-instant",
}

# Groq uses the OpenAI-compatible SDK with a custom base URL
_GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class _Accounted:
    """A chat model that records what every call cost, and nothing else.

    A delegating proxy rather than a subclass: the three providers return two
    different concrete classes, and subclassing both would mean two wrappers
    to keep in step. Everything except `invoke`/`ainvoke` falls through to the
    real model untouched.

    Known limit, stated rather than hidden: methods that build a NEW runnable
    from this one -- `with_structured_output`, `bind_tools`, `|` composition --
    return the inner model's object, so calls made through them are not
    accounted. Nothing in this repo uses them today (every agent calls
    `.invoke` directly, and structured output is parsed by
    `core.llm_utils.parse_structured_output`), and `tests/test_token_ledger.py`
    pins that fact so the limit cannot go stale silently.
    """

    def __init__(self, inner: Any, model_name: str) -> None:
        self._inner = inner
        self._model_name = model_name

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        reply = self._inner.invoke(*args, **kwargs)
        get_ledger().record(getattr(reply, "usage_metadata", None), self._model_name)
        return reply

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        reply = await self._inner.ainvoke(*args, **kwargs)
        get_ledger().record(getattr(reply, "usage_metadata", None), self._model_name)
        return reply

    def __getattr__(self, name: str) -> Any:
        # Only reached for names not on the proxy itself. Guarded so that a
        # missing _inner raises AttributeError rather than recursing forever.
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)

    def __repr__(self) -> str:
        return f"_Accounted({self._inner!r})"


# Anthropic models that reject `temperature` outright. The Claude 5 family
# dropped sampling controls; 4.x and earlier still take them.
_NO_TEMPERATURE = re.compile(r"^claude-[a-z]+-5(?:$|-)")


def _rejects_temperature(model: str) -> bool:
    return bool(_NO_TEMPERATURE.match(model.strip()))


def get_llm(
    provider: str,
    api_key: str,
    model: str = "",
    temperature: float = 0.0,
    max_tokens: int = 4096,
    **kwargs: Any,
) -> "_Accounted":
    """
    Return a LangChain chat model for the given provider.

    Args:
        provider:    One of "anthropic", "openai", "groq".
        api_key:     API key for the provider.
        model:       Model name. If empty, uses the provider default.
        temperature: Sampling temperature (0.0 = deterministic).
        max_tokens:  Maximum tokens in the completion.
        **kwargs:    Additional kwargs forwarded to the model constructor.

    Returns:
        A LangChain chat model wrapped in `_Accounted`, so every call it
        makes is recorded in `core.token_ledger`. It is drop-in: everything
        other than invoke/ainvoke falls through to the real model.

    Raises:
        ValueError: If provider is not recognised.
    """
    provider = provider.lower().strip()

    if not model:
        model = PROVIDER_DEFAULTS.get(provider, "")

    if provider == "anthropic":
        anthropic_kwargs: dict[str, Any] = dict(kwargs)
        # Claude 5 removed the knob: sending it is a hard 400, not a warning,
        # so every agent call failed the moment the catalogue moved to
        # claude-sonnet-5. Claude 4.x still accepts it, and the agents rely on
        # temperature=0 for reproducible plans, so it is dropped per-model
        # rather than everywhere.
        if not _rejects_temperature(model):
            anthropic_kwargs["temperature"] = temperature
        return _Accounted(
            ChatAnthropic(
                api_key=api_key,  # type: ignore[arg-type]
                model=model,
                max_tokens=max_tokens,
                **anthropic_kwargs,
            ),
            model,
        )

    if provider == "openai":
        return _Accounted(
            ChatOpenAI(
                api_key=api_key,  # type: ignore[arg-type]
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            ),
            model,
        )

    if provider == "groq":
        return _Accounted(
            ChatOpenAI(
                api_key=api_key,  # type: ignore[arg-type]
                base_url=_GROQ_BASE_URL,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            ),
            model,
        )

    raise ValueError(
        f"Unknown provider '{provider}'. "
        f"Supported providers: {list(PROVIDER_MODELS.keys())}"
    )


def get_codegen_llm(
    provider: str,
    api_key: str,
    temperature: float = 0.1,
    max_tokens: int = 8192,
) -> "_Accounted":
    """
    Return a cost-efficient LLM for high-volume code generation sub-agents.

    Uses the cheaper/faster model for each provider (Haiku, gpt-4o-mini, llama-8b).
    Code generation benefits from slightly non-zero temperature for variation on retry.
    """
    model = CODEGEN_MODELS.get(provider, PROVIDER_DEFAULTS.get(provider, ""))
    return get_llm(
        provider=provider,
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
