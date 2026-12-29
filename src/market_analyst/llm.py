"""Provider adapters. Run settings are immutable; credentials stay in the environment.

Use OpenAI or Anthropic directly, or point ``compatible`` at a LiteLLM gateway.
The gateway owns provider routing; this application preserves its model names.
"""

import os
from typing import Any, Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field

from market_analyst.constants import DEFAULT_MODEL, MODEL_ENV_VAR, MODEL_MAP, MODEL_PROVIDER_ENV_VAR, OPENAI_MODEL_MAP

API_KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "compatible": "MARKET_ANALYST_API_KEY"}

# Claude thinks before it answers, and the thinking counts toward the limit. Above 21,333
# tokens the Anthropic client accepts only streamed requests.
ANTHROPIC_MAX_TOKENS = 20_000


class ModelSettings(BaseModel):
    """Serializable settings saved with the run; API keys are never checkpointed."""

    model_config = ConfigDict(frozen=True)
    provider: Literal["openai", "anthropic", "compatible"]
    model: str = Field(min_length=1)
    base_url: str | None = None
    timeout: float = Field(default=90, gt=0)
    max_tokens: int = Field(default=4096, gt=0)
    context_tokens: int = Field(default=16000, ge=1000)

    @classmethod
    def from_env(cls, model: str | None = None, provider: str | None = None):
        provider = provider or os.getenv(MODEL_PROVIDER_ENV_VAR, "auto").lower()
        if provider == "auto":
            if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
                raise ValueError("Set OPENAI_API_KEY or ANTHROPIC_API_KEY, for example in .env")
            provider = "openai" if os.getenv("OPENAI_API_KEY") else "anthropic"
        if provider not in API_KEYS:
            raise ValueError(f"Unsupported {MODEL_PROVIDER_ENV_VAR}: {provider}")
        _require_key(provider)
        name = model or os.getenv(MODEL_ENV_VAR)
        if not name:
            name = OPENAI_MODEL_MAP["haiku"] if provider == "openai" else DEFAULT_MODEL
        if provider == "openai":
            # Historical CLI aliases only; never rewrite an arbitrary deployment ID.
            aliases = {**OPENAI_MODEL_MAP, **{v: OPENAI_MODEL_MAP[k] for k, v in MODEL_MAP.items()}}
            name = aliases.get(name, name)
        elif provider == "anthropic":
            name = MODEL_MAP.get(name, name)
        base_url = os.getenv("MARKET_ANALYST_BASE_URL")
        if provider == "compatible" and not base_url:
            raise ValueError("compatible provider requires MARKET_ANALYST_BASE_URL")
        settings = {"provider": provider, "model": name, "base_url": base_url}
        if provider == "anthropic":
            settings["max_tokens"] = ANTHROPIC_MAX_TOKENS
        return cls.model_validate(settings)


def _require_key(provider: str) -> None:
    if not os.getenv(API_KEYS[provider]):
        raise ValueError(f"Set {API_KEYS[provider]}, for example in .env")


def with_saved_model(config: RunnableConfig | None, model_settings: dict[str, Any] | None) -> RunnableConfig:
    """Add the model that the run started with to the config of a node."""
    config = config or {}
    if not model_settings:
        return config
    return {**config, "configurable": {**config.get("configurable", {}), "model_settings": model_settings}}


def resolve_model(model_name: str | None = None, config: RunnableConfig | None = None) -> tuple[str, str]:
    settings = _settings(model_name, config)
    return settings.provider, settings.model


def _settings(model_name: str | None, config: RunnableConfig | None) -> ModelSettings:
    saved = (config or {}).get("configurable", {}).get("model_settings")
    settings = ModelSettings.model_validate(saved) if saved else ModelSettings.from_env(model_name)
    return settings.model_copy(update={"model": model_name}) if saved and model_name else settings


def get_chat_model(model_name: str | None = None, *, config: RunnableConfig | None = None) -> BaseChatModel:
    settings = _settings(model_name, config)
    _require_key(settings.provider)
    if settings.provider == "anthropic":
        # No temperature, top_p or top_k: current Claude models refuse them. Read on 2026-12-29:
        # https://platform.claude.com/docs/en/models/sonnet-5-6/migration-guide
        return ChatAnthropic(model_name=settings.model, timeout=settings.timeout, max_tokens_to_sample=settings.max_tokens, max_retries=0, stop=None)
    options: dict[str, Any] = {
        "model": settings.model,
        "timeout": settings.timeout,
        "max_tokens": settings.max_tokens,
        "max_retries": 0,
        "use_responses_api": settings.provider == "openai",
    }
    if settings.provider == "openai":
        options["include"] = ["reasoning.encrypted_content"]
        options["store"] = False
    if settings.base_url:
        options["base_url"] = settings.base_url
    if settings.provider == "compatible":
        # A gateway key must be explicit: don't send an OpenAI key to another host.
        options["api_key"] = os.environ["MARKET_ANALYST_API_KEY"]
    return ChatOpenAI(**options)


def get_structured_model(
    schema: type[BaseModel],
    model_name: str | None = None,
    *,
    config: RunnableConfig | None = None,
) -> Runnable[Any, Any]:
    """Return a model that answers with an instance of ``schema``."""
    model = get_chat_model(model_name, config=config)
    if isinstance(model, ChatOpenAI):
        return model.with_structured_output(schema, method="function_calling")
    # Claude Sonnet 5.6 refuses a forced tool call, so Claude returns JSON instead.
    json_schema = _without_free_keys(schema.model_json_schema())
    return model.with_structured_output(json_schema, method="json_schema") | schema.model_validate


def _without_free_keys(schema: Any) -> Any:
    """Write every object with free keys as a list of key and value pairs.

    Claude's JSON output can return only the keys that a schema names, so the free arguments
    of a planned tool call would always be empty. Anthropic advises pairs. Read on 2026-12-29:
    https://platform.claude.com/docs/en/build-with-claude/structured-outputs/schema-rules
    """
    if isinstance(schema, list):
        return [_without_free_keys(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    if schema.get("additionalProperties") is True:
        value = {"anyOf": [{"type": "string"}, {"type": "number"}, {"type": "boolean"}]}
        pair = {"type": "object", "properties": {"key": {"type": "string"}, "value": value}, "required": ["key", "value"]}
        return {"type": "array", "description": schema.get("description", ""), "items": pair}
    return {key: _without_free_keys(value) for key, value in schema.items()}
