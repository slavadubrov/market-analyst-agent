"""Constants for the Market Analyst Agent."""

# Model Configuration
MODEL_ENV_VAR = "MARKET_ANALYST_MODEL"
MODEL_PROVIDER_ENV_VAR = "MARKET_ANALYST_PROVIDER"

# Model Mappings
# Names from https://platform.claude.com/docs/en/models/overview, read on 2026-12-29.
# Anthropic retired claude-sonnet-4-5-20250929 on 2026-11-30.
MODEL_MAP = {
    "sonnet": "claude-sonnet-5-6",
    "haiku": "claude-haiku-5-5",
}

OPENAI_MODEL_MAP = {
    "sonnet": "gpt-5.6-sol",
    "haiku": "gpt-5.6-luna",
}

DEFAULT_MODEL_KEY = "sonnet"
DEFAULT_MODEL = MODEL_MAP[DEFAULT_MODEL_KEY]
