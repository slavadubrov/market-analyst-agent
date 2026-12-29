"""Keep tests away from the operator's run workspaces, effect ledger, settings and API keys."""

import pytest


@pytest.fixture(autouse=True)
def isolate_runtime_storage(tmp_path, monkeypatch):
    from market_analyst.runtime import idempotency, workspace

    monkeypatch.setattr(workspace, "_DEFAULT_ROOT", tmp_path / "workspaces")
    monkeypatch.setattr(idempotency, "_DEFAULT_ROOT", tmp_path / "operations")
    monkeypatch.setattr(idempotency, "_store", None)


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    """Tests run without keys, and a key from the developer's .env can never pay for a request."""
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.setenv(name, "test")
    for name in ("MARKET_ANALYST_PROVIDER", "MARKET_ANALYST_MODEL", "MARKET_ANALYST_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
