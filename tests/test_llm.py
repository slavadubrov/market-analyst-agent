import pytest
from langchain_openai import ChatOpenAI

from market_analyst.llm import ModelSettings, get_chat_model, get_structured_model


def test_openai_is_used_when_its_key_is_available(mocker):
    mocker.patch.dict("os.environ", {"OPENAI_API_KEY": "test", "MARKET_ANALYST_MODEL": "haiku"}, clear=True)
    chat_openai = mocker.patch("market_analyst.llm.ChatOpenAI")

    get_chat_model()

    chat_openai.assert_called_once_with(
        model="gpt-5.6-luna", timeout=90, max_tokens=4096, max_retries=0, use_responses_api=True, include=["reasoning.encrypted_content"], store=False
    )


def test_anthropic_can_be_selected_explicitly(mocker):
    mocker.patch.dict(
        "os.environ",
        {"OPENAI_API_KEY": "test", "ANTHROPIC_API_KEY": "test", "MARKET_ANALYST_PROVIDER": "anthropic", "MARKET_ANALYST_MODEL": "claude-haiku"},
        clear=True,
    )
    chat_anthropic = mocker.patch("market_analyst.llm.ChatAnthropic")

    get_chat_model()

    chat_anthropic.assert_called_once_with(model_name="claude-haiku", timeout=90, max_tokens_to_sample=20_000, stop=None, max_retries=0)


@pytest.mark.parametrize(
    ("environment", "reason"),
    [
        ({}, "Set OPENAI_API_KEY or ANTHROPIC_API_KEY"),
        ({"MARKET_ANALYST_PROVIDER": "anthropic", "OPENAI_API_KEY": "test"}, "Set ANTHROPIC_API_KEY"),
        ({"MARKET_ANALYST_PROVIDER": "compatible", "MARKET_ANALYST_BASE_URL": "http://localhost:4000/v1"}, "Set MARKET_ANALYST_API_KEY"),
    ],
)
def test_a_missing_key_is_named(mocker, environment, reason):
    mocker.patch.dict("os.environ", environment, clear=True)

    with pytest.raises(ValueError, match=reason):
        ModelSettings.from_env()


def test_unknown_provider_is_rejected(mocker):
    mocker.patch.dict("os.environ", {"MARKET_ANALYST_PROVIDER": "unknown"}, clear=True)

    with pytest.raises(ValueError, match="Unsupported MARKET_ANALYST_PROVIDER"):
        get_chat_model()


def test_openai_structured_output_uses_function_calling(mocker):
    model = ChatOpenAI(model="gpt-5.6-luna", api_key="test")
    structured_output = mocker.patch.object(ChatOpenAI, "with_structured_output", autospec=True)
    mocker.patch("market_analyst.llm.get_chat_model", return_value=model)

    get_structured_model(mocker.MagicMock())

    assert structured_output.call_args.kwargs["method"] == "function_calling"
