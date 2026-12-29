"""Shorten the message history of a long research step."""

from typing import Any

from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage

KEPT_MESSAGES = 6


class StepCompaction(SummarizationMiddleware):
    """Replace all but the newest messages by a summary when a step exceeds ``context_tokens``."""

    def __init__(self, model: BaseChatModel, context_tokens: int):
        super().__init__(model=model, trigger=("tokens", context_tokens), keep=("messages", KEPT_MESSAGES), trim_tokens_to_summarize=None)
        # LangChain sends a failed summary up to three times and has no public option for this.
        # Here one attempt is one request, because the worker starts the next attempt.
        self._summary_model = model

    def before_model(self, state, runtime) -> dict[str, Any] | None:
        update = super().before_model(state, runtime)
        if update:
            update["messages"] = [_without_thinking(message) for message in update["messages"]]
        return update


def _without_thinking(message: AnyMessage) -> AnyMessage:
    """Remove Claude's thinking blocks from a message that now follows a summary.

    A thinking block is valid only after the exact messages that it was written after, and
    Claude Sonnet 5.6 refuses a request with any other block. Read on 2026-12-29:
    https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks
    """
    if not isinstance(message, AIMessage) or not isinstance(message.content, list):
        return message
    content = [block for block in message.content if not (isinstance(block, dict) and block.get("type") in {"thinking", "redacted_thinking"})]
    return message.model_copy(update={"content": content})
