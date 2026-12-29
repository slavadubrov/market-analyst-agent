"""Send whole runs to a local server that refuses what the Anthropic API refuses.

The rules come from the pages that ``market_analyst/llm.py`` and
``market_analyst/runtime/compaction.py`` name. No test sends a request to Anthropic.
"""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langchain_core.tools import tool

from market_analyst.llm import ModelSettings
from market_analyst.schemas import ExecutionMode
from market_analyst.workflows.analysis_workflow import run_analysis

REPORT = {
    "ticker": "NVDA",
    "title": "NVDA at 100",
    "summary": "The price is 100.",
    "analysis": "The tool returned a price of 100.",
    "recommendation": "hold",
    "confidence": 0.5,
    "risk_factors": ["One source"],
}
ANSWERS = {
    "PlanOutput": {"ticker": "NVDA", "steps": [{"step_number": 1, "description": "Read the price"}]},
    "ReWOOPlanOutput": {"steps": [{"step_id": "#E1", "description": "Read the price", "tool_name": "quote"}]},
    "FlashBriefingOutput": REPORT,
    "DraftReport": REPORT,
    "EvaluatorVerdict": {"verdict": "pass", "reasons": ["The tool result supports the price"]},
}
TOOL_CALLS = 8


@tool
def quote(ticker: str) -> dict:
    """Return the price of a stock."""
    return {"ticker": ticker, "price": 100, "note": "long tool result " * 100}


def fingerprint(*prefix) -> str:
    return hashlib.sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest()


def unsupported_keyword(schema) -> str | None:
    if isinstance(schema, list):
        return next(filter(None, map(unsupported_keyword, schema)), None)
    if not isinstance(schema, dict):
        return None
    if schema.get("type") == "object" and schema.get("additionalProperties") is not False:
        return "additionalProperties"
    found = {"minimum", "maximum", "maxItems", "oneOf", "not"} & schema.keys()
    return found.pop() if found else unsupported_keyword(list(schema.values()))


def refusal(body: dict) -> str | None:
    """Return the reason for which the API answers this request with status 400."""
    for name in ("temperature", "top_p", "top_k"):
        if name in body:
            return f"{name} is not supported for this model"
    if body.get("tool_choice", {}).get("type") in {"any", "tool"}:
        return 'tool_choice: type "tool" and "any" are not supported for this model'
    if keyword := unsupported_keyword(body.get("output_config", {}).get("format", {}).get("schema")):
        return f"output_config.format.schema: {keyword} is not supported"
    for index, message in enumerate(body["messages"]):
        blocks = message["content"] if isinstance(message["content"], list) else []
        for block in blocks:
            if block["type"] == "thinking" and block["signature"] != fingerprint(body.get("system"), body.get("tools"), body["messages"][:index]):
                return "a thinking block is bound to a different conversation"
    return None


class AnthropicStandIn(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.requests: list[dict] = []
        self.refusals: list[str] = []
        self.tool_calls = 0

    def answer(self, body: dict) -> dict:
        if schema := body.get("output_config", {}).get("format", {}).get("schema"):
            answer = json.loads(json.dumps(ANSWERS[schema["title"]]))
            if schema["title"] == "ReWOOPlanOutput":
                arguments = schema["$defs"]["ReWOOPlanStep"]["properties"]["tool_args"]
                # A closed object without properties can only be empty.
                answer["steps"][0]["tool_args"] = [{"key": "ticker", "value": "NVDA"}] if arguments["type"] == "array" else {}
            return {"type": "text", "text": json.dumps(answer)}
        if body.get("tools") and self.tool_calls < TOOL_CALLS:
            self.tool_calls += 1
            return {"type": "tool_use", "id": f"toolu_{self.tool_calls}", "name": "quote", "input": {"ticker": "NVDA"}}
        return {"type": "text", "text": "The price is 100."}


class Handler(BaseHTTPRequestHandler):
    server: AnthropicStandIn

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.requests.append(body)
        if reason := refusal(body):
            self.server.refusals.append(reason)
            return self.reply(400, {"type": "error", "error": {"type": "invalid_request_error", "message": reason}})
        thinking = {"type": "thinking", "thinking": "", "signature": fingerprint(body.get("system"), body.get("tools"), body["messages"])}
        answer = self.server.answer(body)
        stop_reason = "tool_use" if answer["type"] == "tool_use" else "end_turn"
        message = {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"], "stop_reason": stop_reason, "stop_sequence": None}
        return self.reply(200, {**message, "content": [thinking, answer], "usage": {"input_tokens": 10, "output_tokens": 10}})

    def reply(self, status: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        pass


@pytest.fixture
def anthropic_api(monkeypatch):
    with AnthropicStandIn() as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setenv("MARKET_ANALYST_PROVIDER", "anthropic")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
        yield server
        server.shutdown()


def test_a_flash_run_plans_a_call_with_arguments(anthropic_api):
    result = run_analysis("NVDA price", force_mode=ExecutionMode.FLASH_BRIEFING, tools=(quote,))

    assert anthropic_api.refusals == []
    assert result["state"]["rewoo_plan"][0].tool_args == {"ticker": "NVDA"}
    assert result["draft_report"].title == "NVDA at 100"
    assert {request["model"] for request in anthropic_api.requests} == {"claude-sonnet-5-6"}


def test_a_long_step_continues_after_its_history_was_shortened(anthropic_api):
    settings = ModelSettings.from_env().model_copy(update={"context_tokens": 1000})

    result = run_analysis("NVDA report", force_mode=ExecutionMode.DEEP_RESEARCH, tools=(quote,), model_settings=settings)

    assert anthropic_api.refusals == []
    assert result["draft_report"].title == "NVDA at 100"
    agent_requests = [request for request in anthropic_api.requests if request.get("tools")]
    assert len(agent_requests) == TOOL_CALLS + 1
    assert any("Here is a summary" in str(request["messages"][0]["content"]) for request in agent_requests)
    assert all("You are a research analyst" in str(request.get("system")) for request in agent_requests)
