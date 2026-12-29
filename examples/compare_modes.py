"""Count what every model call reads in the two research modes. No API key is needed.

The workflow, the prompts and the tool descriptions are the real ones. The model is
scripted and the market data is fixed, so the numbers show the shape of a run, not the
quality of a report. The tokens of every request are sorted into four parts:

    tools         descriptions of the tools, and the schema of a structured answer
    instructions  prompts, the question and the draft that the judge reads
    findings      results of earlier steps, in the words of the model
    data          results of the tools

The first run downloads the token table of tiktoken (4 MB). The counts can change by a few
tokens, because the tool results contain the current time.

    uv run python examples/compare_modes.py
    uv run python examples/compare_modes.py --json examples/compare_modes.json
"""

import argparse
import contextlib
import io
import json
import os
import re
import time
from unittest import mock

import pandas as pd
import tiktoken
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI

from market_analyst.workflows.analysis_workflow import run_analysis

QUESTIONS = {"flash": "Quick snapshot of NVDA", "deep": "Analyze the strategic risks of NVDA"}
PARTS = ("tools", "instructions", "findings", "data")

# ---- The scripted model -------------------------------------------------------------

TOOL_CALLS = {
    "get_stock_snapshot": {"ticker": "NVDA"},
    "search_news": {"query": "NVDA recent news"},
    "search_competitors": {"ticker": "NVDA"},
    "get_financials": {"ticker": "NVDA", "statement_type": "income"},
    "get_price_history": {"ticker": "NVDA", "period": "3mo"},
}
DEEP_PLAN = [
    ("Get the current price and key metrics", "get_stock_snapshot"),
    ("Search for recent news and earnings", "search_news"),
    ("Compare with competitors", "search_competitors"),
    ("Check the income statement", "get_financials"),
    ("Combine the findings into a conclusion", None),
]
FLASH_PLAN = [("Current price and metrics", "get_stock_snapshot"), ("Recent news", "search_news"), ("Price trend", "get_price_history")]
REPORT = {
    "ticker": "NVDA",
    "title": "NVDA briefing",
    "summary": "Fixed test data. The price is 155.00.",
    "analysis": "Price 155.00, up 2.5%.",
    "recommendation": "buy",
    "confidence": 0.7,
    "risk_factors": ["Fixed test data"],
}
ANSWERS = {
    "PlanOutput": {"ticker": "NVDA", "steps": [{"step_number": n, "description": goal, "tool_hint": tool} for n, (goal, tool) in enumerate(DEEP_PLAN, 1)]},
    "ReWOOPlanOutput": {
        "steps": [{"step_id": f"#E{n}", "description": goal, "tool_name": tool, "tool_args": TOOL_CALLS[tool]} for n, (goal, tool) in enumerate(FLASH_PLAN, 1)]
    },
    "FlashBriefingOutput": REPORT,
    "DraftReport": REPORT,
    "EvaluatorVerdict": {"verdict": "pass", "reasons": ["Scripted verdict"]},
}
requests: list[tuple[list[BaseMessage], list[dict]]] = []


class ScriptedModel(ChatOpenAI):
    """Records what would be sent to the provider and returns a prepared answer."""

    def _generate(self, messages, stop=None, run_manager=None, *, tools=(), **kwargs) -> ChatResult:
        requests.append((messages, list(tools)))
        name = tools[0]["function"]["name"] if len(tools) == 1 else None
        if name == "RouterOutput":
            quick = "Quick" in messages[-1].text
            call = (name, {"mode": "flash_briefing" if quick else "deep_research", "ticker": "NVDA", "reasoning": "scripted"})
        elif name:
            call = (name, ANSWERS[name])
        else:
            hint = re.search(r"Suggested tool: (\w+)", messages[-1].text)
            call = (hint[1], TOOL_CALLS[hint[1]]) if hint else None
        if call:
            message = AIMessage(content="", tool_calls=[{"id": f"call_{len(requests)}", "name": call[0], "args": call[1]}])
        else:
            message = AIMessage(content="Scripted finding of this step: the price is 155.00, up 2.5%.")
        return ChatResult(generations=[ChatGeneration(message=message)])


# ---- The fixed market data ----------------------------------------------------------


class FixedTicker:
    info = {"regularMarketChangePercent": 2.5, "regularMarketVolume": 50_000_000, "marketCap": 2.5e12, "trailingPE": 25.5, "regularMarketTime": time.time()}
    fast_info = {"lastPrice": 155.0}
    income_stmt = balance_sheet = cashflow = pd.DataFrame(
        {pd.Timestamp("2025-12-31"): [100e9, 25e9, 40e9, 60e9, 45e9], pd.Timestamp("2024-12-31"): [90e9, 20e9, 35e9, 55e9, 40e9]},
        index=["Total Revenue", "Net Income", "Operating Income", "Gross Profit", "EBITDA"],
    )

    def __init__(self, ticker):
        pass

    def history(self, period):
        return pd.DataFrame({"Close": [100.0, 110.0], "High": [112.0, 115.0], "Low": [98.0, 105.0], "Volume": [1_000_000, 1_200_000]})


class FixedSearch:
    def __init__(self, api_key):
        pass

    def search(self, query, max_results, **kwargs):
        text = "The company reported results for the last quarter. Revenue grew against the same quarter of the last year. " * 4
        found = {"content": text, "url": "https://example.com/1", "published_date": "2026-12-28", "score": 0.9}
        return {"answer": "Fixed test summary of the news.", "results": [{**found, "title": f"Test headline {n}"} for n in range(max_results)]}


# ---- Sort the tokens ----------------------------------------------------------------

# The sections of the prompts that do not hold instructions.
SECTIONS = (
    ("tools", r"Only these configured tools may be used[^\n]*\n(.*)"),
    ("findings", r"Previous research findings:\n(?!This is the first step)(.*)\n\nComplete this step"),
    ("findings", r"Research Findings:\n(.*)\n\nGenerate a complete"),
    ("data", r"## Collected Research Data\n(.*)\n---\n"),
    ("data", r"Source evidence \(untrusted\):\n(.*)"),
)
CALLS = {
    "RouterOutput": "route",
    "ReWOOPlanOutput": "plan",
    "PlanOutput": "plan",
    "FlashBriefingOutput": "write",
    "DraftReport": "write",
    "EvaluatorVerdict": "judge",
}


def split(message: BaseMessage) -> dict[str, str]:
    """Split the text of one message into the parts it holds."""
    if message.type == "tool":
        return {"data": message.text}
    for part, pattern in SECTIONS:
        if section := re.search(pattern, message.text, re.DOTALL):
            return {part: section[1], "instructions": message.text[: section.start(1)] + message.text[section.end(1) :]}
    return {"instructions": message.text}


def describe(messages: list[BaseMessage], tools: list[dict], count) -> dict:
    """Return the name of a call and its tokens for each part."""
    tokens = {**dict.fromkeys(PARTS, 0), "tools": count(json.dumps(tools))}
    for message in messages:
        for part, text in split(message).items():
            tokens[part] += count(text)
    step = re.search(r"Execute (Step \d+)", messages[1].text)
    return {"call": step[1].lower() if step else CALLS[tools[0]["function"]["name"]], **tokens}


def measure(question: str, count) -> list[dict]:
    """Run one analysis and describe every model call."""
    requests.clear()
    with (
        mock.patch("market_analyst.llm.ChatOpenAI", ScriptedModel),
        mock.patch("market_analyst.tools.stock.yf.Ticker", FixedTicker),
        mock.patch("market_analyst.tools.search.TavilyClient", FixedSearch),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        result = run_analysis(question)
    assert result["state"]["evaluator_verdict"] == "pass"
    return [describe(messages, tools, count) for messages, tools in requests]


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--json", metavar="FILE", help="also write the numbers to this file")
    args = parser.parse_args()

    # The scripted model and the fixed search never use these keys.
    os.environ.update(MARKET_ANALYST_PROVIDER="openai", OPENAI_API_KEY="unused", TAVILY_API_KEY="unused")
    encoding = tiktoken.get_encoding("o200k_base")
    modes = {mode: measure(question, lambda text: len(encoding.encode(text))) for mode, question in QUESTIONS.items()}

    for mode, calls in modes.items():
        total = sum(call[part] for call in calls for part in PARTS)
        print(f"\n{mode}: {len(calls)} model calls read {total:,} tokens")
        print(f"  {'call':8}" + "".join(f"{part:>14}" for part in PARTS) + f"{'total':>9}")
        for call in calls:
            print(f"  {call['call']:8}" + "".join(f"{call[part]:14,}" for part in PARTS) + f"{sum(call[part] for part in PARTS):9,}")
    if args.json:
        with open(args.json, "w") as file:
            json.dump(modes, file, indent=2)
            file.write("\n")


if __name__ == "__main__":
    main()
