# Market Analyst Agent

An agent that researches a stock and writes a draft report. It waits for your approval before it publishes a report, and
before every trade above $500.

This is the code of my article series "Engineering the Agentic Stack", for engineers who want to run and change an agent
with planning, tools, memory, approvals and recovery. The [table below](#where-to-read-the-code) links the six articles.
The trades are simulated, and the reports are examples, not investment advice.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/when-a-run-breaks.dark.svg">
  <img alt="A run goes from a question over plan, research, draft and judge to a published report and a simulated trade. It waits for you before every report and before trades above $500. After a model timeout, or when the process is killed in step 3 or after the file was written, the run goes on. When the judge model does not answer, or the process is killed during the trade, you decide. An unknown tool, a price that is missing three times, data older than 24 hours and a rejected trade end the run." src="docs/diagrams/when-a-run-breaks.svg" width="840">
</picture>

## Try it without an API key

You need [uv](https://docs.astral.sh/uv/) and Make. The setup downloads about 150 MB:

```bash
git clone https://github.com/slavadubrov/market-analyst-agent
cd market-analyst-agent
make setup
make demo
```

`make demo` runs the real workflow with a fixed plan, an invented price and no model. Then it delivers the same job a
second time. The tool does not run again, and the report still waits for an approval:

```text
OFFLINE PASS: injected tool ran; checkpoint replay retained its result; publication awaits approval.
```

`make run-trade` asks for a trade of $5,000 and prints why it needs a review.

## Research a stock

You need an `OPENAI_API_KEY`, and a `TAVILY_API_KEY` for the news search. [Tavily](https://app.tavily.com) gives 1,000
free credits a month; one search costs 2. Without this key a run stops when the model plans a search.

```bash
cp .env.example .env    # then add your two keys
uv run market-analyst "NVDA price update" --mode flash --no-persist
```

The command prints the plan, each tool call, the verdict and the draft. These lines come from a run with a scripted model:

```text
⚡ ReWOO Plan created with 3 parallel tool calls:
   #E1 = get_stock_snapshot({'ticker': 'NVDA'})
   #E2 = search_news({'query': 'NVDA recent news'})
   #E3 = get_price_history({'ticker': 'NVDA', 'period': '3mo'})
🧪 Evaluator verdict: PASS
🎯 RECOMMENDATION: BUY
   Confidence: 70%
```

`--no-persist` needs no database. The draft is not saved, so you cannot approve it later. For Claude or a gateway such as
LiteLLM, see [Choose another model](docs/setup.md#choose-another-model).

## Flash or deep

- **Flash** plans all tool calls at once, runs them at the same time and writes the draft from the data. Use it for a
  price or news update.
- **Deep** plans research steps. In each step the model picks a tool, reads the result and writes down a finding for the
  next steps. Use it when the next question depends on an earlier answer.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/what-each-call-reads.dark.svg">
  <img alt="One bar for each model call. Flash makes 4 calls and reads 4,712 tokens. Deep makes 13 calls and reads 24,954 tokens, and 16,704 of them are the descriptions of all nine tools, sent again in each of nine step calls. In flash the call that writes the draft reads the tool data. In deep it reads only the findings of the steps." src="docs/diagrams/what-each-call-reads.svg" width="840">
</picture>

Without `--mode`, a model call chooses one of them. In both modes the judge, a separate model call, compares the draft
with the tool data. You cannot approve a draft with the verdict `fail`.

The default model `gpt-5.6-luna` costs $0.20 per million input tokens and $1.20 per million output tokens (December
2026). One answer has at most 4,096 tokens, so these two runs cost at most about 2 and 7 cents.
`uv run python examples/compare_modes.py` prints the numbers of the figure without a key.

## Approve, publish, trade

To approve a draft later, the run must be saved. PostgreSQL, Qdrant and Redis run in Docker:

```bash
make db-up
uv run market-analyst "Research NVDA"    # ends with the thread ID and the approval command
uv run market-analyst --approve --thread-id <id>
uv run market-analyst --list-reports
```

`--approve` writes a file such as `memory/documents/research/NVDA_deep_42f20bfc8b571563.json`. The number is a hash of
the user and the report, so a second approval writes the same file. With `--edit-recommendation hold` you change the
recommendation, and the judge checks the draft again. If a model or a tool failed, `--resume --thread-id <id>` continues
at the failed step.

With `--combined --trade-amount 1000`, an approved `buy` or `sell` report leads to a trade request. Fixed rules decide:

| Request | What happens |
| --- | --- |
| buy or sell, up to $500 | It runs at once. |
| buy or sell, above $500 | It waits for `--approve-trade` or `--reject-trade`. |
| `delete_portfolio`, `delete_logs` | It is always refused. |

`make run-ui` shows the same steps in the browser, on http://127.0.0.1:7860. Runs can also come from a
[queue](docs/setup.md#run-jobs-from-a-queue) with one or more workers.

## Use your own tool or step

```python
from langgraph.checkpoint.memory import InMemorySaver
from market_analyst.harness import AgentHarness
from market_analyst.llm import ModelSettings
from market_analyst.tools.stock import get_stock_snapshot

agent = AgentHarness(
    model=ModelSettings(provider="openai", model="gpt-5.6-luna"),
    tools=(get_stock_snapshot,),
    checkpointer=InMemorySaver(),
)
result = agent.run("Quick snapshot of NVDA", thread_id="example-1")
print(result["draft_report"].summary)
```

Start your file with `uv run --env-file .env python your_file.py`, so that it finds the key.

- **Tool:** pass any LangChain `@tool`. The model can call only the tools in this list. Do not add a tool that buys,
  sends or deletes something: research tools run without an approval.
- **Step:** replace a node with `graph_factory=partial(create_graph, nodes={"reporter": my_reporter})`.
  [`examples/offline.py`](examples/offline.py) replaces three of them.
- **State:** `get_checkpointer()` saves runs in PostgreSQL. `InMemorySaver()` loses them when the process ends.
- **Run:** a new question needs a new thread ID. With `retry=True` and the same question, `run` continues a saved run.

## Where to read the code

| Article | Files in `src/market_analyst/` |
| --- | --- |
| 1. [Reasoning loops](https://slavadubrov.com/blog/2026/01/31/ai-agent-reasoning-loops/) | `workflows/research.py` connects the steps, `nodes/` holds them |
| 2. [Memory](https://slavadubrov.com/blog/2026/02/14/ai-agent-memory-architecture/) | `memory/`: saved runs, user profiles, reports |
| 3. [Tools](https://slavadubrov.com/blog/2026/03/24/ai-agent-tool-use/) | `tools/`, `mcp_server/` |
| 4. [Security](https://slavadubrov.com/blog/2026/04/20/ai-agent-security/) | `nodes/guardian.py` is the trade policy, `tools/code_exec.py` runs calculations in a container |
| 5. [Runtime](https://slavadubrov.com/blog/2026/05/26/ai-agent-runtime/) | `runtime/queue.py`, `worker.py`, `ownership.py`, `idempotency.py` |
| 6. [Harness engineering](https://slavadubrov.com/blog/2026/07/22/ai-agent-harness-engineering/) | `harness.py`, `runtime/evidence.py`, `runtime/evaluator.py` |

The articles link to an earlier commit, `df875a5`. The file names are the same here.

## Limits

- The judge is a model and can accept a wrong report. Read the draft before you approve it.
- A user ID selects a profile. It is not a login: everyone who can use the terminal or the page can approve.
- Workers on two computers can run the same job twice: the lock of a run and the record of trades are local files.
- Prices come from Yahoo Finance through the unofficial package `yfinance`, which can stop working.

## Development

```bash
make check               # Ruff, Pyrefly, Skylos and the tests; no key, no Docker
make test-integration    # starts containers for PostgreSQL, Redis and Python
```

`make help` lists all targets. Python 3.14 is the default; 3.12 is the oldest supported version. [`docs/setup.md`](docs/setup.md)
describes the optional parts: other models, encryption, calculations, the MCP server, Grafana. The license is [MIT](LICENSE).
