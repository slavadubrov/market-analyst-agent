# Optional parts

The [README](../README.md) covers a run with OpenAI. This page describes the parts that you can add or exchange. All
settings are environment variables; put them into `.env`. A running worker or browser page reads a change after a restart.

## Choose another model

| `MARKET_ANALYST_PROVIDER` | Key | Default model |
| --- | --- | --- |
| `auto` (default) | OpenAI if `OPENAI_API_KEY` is set, otherwise Anthropic | see below |
| `openai` | `OPENAI_API_KEY` | `gpt-5.6-luna` |
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-sonnet-5-6` |
| `compatible` | `MARKET_ANALYST_API_KEY` | none, set `MARKET_ANALYST_MODEL` |

`MARKET_ANALYST_MODEL` or `--model` names another model of the provider. The model must support tool calls and answers in
a given JSON format. A run keeps the model that it started with, also when you continue it later.

`compatible` is for every server with OpenAI's Chat Completions interface, for example LiteLLM:

```dotenv
MARKET_ANALYST_PROVIDER=compatible
MARKET_ANALYST_BASE_URL=http://localhost:4000/v1
MARKET_ANALYST_API_KEY=the-key-of-your-gateway
MARKET_ANALYST_MODEL=research-model
```

Your OpenAI key is never sent to this server.

The requests to Claude are tested against Anthropic's documentation of December 2026 and a local stand-in server, not
against the real service. For a short test with a real model and Yahoo Finance, run
`uv run python scripts/live_smoke.py --mode flash`, or `--mode deep`. It costs money and needs no Tavily key.

## Where a run is saved

PostgreSQL is the default. With `HOT_MEMORY_PROVIDER=redis` the runs are saved in Redis. If the database is not
available, the command stops with an error. `--no-persist` works without a database.

To encrypt saved runs in PostgreSQL, set `CHECKPOINT_ENCRYPTION_KEY` to 32 random bytes in Base64:

```bash
uv run python -c "import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())"
```

If you lose the key, you cannot read the runs. There is no command that changes the key. Redis does not support this
encryption, so the program refuses the combination.

Published reports are JSON files in `memory/documents/research/`, one file for each report. They are not encrypted.

Each trade is written to `.idempotency/operations.sqlite3` before it runs, and its result after it. If the process is
killed in between, the record says `pending` and the trade is never repeated. Check the result yourself.

## Run jobs from a queue

```bash
make queue-push    # writes one flash job to the Redis stream market_analyst:runs
make worker        # runs jobs until you press Ctrl+C; it finishes the current job first
```

You can start several workers on one computer. If a worker is killed, another one takes its job after 60 seconds and
repeats only the unfinished step. After three failed attempts the job and its error move to the stream
`market_analyst:runs:dead`. A worker never approves a report.

## User profile

The profile changes the recommendation: the call that writes the draft reads it.

```bash
uv run market-analyst --set-profile --risk-tolerance conservative --horizon long
```

It is stored in Qdrant under the user ID (`--user-id`, by default `default`) and expires after 365 days. The program
finds a profile only by the exact ID. `LongTermMemory` in `memory/long.py` has methods to delete one profile or all
expired ones. In your own code, `AgentHarness` uses a default profile until you pass
`profile_loader=get_long_term_memory().get_profile`.

## Let the agent calculate

The model can write a short Python program, for example for a growth rate. It runs in a new container
without network, files or your keys, with 128 MB of memory and at most 10 seconds. Download the image once:

```bash
docker pull python:3.13-alpine@sha256:2dafa4c95926379dcc636436837cce19e084c7c42cf65f141e011529febca06e
```

Without Docker or without this image the tool returns an error and nothing runs. `MARKET_ANALYST_SANDBOX_IMAGE` selects
another image. If the application itself runs in Docker, it cannot start this container, and calculations fail.

## MCP server

The server offers the five data tools to other programs, for example to Claude Desktop: price snapshot, price history,
financial statements, news and competitors. It has no tool for trades or calculations. The agent itself does not use it.

```bash
uv run python -m market_analyst.mcp_server    # over stdio; the client starts this command
make mcp-up                                   # over HTTP in Docker, on http://localhost:8765/mcp
```

For HTTP, set `MCP_HTTP_TOKEN` to a random value of at least 32 characters. Every request needs the header
`Authorization: Bearer <token>`. Everyone with the token can use your Tavily key through the server.

## Traces and metrics

`make observability-up` starts Grafana on http://localhost:3000, with Tempo for traces and Prometheus for metrics. With
this setting every run sends a trace with one entry for each model call and tool call:

```dotenv
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
```

`METRICS_ENABLED=true` counts tokens, tool calls, tool errors and durations on port 9464. The dashboard shows only the
application container (`make docker-up`). These numbers report what a run has used; they do not stop it.

Fixed limits stop a run: 90 seconds and 4,096 output tokens for each request (20,000 for Claude, because its thinking
counts), 20 steps in a plan, and 10 rounds of model and tool in a research step.

## The application in Docker

`make docker-build` builds the image, and `make docker-up` starts the browser page with the databases. The ports are
open only on your computer. Docker volumes keep the runs, the published reports and the record of trades.
