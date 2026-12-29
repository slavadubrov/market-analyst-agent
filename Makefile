.DEFAULT_GOAL := help
.PHONY: help setup demo run-trade run-analysis run run-ui worker queue-push \
	db-up db-down db-logs docker-build docker-up docker-down mcp-up mcp-down observability-up observability-down \
	format lint types scan test test-integration check

COMPOSE := docker compose -f docker/docker-compose.yml --env-file .env

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked dependencies
	uv sync --locked

# ---- Without an API key ---------------------------------------------------------

demo: ## Run the workflow with a fixed plan and a synthetic price
	uv run --locked python examples/offline.py

run-trade: ## Ask the policy about a $5,000 trade
	uv run --locked market-analyst --trade --action buy --ticker NVDA --amount 5000 --no-persist

# ---- Paid: sends requests to the model in .env ------------------------------------

run-analysis: db-up ## Paid: research NVDA, then wait for your approval
	uv run --locked market-analyst "Analyze NVDA stock"

run: db-up ## Paid: research NVDA, then propose a $1,000 trade
	uv run --locked market-analyst --combined "Analyze NVDA stock" --trade-amount 1000

run-ui: db-up ## The same in the browser, on http://127.0.0.1:7860
	uv run --locked python -m market_analyst.app

worker: db-up ## Paid: run the jobs of the queue until you press Ctrl+C
	OTEL_SERVICE_NAME=market-analyst-worker uv run --locked python -m market_analyst.runtime.worker

queue-push: ## Put one flash job into the queue
	uv run --locked python -c "from market_analyst.runtime.queue import push_run; print(push_run('Analyze NVDA stock', mode='flash'))"

# ---- Docker: needs a .env file ----------------------------------------------------

db-up: ## Start PostgreSQL, Qdrant and Redis
	$(COMPOSE) up -d --wait postgres qdrant redis

db-down: ## Stop them; the data stays
	$(COMPOSE) stop postgres qdrant redis

db-logs: ## Follow their logs
	$(COMPOSE) logs -f postgres qdrant redis

docker-build: ## Build the image of the application
	$(COMPOSE) build app

docker-up: ## Start the application and the databases
	$(COMPOSE) up -d

docker-down: ## Stop and remove the containers; the data stays
	$(COMPOSE) down

mcp-up: ## Start the MCP server on port 8765
	$(COMPOSE) --profile mcp up -d mcp-sidecar

mcp-down: ## Stop it
	$(COMPOSE) --profile mcp stop mcp-sidecar

observability-up: ## Start Grafana on port 3000, with traces and metrics
	$(COMPOSE) --profile observability up -d

observability-down: ## Stop all services, the databases included
	$(COMPOSE) --profile observability stop

# ---- Checks -----------------------------------------------------------------------

format: ## Sort imports, apply safe fixes, format
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint: ## Ruff
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types: ## Pyrefly
	@# Gradio writes the type stubs of its events when it is imported.
	GRADIO_ANALYTICS_ENABLED=False uv run --locked python -c "import gradio"
	uv run --locked pyrefly check

# Skylos needs mcp 1 and this project needs mcp 2, so it runs in its own environment.
scan: ## Skylos: secrets, security findings, vulnerable dependencies
	SKYLOS_NO_TELEMETRY=1 uvx skylos@5.13.0 . -a --gate --no-upload --no-clipboard --format concise

test: ## Unit tests
	uv run --locked pytest -q

test-integration: ## Tests that start containers; needs Docker
	uv run --locked pytest -q -m integration

check: lint types scan test ## Everything above except the integration tests
