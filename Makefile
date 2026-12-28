.PHONY: setup install test format lint run check

# Default target
all: install

# Setup virtual environment
setup:
	uv sync --locked

# Install dependencies (syncs with uv.lock)
install:
	uv sync --locked

# Run tests
test: install
	uv run pytest

# Format code using ruff
format: install
	uv run ruff check --fix .
	uv run ruff format .

# Lint code using ruff
lint: install
	uv run ruff check .
	uv run ruff format --check .

# Run static type checking
type-check: install
	uv run mypy

# Run validation (lint + type-check + test)
check: lint type-check test

# Run the application (Analysis pipeline)
run-analysis: install db-up
	uv run python -m market_analyst.cli "Analyze NVDA stock"

# Run the trade workflow demo (Guardian policy layer)
run-trade: install db-up
	uv run python -m market_analyst.cli --trade --action buy --ticker NVDA --amount 5000

# Run the combined workflow demo (Full end-to-end)
run: install db-up
	uv run python -m market_analyst.cli --combined "Analyze NVDA stock" --trade-amount 1000

# Run the Gradio Web UI
run-ui: install db-up
	uv run python src/market_analyst/app.py

# Clean up
clean: docker-down
	rm -rf .venv
	rm -rf .cache
	rm -rf .pytest_cache
	rm -rf .mypy_cache
	rm -rf .ruff_cache
	rm -rf .coverages


# --- Docker / Database Operations ---

# Start databases (Postgres, Qdrant, Redis) in background
db-up:
	docker compose -f docker/docker-compose.yml --env-file .env up -d postgres qdrant redis

# Stop databases
db-down:
	docker compose -f docker/docker-compose.yml --env-file .env stop postgres qdrant redis

# View database logs
db-logs:
	docker compose -f docker/docker-compose.yml --env-file .env logs -f postgres qdrant redis

# Build application Docker image
docker-build:
	docker compose -f docker/docker-compose.yml --env-file .env build app

# Start all services (App + DBs)
docker-up:
	docker compose -f docker/docker-compose.yml --env-file .env up -d

# Stop all services (removes containers)
docker-down:
	docker compose -f docker/docker-compose.yml --env-file .env down

# --- Part 5: The Habitat -----------------------------------------------------

# Bring up the OTel Collector + Tempo + Loki + Prometheus + Grafana stack.
# Grafana lands on http://localhost:3000 with the "Market Analyst — Overview"
# dashboard preloaded.
observability-up:
	docker compose -f docker/docker-compose.yml --env-file .env --profile observability up -d

observability-down:
	docker compose -f docker/docker-compose.yml --env-file .env --profile observability stop

# Bring up the optional MCP server for external clients.
mcp-up:
	docker compose -f docker/docker-compose.yml --env-file .env --profile mcp up -d mcp-sidecar

mcp-down:
	docker compose -f docker/docker-compose.yml --env-file .env --profile mcp stop mcp-sidecar

# Run the queue worker locally (queue+worker+checkpoint DB shape).
# Producer side: queue-push or the push_run Python function.
# Consumer side: this loop.
worker: install db-up
	OTEL_SERVICE_NAME=market-analyst-worker uv run python -m market_analyst.runtime.worker

# Push a single test job onto the queue.
queue-push: install
	uv run python -c "from market_analyst.runtime.queue import push_run; print(push_run('Analyze NVDA stock', mode='flash'))"

.PHONY: types scan check

types:
	# Gradio generates the event method stubs on import.
	GRADIO_ANALYTICS_ENABLED=False uv run --locked python -c 'import gradio'
	uv run --locked pyrefly check

scan:
	SKYLOS_NO_TELEMETRY=1 uv run --locked --with skylos==5.12.0 skylos . -a --gate --no-upload --no-clipboard --format concise

check: types scan
