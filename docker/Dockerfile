FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.26 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src/ src/
COPY skills/ skills/
RUN uv sync --frozen --no-dev

# A new volume takes its owner from the folder in the image, so the three folders must exist here.
RUN useradd -m analyst && mkdir -p workspaces memory .idempotency && chown -R analyst /app
USER analyst
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860')" || exit 1

CMD ["python", "-m", "market_analyst.app"]
