# Minimal rootless container image with tini as PID 1 to reap child MCP subprocesses cleanly.
FROM python:3.12-slim

ARG INSTALL_SERVER=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

# tini acts as PID 1 so stdio MCP child processes never accumulate as zombies
RUN apt-get update \
    && apt-get install -y --no-install-recommends tini \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY examples ./examples
COPY tests ./tests

RUN if [ "$INSTALL_SERVER" = "1" ]; then \
      pip install --no-cache-dir ".[server]"; \
    fi \
    && chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "-m", "examples.demo_e2e"]
