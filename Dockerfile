# Pure-CPU Python 3.13 execution runtime for AlphaGPT-Binance (ADR-0002).
# Installs ONLY core pure-CPU dependencies (no research extra, no GPU libraries).

FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ALPHAGPT_MODE=dry-run \
    ALPHAGPT_LEDGER_PATH=/state/dry_run.sqlite \
    ALPHAGPT_STORE_DIR=/data \
    ALPHAGPT_LOG_JSON=true

WORKDIR /app

# Create dedicated non-root user and writable state/data mount points.
RUN groupadd --system --gid 10001 alphagpt \
    && useradd --system --uid 10001 --gid alphagpt --home-dir /home/alphagpt --create-home --shell /usr/sbin/nologin alphagpt \
    && mkdir -p /state /data \
    && chown -R alphagpt:alphagpt /app /state /data

# Copy minimal package manifest and source, then install pure-CPU core package from official PyPI.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m pip install --no-cache-dir . \
    && rm -rf /root/.cache

VOLUME ["/state", "/data"]

USER alphagpt

STOPSIGNAL SIGTERM

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-m", "alphagpt_binance", "health", "--json"]

ENTRYPOINT ["python", "-m", "alphagpt_binance"]
CMD ["trade"]
