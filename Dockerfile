FROM python:3.15-slim-trixie AS builder

COPY --from=ghcr.io/astral-sh/uv:0.11.17 /uv /uvx /bin/

# ckzg (web3 -> eth-account) has no cp315 wheel yet, so it builds from sdist
# and needs a compiler here; drop this once ckzg ships cp315 wheels, the final
# stage stays without a compiler
# hadolint ignore=DL3008
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc libc6-dev make && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock ./

ARG DEV=false
# avoid symlinks that break when copying the venv between stages
ENV UV_LINK_MODE=copy
# install outside /app so a local volume mount can't shadow the venv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
RUN if [ "$DEV" = "true" ]; then \
      uv sync --locked; \
    else \
      uv sync --locked --no-dev; \
    fi

FROM python:3.15-slim-trixie AS final

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY . /app

# venv binaries first so `python` resolves to the synced environment
ENV PATH="/opt/venv/bin:${PATH}"

CMD ["python", "main.py"]
