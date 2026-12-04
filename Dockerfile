#checkov:skip=CKV_DOCKER_2: no server to probe, metrics are optional
# base images are pinned by digest, update tag and digest together by hand
FROM python:3.15-slim-trixie@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f /uv /uvx /bin/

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

FROM python:3.15-slim-trixie@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e AS final

RUN groupadd -g 10014 flare && \
    useradd -u 10014 -g flare -d /app -M -s /usr/sbin/nologin flare

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY . /app

# venv binaries first so `python` resolves to the synced environment
ENV PATH="/opt/venv/bin:${PATH}"

# the code stays root owned, the app runs unprivileged
USER flare

CMD ["python", "main.py"]
