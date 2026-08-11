ARG UV_IMAGE="ghcr.io/astral-sh/uv:0.11.19@sha256:b46b03ddfcfbf8f547af7e9eaefdf8a39c8cebcba7c98858d3162bd28cf536f6"
ARG PYTHON_IMAGE="python:3.11.15-slim-bookworm@sha256:d29f48a31a8b408ed19272ca1e7b10ebae13b240a27e862d3d4217c528e2e0c3"

FROM ${UV_IMAGE} AS uv
FROM ${PYTHON_IMAGE} AS portable

ARG SOURCE_REVISION="uncommitted"
LABEL org.opencontainers.image.title="agent-tool-reliability-portable" \
      org.opencontainers.image.revision="${SOURCE_REVISION}" \
      org.opencontainers.image.description="CPU-only clean-checkout portable verification image"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never

COPY --from=uv /uv /uvx /usr/local/bin/

RUN apt-get update \
    && apt-get install --yes --no-install-recommends procps=2:4.0.2-3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --locked --no-install-project --python /usr/local/bin/python

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/workspace/src \
    HOME=/tmp/agent-research \
    UV_OFFLINE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY --chown=65532:65532 . .
RUN mkdir --parents /tmp/agent-research \
    && chown 65532:65532 /workspace /tmp/agent-research

USER 65532:65532

RUN --network=none python scripts/check.py portable --offline

CMD ["python", "scripts/check.py", "portable", "--offline"]
