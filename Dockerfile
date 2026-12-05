# Small image: the default backend is scikit-learn only, so there is no CUDA
# and no model download. Build and full evaluation finish in well under a minute.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first so the layer is cached across source edits.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .

COPY data ./data
COPY scripts ./scripts

# A non-root user: nothing here needs to write outside /app.
RUN useradd --create-home --uid 10001 rag && chown -R rag:rag /app
USER rag

ENTRYPOINT ["ragevals"]
CMD ["ablation"]
