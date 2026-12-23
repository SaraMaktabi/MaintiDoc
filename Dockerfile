# Image unique de MaintiDoc : API, serveur MCP, interface Streamlit et bot Telegram.
# Le service lancé est choisi par la commande (voir docker-compose.yml).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/models/huggingface \
    TESSERACT_CMD=/usr/bin/tesseract

# OCR (français + anglais) et curl pour les contrôles de santé.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra tesseract-ocr-eng curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.10.7 /uv /usr/local/bin/uv

WORKDIR /app

# Dépendances d'abord (couche mise en cache tant que uv.lock ne change pas).
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Code de l'application. Les données, l'index et les secrets restent hors de l'image
# (volumes et variables d'environnement, voir .dockerignore).
COPY src ./src
COPY app ./app
COPY config ./config
COPY prompts ./prompts
COPY .streamlit ./.streamlit
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# Exécution sans privilèges root.
RUN useradd --create-home --uid 1000 maintidoc \
    && mkdir -p /app/data /app/chroma_db /app/logs /models \
    && chown -R maintidoc:maintidoc /app /models
USER maintidoc

EXPOSE 8080 8501 8000
CMD ["python", "-m", "maintidoc.main", "api", "--host", "0.0.0.0", "--port", "8080"]
