FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENGRAM_MODEL_ID=Qwen/Qwen2.5-3B \
    ENGRAM_VAULT_DIR=/data/vaults

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY backend ./backend

RUN pip install --no-cache-dir ".[serve]"

VOLUME ["/data/vaults", "/root/.cache/huggingface"]
EXPOSE 8000

CMD ["engram", "serve", "--host", "0.0.0.0", "--port", "8000"]
