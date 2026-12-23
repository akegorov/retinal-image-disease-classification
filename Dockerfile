FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.8.17 /uv /bin/uv
ENV UV_NO_CACHE=1 UV_SYSTEM_PYTHON=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-emit-project --no-hashes -o /tmp/all.txt -q \
    && uv export --frozen --no-dev --no-emit-project -o /tmp/base.txt -q \
        --prune torch --prune torchvision \
    && grep -E '^(torch|torchvision)==' /tmp/all.txt | sed 's/ ;.*//' > /tmp/torch.txt \
    && uv pip install -r /tmp/base.txt \
    && uv pip install -r /tmp/torch.txt --index-url https://download.pytorch.org/whl/cpu \
    && rm /tmp/*.txt

COPY alembic.ini ./
COPY migrations migrations
COPY src src
COPY app app

RUN useradd --create-home app
USER app

EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
