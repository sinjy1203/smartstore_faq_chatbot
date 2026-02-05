### builder ###
FROM python:3.12-slim AS builder
WORKDIR /app
RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock README.md ./
RUN pip install --no-cache-dir uv
RUN uv sync --frozen --no-dev

### runtime ###
FROM python:3.12-slim
RUN pip install --no-cache-dir uv
WORKDIR /app
COPY --from=builder /app /app
COPY src ./src
EXPOSE 8000
CMD ["uv", "run", "python", "-m", "src.main"]
