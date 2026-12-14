FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1" \
    && pip install "numpy>=1.26,<3" \
    && pip install "fastapi>=0.115" "uvicorn[standard]>=0.30" \
    && pip install -e . --no-deps
EXPOSE 10000
CMD ["sh", "-c", "uvicorn radin_ai.api:app --host 0.0.0.0 --port ${PORT:-10000}"]
