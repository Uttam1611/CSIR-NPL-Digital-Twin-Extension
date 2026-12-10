# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# Set WITH_ML=1 to bake in onnxruntime + scikit-learn for the trained ensemble.
ARG WITH_ML=0
COPY requirements.txt requirements-ml.txt ./
RUN if [ "$WITH_ML" = "1" ]; then pip install -r requirements-ml.txt; else pip install -r requirements.txt; fi

COPY app ./app
COPY sql ./sql

RUN useradd --create-home --uid 10001 twin && chown -R twin /app
USER twin

ENV PORT=8000 DT_ENV=production DT_LOG_JSON=true
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=2)"
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers"]
