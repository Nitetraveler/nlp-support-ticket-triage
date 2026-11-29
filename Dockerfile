FROM python:3.10-slim-bookworm

LABEL org.opencontainers.image.title="Northwind Ticket Triage API" \
      org.opencontainers.image.authors="Tariq Hussain" \
      org.opencontainers.image.version="1.1"

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    MODEL_DIR=/app/models \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

COPY requirements-api.txt .

RUN python -m pip install --upgrade pip==24.3.1 \
 && python -m pip install --index-url https://pypi.org/simple \
    filelock typing-extensions sympy==1.13.1 networkx jinja2 fsspec \
 && python -m pip install --no-deps torch==2.2.2+cpu \
    --index-url https://download.pytorch.org/whl/cpu \
 && python -m pip install --index-url https://pypi.org/simple \
    -r requirements-api.txt \
 && python -m pip check

COPY app.py .
COPY models/ models/

RUN useradd --create-home appuser \
 && chown -R appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
