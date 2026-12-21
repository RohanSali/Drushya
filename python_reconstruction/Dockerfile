FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

ENV PYTHONUNBUFFERED=1 \
    DRUSHYA_INGEST_HOST=0.0.0.0 \
    DRUSHYA_INGEST_PORT=8765 \
    DRUSHYA_API_HOST=0.0.0.0 \
    DRUSHYA_API_PORT=8080 \
    DRUSHYA_ENABLE_SEMANTICS=0

EXPOSE 8765 8080

HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=6 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)"

CMD ["python", "service.py"]
