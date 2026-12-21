FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY . /app/web_demo

ENV PYTHONUNBUFFERED=1 \
    WEB_DEMO_HOST=0.0.0.0 \
    WEB_DEMO_PORT=8000 \
    DRUSHYA_CORE_HTTP_URL=http://drushya-core:8080 \
    DRUSHYA_CORE_WS_URL=ws://drushya-core:8080

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=6s --start-period=20s --retries=6 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/status', timeout=5)"

CMD ["python", "web_demo/run.py"]
