ARG BUILD_FROM=python:3.12-slim
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY config.yaml /app/config.yaml
COPY app /app/app
COPY worker_pkg /app/worker_pkg
COPY run.sh /app/run.sh
RUN chmod +x /app/run.sh

EXPOSE 8099 8767
CMD ["/app/run.sh"]
