FROM python:3.12-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
RUN apt-get update && apt-get install -y --no-install-recommends procps \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --index-url "$TORCH_INDEX" torch==2.8.0 torchvision==0.23.0
WORKDIR /opt/texture
COPY pyproject.toml .
COPY src src
COPY app/config.py app/protocol.py app/
COPY worker worker
RUN pip install --no-cache-dir . && python -m worker --help
WORKDIR /app
CMD ["python", "-I", "-m", "worker", "--task", "/app/task.json"]
