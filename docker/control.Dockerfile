FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv/fl
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.8.0 torchvision==0.23.0
COPY pyproject.toml alembic.ini ./
COPY app app
COPY worker worker
COPY src src
COPY migrations migrations
COPY configs configs
RUN pip install --no-cache-dir ".[server]" && useradd --create-home fl
USER fl
CMD ["uvicorn", "app.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
