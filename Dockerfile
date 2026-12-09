FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

COPY app/ ./app/
COPY artifacts/champion/ ./artifacts/champion/
COPY artifacts/batch_stats.json ./artifacts/batch_stats.json

RUN mkdir -p /app/artifacts \
    && chown -R nobody:nogroup /app

USER nobody

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]