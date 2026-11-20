FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VISIONEXTRACT_PUBLIC_DEPLOYMENT_MODE=true \
    VISIONEXTRACT_DEBUG=false

WORKDIR /app

# OpenCV & EasyOCR runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY alembic.ini .
COPY src/ ./src/
COPY backend/ ./backend/
COPY checkpoints/ ./checkpoints/

RUN mkdir -p /app/storage/videos /app/storage/frames /app/storage/crops /app/storage/cutouts_rgba /app/storage/masks /app/storage/exports /app/outputs/verification

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
