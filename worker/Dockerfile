FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libcairo2-dev \
    pkg-config \
    gcc \
    espeak-ng \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml /app/
COPY schemas/ /app/schemas/
COPY security/ /app/security/
COPY core/ /app/core/
COPY engines/ /app/engines/
COPY integrations/ /app/integrations/
COPY worker/ /app/worker/

RUN pip install --upgrade pip && \
    pip install . && \
    pip install kokoro soundfile

RUN useradd -m -u 1000 storyland
USER storyland

EXPOSE 7860
CMD ["uvicorn", "worker.app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
