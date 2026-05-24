FROM python:3.12 AS builder
WORKDIR /app

RUN apt update && apt install -y --no-install-recommends \
    gcc \
    g++ \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip wheel --no-cache-dir --no-deps -r requirements.txt --wheel-dir /app/wheels

FROM python:3.12-slim

# Минимальные зависимости для opencv-python-headless
RUN apt update && apt install -y --no-install-recommends \
    libpq-dev \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/wheels /wheels

# Устанавливаем колеса, игнорируя ошибки
RUN pip install --no-cache-dir /wheels/* || true

# Переустанавливаем opencv-python-headless с правильными зависимостями
RUN pip install --no-cache-dir --force-reinstall opencv-python-headless

COPY model2.py best_efficientnet_b3.pth best.pt /app/

RUN addgroup --system app && adduser --system --group app && \
    chown -R app:app /app/

USER app
WORKDIR /app

CMD ["python3", "model2.py"]