FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && chown 1000:1000 /app

COPY --chown=1000:1000 main.py modeling.py evaluate.py train_model.py index.html ./
COPY --chown=1000:1000 data/processed/region_1_2013-11_hourly.csv data/processed/

USER 1000:1000
RUN python train_model.py

EXPOSE 7860
CMD ["sh", "-c", "exec python -m uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
