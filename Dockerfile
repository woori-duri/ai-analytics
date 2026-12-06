FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt pyproject.toml ./
COPY src/ ./src/

# Keep the source layout so model paths resolve to /app/artifacts.
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --no-deps -e .

COPY artifacts/ ./artifacts/

RUN useradd --system --uid 10001 appuser
USER appuser

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "analytics.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
