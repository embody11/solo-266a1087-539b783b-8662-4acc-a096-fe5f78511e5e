FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY scripts ./scripts
COPY weights ./weights

RUN useradd --system --uid 10001 appuser
# The image-bundled weights stay the read-only fast path, but a mounted
# WEIGHTS_DIR must be writable by the unprivileged user so startup repair
# (atomic temp-file write + rename, plus .weights.lock) can run.
RUN chown -R appuser:appuser /srv/weights
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
