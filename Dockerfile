# syntax=docker/dockerfile:1
# ---- build stage: resolve wheels once, keep compilers out of the final image
FROM python:3.12-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---- runtime stage
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=5000
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=builder /install /usr/local
COPY rag_service ./rag_service
COPY templates ./templates
COPY static ./static
COPY app.py ./
# The 67 MB index ships in the image so `docker run` works out of the box;
# mount a different file over /app/embeddings.joblib to serve another course.
COPY embeddings.joblib ./
USER app
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:5000/healthz').status==200 else 1)"
# Threads (not processes) so the in-memory index is loaded once.
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 8 --timeout 150 app:app"]
