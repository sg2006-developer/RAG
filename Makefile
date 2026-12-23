PY ?= .venv/bin/python
IMAGE ?= rag-video-search

.PHONY: install dev test lint format run bench docker-build docker-run ingest

install:
	uv venv .venv && uv pip install --python $(PY) -r requirements-dev.txt

test:
	$(PY) -m pytest --cov=rag_service --cov=ingest

lint:
	$(PY) -m ruff check . && $(PY) -m ruff format --check .

format:
	$(PY) -m ruff format . && $(PY) -m ruff check --fix .

run:
	$(PY) app.py

bench:
	$(PY) scripts/benchmark_search.py

ingest:
	$(PY) -m ingest.build_index --videos videos --out embeddings.joblib

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm --cpus=2 -p 5000:5000 $(IMAGE)
