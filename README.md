# RAG Video Search: ask a course, get the exact video and timestamp

A retrieval-augmented generation service over course video transcripts. Ask "where is the CSS box model explained?" and it answers with the video number, title and timestamp, using Whisper transcripts, `bge-m3` embeddings and `llama3.2` through Ollama.

![Python](https://img.shields.io/badge/python-3.12-blue)
![Ollama](https://img.shields.io/badge/LLM-Ollama-purple)
![Docker](https://img.shields.io/badge/docker-ready-2496ED)

![Chat UI](docs/screenshots/chat-fallback.png)
*Screenshot taken without Ollama running, so it shows the keyword-search fallback (sources only, no LLM answer).*

> This is the search engine behind the course assistant in **[Learnova LMS](https://github.com/sg2006-developer/lms-python)**. The LMS can call this service (set `RAG_SERVICE_URL`) or run the same search in-process.

## Features

- **Semantic video search**: 7,252 transcript chunks from 18 web-development videos, 1024-dim `bge-m3` vectors
- **Grounded answers**: `llama3.2` answers only from the retrieved chunks and cites video and timestamp
- **Fast retrieval**: the matrix is L2-normalised once at start-up, so a query is one dot product plus `argpartition` (302 ms → 3 ms median vs the first version)
- **Graceful degradation**: if the embedding model is down it uses BM25 keyword search; if the LLM is down it returns an answer built from the matched timestamps
- **Query-embedding LRU cache**: repeat questions skip the Ollama embedding call
- **JSON API** with validation: `/api/search` (retrieval only), `/api/chat` (RAG), `/api/videos`, `/healthz`
- **Ingestion pipeline**: rebuild the index from raw videos with ffmpeg, Whisper and Ollama embeddings
- **Tests with mocked Ollama and Whisper**, ruff, GitHub Actions, multi-stage Docker image

## Tech stack

Python 3.12 · Flask · NumPy · pandas/joblib · Ollama (`bge-m3`, `llama3.2`) · OpenAI Whisper · ffmpeg · gunicorn · Docker · pytest · ruff

## How it works

```mermaid
flowchart LR
    subgraph Offline ingestion [ingest/]
        V[Course videos] -->|ffmpeg 16 kHz mono| A[WAV]
        A -->|Whisper| T[Timestamped segments]
        T -->|optional merge into N-second windows| C[Chunks]
        C -->|Ollama bge-m3| E[(embeddings.joblib)]
    end
    subgraph Online service [rag_service/]
        E --> S[EmbeddingStore<br/>normalised float32 matrix]
        E --> B[BM25 index<br/>built lazily]
        Q[Question] --> P[RAGPipeline]
        P -->|embed, LRU cached| O[Ollama]
        P --> S
        P -. embed failed .-> B
        P -->|grounded prompt| G[llama3.2]
        P --> R[answer + sources + timings]
    end
```

```mermaid
sequenceDiagram
    participant C as Client
    participant API as Flask /api/chat
    participant P as RAGPipeline
    participant O as Ollama
    participant S as EmbeddingStore
    C->>API: {"query": "...", "k": 6}
    API->>API: validate JSON, length, k range
    API->>P: answer(query, k)
    P->>O: embed (skipped if cached)
    alt embedding OK
        P->>S: matrix @ q, top-k
        P->>O: generate(prompt with chunks)
        alt generation OK
            O-->>P: answer text
        else timeout or error
            P->>P: extractive fallback
        end
    else Ollama unreachable
        P->>S: BM25 keyword search
        P->>P: extractive fallback (no 2nd timeout)
    end
    P-->>C: {answer, sources[], videos[], retrieval, degraded, timings_ms}
```

**In plain words:**
1. Each video's audio is transcribed by Whisper into short segments with start and end times.
2. Each segment becomes a 1024-number vector, its "meaning fingerprint", from `bge-m3`.
3. A question gets a vector the same way. Cosine similarity (the angle between vectors) finds the segments whose meaning is closest. Because every stored vector is pre-scaled to length 1, cosine similarity is just a dot product, and NumPy does all 7,252 in one call.
4. The 6 best segments go into a prompt that tells the LLM to answer only from them and to say which video and timestamp to watch.

## Getting started

### Prerequisites
- Python 3.12, [uv](https://github.com/astral-sh/uv) or pip
- Optional: [Ollama](https://ollama.com) with `ollama pull bge-m3 && ollama pull llama3.2`. Without it, search falls back to keywords.
- For ingestion only: ffmpeg on PATH and `pip install -r requirements-ingest.txt`

### Local setup
```bash
git clone https://github.com/sg2006-developer/RAG && cd RAG
make install          # .venv with runtime + dev deps
cp .env.example .env  # optional
make run              # http://localhost:5000
```

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `EMBEDDINGS_FILE` | `embeddings.joblib` | Index file (a pandas DataFrame saved with joblib) |
| `OLLAMA_BASE_URL` | `http://localhost:11434/api` | Ollama API |
| `EMBED_MODEL` / `GEN_MODEL` | `bge-m3` / `llama3.2` | Model names |
| `TOP_K` / `MAX_TOP_K` | `6` / `20` | Default and maximum chunks per query |
| `MIN_SCORE` | `0.0` | Drop hits below this cosine similarity |
| `EMBED_TIMEOUT` / `GEN_TIMEOUT` | `30` / `120` | Seconds |
| `MAX_QUERY_CHARS` | `500` | Input limit |
| `QUERY_CACHE_SIZE` | `256` | LRU entries for query embeddings |
| `LEXICAL_FALLBACK` | `true` | Use BM25 when embedding fails (otherwise 503) |
| `VIDEO_URL_BASE` | empty | Makes sources clickable: `{base}{number}#t={start}` |
| `COURSE_NAME` | `web development` | Used in the prompt |
| `LOG_LEVEL`, `PORT` | `INFO`, `5000` | |

### Run with Docker
```bash
make docker-build && make docker-run              # service on :5000, index baked in
docker compose --profile llm up -d                # + Ollama
docker compose exec ollama ollama pull bge-m3 && docker compose exec ollama ollama pull llama3.2
```

### Tests and benchmark
```bash
make test    # 47 tests, Ollama/Whisper/ffmpeg mocked, 93% coverage
make lint
make bench   # original vs precomputed retrieval latency on the real index
```

### Rebuild the index from your own videos
```bash
pip install -r requirements-ingest.txt
python -m ingest.build_index --videos ./videos --out embeddings.joblib \
    --whisper-model base --window 0      # --translate to get English; --window 30 to merge segments
```
Name files like `12_Semantic Tags.mp4`, so the number becomes the video number. Transcripts are cached in `.ingest_cache/`, so re-runs only re-embed.

## API reference

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/healthz` (`?deep=1` also pings Ollama) | | `{status, chunks, videos, dim}`, 503 if the index isn't loaded |
| GET | `/api/videos` | | `[{number, title, chunks, duration}]` |
| POST | `/api/search` | `{query, k?, video?}` | `{results[], videos[], retrieval, timings_ms}`, no LLM call |
| POST | `/api/chat` (also `/chat` with `message`) | `{query, k?}` | `{answer, sources[], videos[], retrieval, degraded, timings_ms}` |
| GET | `/api/stats` | | query-cache hit and miss counts |

```bash
curl -s localhost:5000/api/search -H 'Content-Type: application/json' -d '{"query":"css padding","k":3}'
```

### Continuous integration
The GitHub Actions workflow (ruff, pytest, Docker build + smoke test) is in `ci/github-actions.yml`. To turn it on, move it into place:
```bash
mkdir -p .github/workflows && git mv ci/github-actions.yml .github/workflows/ci.yml
```
It's kept outside `.github/workflows/` only because the token that pushed this branch couldn't write workflow files.

## Project structure
```
RAG/
├── app.py                 # entry point (gunicorn app:app)
├── rag_service/
│   ├── config.py          # env settings
│   ├── store.py           # EmbeddingStore: load, normalise, top-k, keyword search
│   ├── lexical.py         # BM25 fallback
│   ├── llm.py             # Ollama client (embed / generate / ping)
│   ├── prompt.py          # grounded prompt + fallback answer
│   ├── pipeline.py        # retrieve → generate, LRU cache, degradation
│   └── api.py             # Flask blueprint
├── ingest/                # ffmpeg → Whisper → chunks → embeddings
├── scripts/benchmark_search.py
├── templates/, static/    # chat UI
├── tests/
├── embeddings.joblib      # 7,252 × 1024 index (67 MB)
└── Dockerfile, docker-compose.yml, Makefile, ci/github-actions.yml
```

## Measured results
- Index: 7,252 chunks, 18 videos, 1024 dimensions
- Retrieval latency, top-6, median of 30 runs: **302.5 ms (original) → 3.07 ms (now), ~98× faster**, with identical top-k. Run `make bench`; it's a shared dev machine, so expect variance.
- Tests: 47 passing, 93% line coverage

## Deployment
- **Render, Railway or Fly:** deploy the Dockerfile and set `OLLAMA_BASE_URL` to an Ollama host. Health check path: `/healthz`.
- **EC2 or a VPS:** `docker compose --profile llm up -d`. Generation with llama3.2 on CPU is slow, so a GPU instance helps.
- The index ships in the image. To serve another course, mount a different file over `/app/embeddings.joblib`.

## Limitations
- `embeddings.joblib` is a pickle. Only load files you created, because unpickling can run code.
- Chunks are single Whisper segments, often one short sentence, which gives precise timestamps but little context per hit.
- There's no labelled evaluation set yet, so retrieval quality is only judged by eye.
- BM25 fallback scores are normalised per query and aren't comparable to cosine scores.

## Future work
- A labelled question → (video, time) set with recall@k / MRR tracked in CI
- Hybrid retrieval (vector + BM25 with reciprocal rank fusion) and a cross-encoder re-ranker
- Streaming responses; safer index format (`.npz` + parquet) instead of pickle
- pgvector or FAISS once the corpus grows past a few hundred thousand chunks
