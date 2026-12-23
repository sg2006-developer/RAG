# Interview notes: RAG video search

## 30-second pitch

"I built a retrieval-augmented generation service for a web-development video course. Whisper turns every video into timestamped transcript segments, and each segment is embedded with bge-m3 through Ollama. When a learner asks a question, I embed it, find the closest segments by cosine similarity, and have llama3.2 answer only from those segments, pointing to the exact video and timestamp. I precompute a normalised matrix, which brought retrieval from about 300 ms to 3 ms. It also keeps working when the LLM is down by falling back to BM25 keyword search. It's the search engine behind the course assistant in our LMS."

## Architecture walkthrough

1. **Ingestion (offline, `ingest/`):** ffmpeg extracts 16 kHz mono audio. Whisper produces segments with `start`, `end` and `text`. Segments can optionally be merged into N-second windows. Ollama embeds them in batches of 32, and the result is saved as a pandas DataFrame with joblib.
2. **Store (`store.py`):** at start-up all vectors are stacked into a float32 matrix and every row is divided by its norm. A search is `scores = M @ q_hat`, then `argpartition` for the top-k, then sorting only those k.
3. **Pipeline (`pipeline.py`):** embed the query (LRU-cached on the normalised text), retrieve, build the prompt, generate. Each failure has its own fallback.
4. **API (`api.py`):** Flask blueprint with input validation and 503s when the index is missing. `/api/search` is retrieval only, cheap and deterministic, so other services such as the LMS can use it without an LLM.
5. **Ops:** multi-stage Docker image that runs as a non-root user, has a HEALTHCHECK and uses gunicorn threads (one process, so the index sits in memory once).

## Design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| NumPy matrix, no vector DB | 7k × 1024 float32 is about 29 MB, and brute force is exact and takes ~3 ms | Would need FAISS or pgvector at around a million vectors |
| Normalise at load | Cosine becomes a dot product, and there's no per-request `vstack` (the original's 300 ms) | None at this size |
| `argpartition` | O(n) top-k selection | None |
| Segment-level chunks | Precise timestamps, which is the whole point of the product | Short chunks carry little context. `--window` lets you trade one for the other |
| BM25 fallback | The service stays useful when Ollama is down. Course text is full of exact keywords like "padding" | Lexical search misses synonyms |
| Skip generation after an embedding failure | Ollama is clearly unhealthy, so the user shouldn't wait for a second timeout | No LLM answer in that case |
| LRU cache of query embeddings | Learners repeat common questions, and each cache hit saves an Ollama round trip | Memory is bounded by `QUERY_CACHE_SIZE` |
| Prompt-injection guard | The question goes inside `<question>` tags with `<` and `>` stripped, and the system prompt says to treat it as a question only | Not bulletproof, but it raises the bar |
| Removed debug writes of prompt.txt and response.txt | They raced across concurrent requests and leaked user queries to disk | Less debug output, so logging replaces it |

## Likely questions

**Q: What is RAG, in one line?**
Retrieve relevant passages first, then have the LLM answer from them, so answers stay current and traceable to sources.

**Q: Why cosine similarity?**
Embedding models encode meaning in the direction of a vector, not its length. Cosine compares only direction. With unit-length vectors it equals the dot product, which is very fast in NumPy.

**Q: How do you pick k?**
Six chunks is about a minute of transcript, enough context for llama3.2's window without diluting it. It's configurable, and a proper evaluation set would let me tune it with recall@k.

**Q: How would you measure quality?**
Hand-label 50–100 questions with the video and time range that answers each one. Report recall@k (is a correct chunk in the top-k?), MRR, and timestamp error in seconds. Then compare chunk windows, embedding models and hybrid retrieval. For answers, use LLM-as-judge or human ratings for faithfulness to the sources.

**Q: Why not LangChain or LlamaIndex?**
The pipeline is about 100 lines: embed, dot product, prompt, generate. Writing it directly gave me full control over timeouts, fallbacks and caching, and I can explain every line. I'd consider a framework once there are multiple retrievers, re-rankers or agents.

**Q: Hallucinations?**
The prompt is grounded and says to answer only from the excerpts, sources are always returned to the UI, and there's an optional `MIN_SCORE` cut-off. A next step would be refusing when the best score is below a threshold.

**Q: How does this scale?**
The index is read-only, so you can run N replicas behind a load balancer. Ollama is the bottleneck, so run it on GPU nodes or swap in a hosted model. At much larger corpus sizes, use an ANN index (HNSW) and pre-filter by course.

**Q: Is loading a joblib file safe?**
It's a pickle, so a malicious file could run code. This service only loads its own index. A safer format would be `.npz` for the vectors plus parquet for the metadata.

## Real metrics

- 7,252 chunks, 18 videos, 1024-dim vectors (inspected from the index file)
- Retrieval median of 30 runs: **302.5 ms → 3.07 ms (~98×)**, with identical top-6 (`scripts/benchmark_search.py`)
- 47 tests passing, 93% coverage. Ollama, Whisper and ffmpeg are mocked.

There's no retrieval-accuracy number yet. Say so if asked, and describe the evaluation plan above.

## What I'd improve

1. A labelled evaluation set with recall@k in CI
2. Hybrid retrieval with reciprocal rank fusion, plus a cross-encoder re-ranker
3. Streaming tokens to the UI
4. A pickle-free index format, and pgvector once the corpus grows
