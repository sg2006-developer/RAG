"""Retrieve-then-generate pipeline."""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from threading import Lock

from .llm import LLMError, OllamaClient
from .prompt import build_prompt, fallback_answer
from .store import EmbeddingStore, Hit, group_by_video

log = logging.getLogger(__name__)


class LRUCache:
    """Tiny thread-safe LRU for query embeddings (repeat questions skip Ollama)."""

    def __init__(self, maxsize: int = 256):
        self.maxsize = maxsize
        self._data: OrderedDict = OrderedDict()
        self._lock = Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key):
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                self.hits += 1
                return self._data[key]
            self.misses += 1
            return None

    def put(self, key, value) -> None:
        if self.maxsize <= 0:
            return
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)


class RAGPipeline:
    """Embed the query, find the closest transcript chunks, ask the LLM to answer from them.

    Failure handling (each step degrades instead of erroring):
    - embedding model down  -> BM25 keyword search over the same chunks
    - generation model down -> extractive answer listing the matched timestamps
    """

    def __init__(
        self,
        store: EmbeddingStore,
        llm: OllamaClient,
        *,
        top_k: int = 6,
        min_score: float = 0.0,
        course: str = "web development",
        video_url_base: str = "",
        cache_size: int = 256,
        lexical_fallback: bool = True,
    ):
        self.store = store
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
        self.course = course
        self.video_url_base = video_url_base
        self.lexical_fallback = lexical_fallback
        self.cache = LRUCache(cache_size)

    def embed_query(self, query: str) -> list[float]:
        key = " ".join(query.lower().split())
        vec = self.cache.get(key)
        if vec is None:
            vec = self.llm.embed([query])[0]
            self.cache.put(key, vec)
        return vec

    def retrieve(self, query: str, k: int | None = None, video: str | None = None) -> tuple[list[Hit], str]:
        """Return (hits, mode) where mode is 'semantic' or 'keyword'."""
        k = k or self.top_k
        try:
            vec = self.embed_query(query)
        except LLMError as e:
            if not self.lexical_fallback:
                raise
            log.warning("embedding failed, falling back to BM25 keyword search: %s", e)
            return self.store.keyword_search(query, k=k, video=video), "keyword"
        return self.store.search(vec, k=k, min_score=self.min_score, video=video), "semantic"

    def _sources(self, hits: list[Hit]) -> list[dict]:
        return [h.to_dict(self.video_url_base) for h in hits]

    def search(self, query: str, k: int | None = None, video: str | None = None) -> dict:
        t0 = time.perf_counter()
        hits, mode = self.retrieve(query, k, video)
        return {
            "query": query,
            "retrieval": mode,
            "results": self._sources(hits),
            "videos": group_by_video(hits),
            "timings_ms": {"total": round((time.perf_counter() - t0) * 1000, 1)},
        }

    def answer(self, query: str, k: int | None = None) -> dict:
        t0 = time.perf_counter()
        hits, mode = self.retrieve(query, k)
        t1 = time.perf_counter()
        degraded = mode != "semantic"
        if degraded or not hits:
            # Ollama already failed once (or nothing matched): don't wait on another timeout.
            answer = fallback_answer(hits)
        else:
            try:
                answer = self.llm.generate(build_prompt(query, hits, self.course))
            except LLMError as e:
                log.warning("generation failed, using retrieval-only fallback: %s", e)
                answer = fallback_answer(hits)
                degraded = True
        t2 = time.perf_counter()
        return {
            "answer": answer,
            "sources": self._sources(hits),
            "videos": group_by_video(hits),
            "retrieval": mode,
            "degraded": degraded,
            "timings_ms": {
                "retrieval": round((t1 - t0) * 1000, 1),
                "generation": round((t2 - t1) * 1000, 1),
            },
        }
