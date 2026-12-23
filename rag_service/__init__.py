"""Standalone RAG video-search service for course transcripts."""

from __future__ import annotations

import logging

from flask import Flask

from .config import Settings
from .llm import OllamaClient
from .pipeline import RAGPipeline
from .store import EmbeddingStore, StoreError

__all__ = ["create_app", "Settings"]
__version__ = "1.1.0"


def create_app(
    settings: Settings | None = None, *, store: EmbeddingStore | None = None, llm: OllamaClient | None = None
) -> Flask:
    """Application factory. `store`/`llm` can be injected (used by tests)."""
    settings = settings or Settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    app = Flask(__name__, static_folder="../static", template_folder="../templates")
    app.config["SETTINGS"] = settings
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

    llm = llm or OllamaClient(
        settings.ollama_base_url,
        settings.embed_model,
        settings.gen_model,
        settings.embed_timeout,
        settings.gen_timeout,
    )
    load_error = None
    if store is None:
        try:
            store = EmbeddingStore.load(settings.embeddings_file)
        except StoreError as e:
            # Start anyway so /healthz can report the problem instead of crash-looping.
            app.logger.error("embeddings not loaded: %s", e)
            load_error = str(e)

    app.extensions["rag"] = (
        RAGPipeline(
            store,
            llm,
            top_k=settings.top_k,
            min_score=settings.min_score,
            course=settings.course_name,
            video_url_base=settings.video_url_base,
            cache_size=settings.query_cache_size,
            lexical_fallback=settings.lexical_fallback,
        )
        if store is not None
        else None
    )
    app.extensions["rag_llm"] = llm
    app.extensions["rag_load_error"] = load_error

    from .api import bp

    app.register_blueprint(bp)
    return app
