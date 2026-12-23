"""HTTP API: JSON endpoints plus the chat UI."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, render_template, request

from . import __version__
from .llm import LLMError

bp = Blueprint("rag", __name__)


def _pipeline():
    return current_app.extensions.get("rag")


def _error(message: str, status: int):
    return jsonify({"error": message}), status


def _parse_query():
    """Validate the JSON body. Returns (query, k, video) or a Flask error response."""
    s = current_app.config["SETTINGS"]
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return None, _error("Request body must be a JSON object", 400)
    query = data.get("query", data.get("message", ""))
    if not isinstance(query, str) or not query.strip():
        return None, _error("'query' must be a non-empty string", 400)
    query = query.strip()
    if len(query) > s.max_query_chars:
        return None, _error(f"'query' must be at most {s.max_query_chars} characters", 400)
    k = data.get("k", s.top_k)
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= s.max_top_k:
        return None, _error(f"'k' must be an integer between 1 and {s.max_top_k}", 400)
    video = data.get("video")
    if video is not None:
        video = str(video)
    return (query, k, video), None


@bp.get("/")
def index():
    return render_template("chat.html")


@bp.get("/healthz")
def healthz():
    pipe = _pipeline()
    body = {"status": "ok" if pipe else "degraded", "version": __version__}
    if pipe:
        body.update(chunks=len(pipe.store), videos=pipe.store.num_videos, dim=pipe.store.dim)
    else:
        body["error"] = current_app.extensions.get("rag_load_error")
    if request.args.get("deep") == "1":
        body["ollama"] = current_app.extensions["rag_llm"].ping()
    return jsonify(body), 200 if pipe else 503


@bp.get("/api/videos")
def videos():
    pipe = _pipeline()
    if not pipe:
        return _error("Embeddings index not loaded", 503)
    return jsonify({"videos": pipe.store.videos()})


@bp.post("/api/search")
def search():
    """Semantic search only (no LLM generation): fast, cheap, deterministic."""
    pipe = _pipeline()
    if not pipe:
        return _error("Embeddings index not loaded", 503)
    parsed, err = _parse_query()
    if err:
        return err
    query, k, video = parsed
    try:
        return jsonify(pipe.search(query, k, video))
    except LLMError as e:
        current_app.logger.warning("embedding failed: %s", e)
        return _error("Embedding service unavailable", 503)


@bp.post("/api/chat")
@bp.post("/chat")  # backwards-compatible path used by the original UI
def chat():
    pipe = _pipeline()
    if not pipe:
        return _error("Embeddings index not loaded", 503)
    parsed, err = _parse_query()
    if err:
        return err
    query, k, _ = parsed
    try:
        return jsonify(pipe.answer(query, k))
    except LLMError as e:
        current_app.logger.warning("embedding failed: %s", e)
        return _error("Embedding service unavailable", 503)


@bp.get("/api/stats")
def stats():
    pipe = _pipeline()
    if not pipe:
        return _error("Embeddings index not loaded", 503)
    return jsonify({"query_cache": {"hits": pipe.cache.hits, "misses": pipe.cache.misses}})
