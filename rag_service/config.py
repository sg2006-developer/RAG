"""Runtime configuration, read from environment variables (12-factor style)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    embeddings_file: str = field(default_factory=lambda: os.environ.get("EMBEDDINGS_FILE", "embeddings.joblib"))
    ollama_base_url: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/api").rstrip("/")
    )
    embed_model: str = field(default_factory=lambda: os.environ.get("EMBED_MODEL", "bge-m3"))
    gen_model: str = field(default_factory=lambda: os.environ.get("GEN_MODEL", "llama3.2"))
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 6))
    max_top_k: int = field(default_factory=lambda: _env_int("MAX_TOP_K", 20))
    min_score: float = field(default_factory=lambda: _env_float("MIN_SCORE", 0.0))
    embed_timeout: float = field(default_factory=lambda: _env_float("EMBED_TIMEOUT", 30))
    gen_timeout: float = field(default_factory=lambda: _env_float("GEN_TIMEOUT", 120))
    max_query_chars: int = field(default_factory=lambda: _env_int("MAX_QUERY_CHARS", 500))
    query_cache_size: int = field(default_factory=lambda: _env_int("QUERY_CACHE_SIZE", 256))
    # Optional base for clickable links, e.g. "https://youtube.com/watch?v=" or "/videos/".
    video_url_base: str = field(default_factory=lambda: os.environ.get("VIDEO_URL_BASE", ""))
    course_name: str = field(default_factory=lambda: os.environ.get("COURSE_NAME", "web development"))
    lexical_fallback: bool = field(
        default_factory=lambda: os.environ.get("LEXICAL_FALLBACK", "true").lower() in ("1", "true", "yes")
    )
    log_level: str = field(default_factory=lambda: os.environ.get("LOG_LEVEL", "INFO"))
