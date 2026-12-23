"""Vector store over precomputed transcript-chunk embeddings.

The embeddings file is a pandas DataFrame (saved with joblib) with one row per
transcript chunk and the columns below. On load we stack every embedding into
one float32 matrix and L2-normalise it once, so a search is a single
matrix-vector product (cosine similarity == dot product of unit vectors).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("number", "title", "start", "end", "text", "embedding")
_LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"


class StoreError(RuntimeError):
    """The embeddings file is missing or malformed."""


@dataclass(frozen=True)
class Hit:
    number: str
    title: str
    start: float
    end: float
    text: str
    score: float

    def to_dict(self, video_url_base: str = "", snippet_chars: int = 300) -> dict:
        link = None
        if video_url_base:
            link = f"{video_url_base}{self.number}#t={int(self.start)}"
        return {
            "number": self.number,
            "title": self.title,
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "snippet": self.text.strip()[:snippet_chars],
            "score": round(self.score, 4),
            "video_link": link,
        }


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class EmbeddingStore:
    def __init__(self, df: pd.DataFrame):
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise StoreError(f"embeddings frame is missing columns: {missing}")
        if df.empty:
            raise StoreError("embeddings frame is empty")
        self.df = df.reset_index(drop=True)
        matrix = np.vstack(self.df["embedding"].to_numpy()).astype(np.float32)
        self.matrix = _normalise(matrix)
        self.dim = self.matrix.shape[1]
        self._bm25 = None

    @property
    def bm25(self):
        """Keyword index, built lazily the first time the fallback is needed."""
        if self._bm25 is None:
            from .lexical import BM25Index

            self._bm25 = BM25Index(self.df["text"].astype(str).tolist())
        return self._bm25

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, path: str | Path) -> EmbeddingStore:
        path = Path(path)
        if not path.exists():
            raise StoreError(f"embeddings file not found: {path}")
        with path.open("rb") as fh:
            if fh.read(len(_LFS_PREFIX)) == _LFS_PREFIX:
                raise StoreError(f"{path} is a Git LFS pointer; run `git lfs pull` to fetch the real file")
        # joblib uses pickle: only load files you created or trust.
        import joblib

        df = joblib.load(path)
        if not isinstance(df, pd.DataFrame):
            raise StoreError(f"expected a pandas DataFrame in {path}, got {type(df).__name__}")
        store = cls(df)
        log.info("loaded %d chunks (%d-dim) from %d videos", len(store), store.dim, store.num_videos)
        return store

    # ----------------------------------------------------------------- query
    def __len__(self) -> int:
        return len(self.df)

    @property
    def num_videos(self) -> int:
        return int(self.df["number"].nunique())

    def videos(self) -> list[dict]:
        grouped = self.df.groupby(["number", "title"], sort=False).agg(chunks=("text", "size"), duration=("end", "max"))
        out = [
            {"number": str(n), "title": str(t), "chunks": int(r.chunks), "duration": round(float(r.duration), 1)}
            for (n, t), r in grouped.iterrows()
        ]
        return sorted(out, key=lambda v: (len(v["number"]), v["number"]))

    def search(self, query_vec, k: int = 6, min_score: float = 0.0, video: str | None = None) -> list[Hit]:
        """Cosine-similarity search with a dense query vector."""
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"query has dim {q.shape[0]}, store has dim {self.dim}")
        norm = np.linalg.norm(q)
        if norm == 0:
            return []
        return self._top_k(self.matrix @ (q / norm), k, min_score, video)

    def keyword_search(self, query: str, k: int = 6, video: str | None = None) -> list[Hit]:
        """BM25 keyword search (fallback when no embedding is available)."""
        scores = self.bm25.scores(query)
        if not scores.any():
            return []
        # Scale to 0..1 so scores look comparable to cosine similarities in the UI.
        return self._top_k(scores / scores.max(), k, 1e-9, video)

    def _top_k(self, scores: np.ndarray, k: int, min_score: float, video: str | None) -> list[Hit]:
        if video is not None:
            mask = self.df["number"].astype(str).to_numpy() == str(video)
            scores = np.where(mask, scores, -np.inf)
        k = max(1, min(k, len(scores)))
        # argpartition is O(n); only the k winners get fully sorted.
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        hits = []
        for i in idx:
            s = float(scores[i])
            if not np.isfinite(s) or s < min_score:
                continue
            row = self.df.iloc[int(i)]
            hits.append(
                Hit(
                    number=str(row["number"]),
                    title=str(row["title"]),
                    start=float(row["start"]),
                    end=float(row["end"]),
                    text=str(row["text"]),
                    score=s,
                )
            )
        return hits


def group_by_video(hits: list[Hit]) -> list[dict]:
    """Collapse chunk hits into one entry per video, best score first."""
    groups: dict[str, dict] = {}
    for h in hits:
        g = groups.setdefault(h.number, {"number": h.number, "title": h.title, "best_score": h.score, "timestamps": []})
        g["best_score"] = max(g["best_score"], h.score)
        g["timestamps"].append(round(h.start, 2))
    for g in groups.values():
        g["timestamps"].sort()
        g["best_score"] = round(g["best_score"], 4)
    return sorted(groups.values(), key=lambda g: -g["best_score"])
