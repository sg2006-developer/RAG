"""Measure per-query retrieval latency: original approach vs the precomputed index.

Original app.py rebuilt the matrix with np.vstack on every request and then
called sklearn's cosine_similarity. The service now normalises once at start-up
and does a single matrix-vector product + argpartition.

    python scripts/benchmark_search.py [embeddings.joblib] [--runs 50]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag_service.store import EmbeddingStore  # noqa: E402


def original(df, q, k):
    all_emb = np.vstack(df["embedding"].values)
    try:
        from sklearn.metrics.pairwise import cosine_similarity

        sims = cosine_similarity(all_emb, [q]).flatten()
    except ImportError:
        sims = (all_emb @ q) / (np.linalg.norm(all_emb, axis=1) * np.linalg.norm(q))
    return sims.argsort()[::-1][:k]


def timeit(fn, runs):
    out = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t) * 1000)
    return statistics.median(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", nargs="?", default="embeddings.joblib")
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("-k", type=int, default=6)
    a = p.parse_args()
    store = EmbeddingStore.load(a.path)
    rng = np.random.default_rng(0)
    q = store.matrix[rng.integers(len(store))] + rng.normal(0, 0.01, store.dim).astype(np.float32)

    old = original(store.df, q, a.k)
    new = [store.df.index[store.df["text"] == h.text][0] for h in store.search(q, a.k)]
    assert list(old) == list(new), "both methods must return the same top-k"

    t_old = timeit(lambda: original(store.df, q, a.k), a.runs)
    t_new = timeit(lambda: store.search(q, a.k), a.runs)
    print(f"chunks={len(store)} dim={store.dim} k={a.k} runs={a.runs}")
    print(f"original (vstack + cosine per query): {t_old:8.2f} ms median")
    print(f"precomputed normalised index        : {t_new:8.2f} ms median")
    print(f"speed-up: {t_old / t_new:.1f}x")


if __name__ == "__main__":
    main()
