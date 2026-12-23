import joblib
import numpy as np
import pytest

from rag_service.store import EmbeddingStore, StoreError, group_by_video

from .conftest import topic_vec


def test_matrix_is_unit_normalised(store):
    assert np.allclose(np.linalg.norm(store.matrix, axis=1), 1.0, atol=1e-5)
    assert store.matrix.dtype == np.float32


def test_search_ranks_matching_topic_first(store):
    hits = store.search(topic_vec("padding"), k=4)
    assert len(hits) == 4
    assert all(h.number == "18" for h in hits)
    assert [h.score for h in hits] == sorted([h.score for h in hits], reverse=True)


def test_search_matches_bruteforce_cosine(store, frame):
    q = np.array(topic_vec("forms", noise=0.3, seed=7))
    m = np.vstack(frame["embedding"].values)
    expected = (m @ q) / (np.linalg.norm(m, axis=1) * np.linalg.norm(q))
    top = np.argsort(-expected)[:5]
    hits = store.search(q, k=5)
    assert [h.text for h in hits] == frame.iloc[top]["text"].tolist()
    assert np.allclose([h.score for h in hits], expected[top], atol=1e-5)


def test_search_respects_min_score_and_video_filter(store):
    assert store.search(topic_vec("padding"), k=12, min_score=0.9)
    assert all(h.score >= 0.9 for h in store.search(topic_vec("padding"), k=12, min_score=0.9))
    hits = store.search(topic_vec("padding"), k=3, video="7")
    assert hits and all(h.number == "7" for h in hits)


def test_k_larger_than_store_and_zero_query(store):
    assert len(store.search(topic_vec("seo"), k=999, min_score=-1.0)) == len(store)
    assert store.search([0.0] * store.dim) == []


def test_dimension_mismatch_raises(store):
    with pytest.raises(ValueError):
        store.search([1.0, 0.0])


def test_missing_columns_rejected(frame):
    with pytest.raises(StoreError):
        EmbeddingStore(frame.drop(columns=["embedding"]))


def test_load_roundtrip_and_errors(tmp_path, frame):
    path = tmp_path / "e.joblib"
    joblib.dump(frame, path)
    assert len(EmbeddingStore.load(path)) == len(frame)

    with pytest.raises(StoreError, match="not found"):
        EmbeddingStore.load(tmp_path / "nope.joblib")

    lfs = tmp_path / "lfs.joblib"
    lfs.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n")
    with pytest.raises(StoreError, match="LFS"):
        EmbeddingStore.load(lfs)

    bad = tmp_path / "bad.joblib"
    joblib.dump([1, 2, 3], bad)
    with pytest.raises(StoreError, match="DataFrame"):
        EmbeddingStore.load(bad)


def test_videos_listing(store):
    vids = store.videos()
    assert [v["number"] for v in vids] == ["6", "7", "18"]
    assert all(v["chunks"] == 4 for v in vids)


def test_group_by_video(store):
    groups = group_by_video(store.search(topic_vec("padding", noise=0.4, seed=3), k=8))
    assert groups[0]["number"] == "18"
    assert groups[0]["timestamps"] == sorted(groups[0]["timestamps"])


def test_keyword_search(store):
    hits = store.keyword_search("where are html forms explained?", k=3)
    assert hits and all(h.number == "7" for h in hits)
    assert hits[0].score == 1.0
    assert store.keyword_search("zzz qqq") == []
    assert all(h.number == "18" for h in store.keyword_search("padding", k=2, video="18"))
