from .conftest import FakeLLM


def test_healthz_ok(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"] == "ok" and body["chunks"] == 12 and body["videos"] == 3


def test_healthz_deep_reports_ollama(make_client):
    r = make_client(FakeLLM(fail_embed=True)).get("/healthz?deep=1")
    assert r.get_json()["ollama"] is False


def test_healthz_degraded_without_index(make_client):
    r = make_client(store_override=None, embeddings_file="/nonexistent.joblib").get("/healthz")
    assert r.status_code == 503
    assert r.get_json()["status"] == "degraded"


def test_endpoints_503_without_index(make_client):
    c = make_client(store_override=None, embeddings_file="/nonexistent.joblib")
    assert c.post("/api/search", json={"query": "x"}).status_code == 503
    assert c.post("/api/chat", json={"query": "x"}).status_code == 503
    assert c.get("/api/videos").status_code == 503


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Course Assistant" in r.data


def test_videos(client):
    vids = client.get("/api/videos").get_json()["videos"]
    assert len(vids) == 3


def test_search(client):
    r = client.post("/api/search", json={"query": "html forms", "k": 2})
    assert r.status_code == 200
    body = r.get_json()
    assert len(body["results"]) == 2
    assert body["results"][0]["number"] == "7"
    assert body["videos"][0]["title"].startswith("Forms")


def test_search_video_filter(client):
    body = client.post("/api/search", json={"query": "padding", "k": 3, "video": "6"}).get_json()
    assert {r["number"] for r in body["results"]} == {"6"}


def test_chat_and_legacy_route(client):
    for path, key in (("/api/chat", "query"), ("/chat", "message")):
        r = client.post(path, json={key: "padding?"})
        assert r.status_code == 200
        body = r.get_json()
        assert body["answer"] and body["sources"][0]["number"] == "18"
        assert "retrieval" in body["timings_ms"]


def test_video_links_when_base_configured(make_client):
    c = make_client(video_url_base="https://example.com/v/")
    src = c.post("/api/search", json={"query": "padding", "k": 1}).get_json()["results"][0]
    assert src["video_link"].startswith("https://example.com/v/18#t=")


def test_chat_degrades_when_generation_fails(make_client):
    body = make_client(FakeLLM(fail_generate=True)).post("/api/chat", json={"query": "seo"}).get_json()
    assert body["degraded"] is True and "Video 6" in body["answer"]


def test_embedding_outage_falls_back_to_keyword_search(make_client):
    body = make_client(FakeLLM(fail_embed=True)).post("/api/chat", json={"query": "padding"}).get_json()
    assert body["retrieval"] == "keyword" and body["degraded"] is True
    assert body["sources"][0]["number"] == "18"


def test_embedding_outage_503_when_fallback_disabled(make_client):
    r = make_client(FakeLLM(fail_embed=True), lexical_fallback=False).post("/api/chat", json={"query": "seo"})
    assert r.status_code == 503
    assert "unavailable" in r.get_json()["error"]
    r = make_client(FakeLLM(fail_embed=True), lexical_fallback=False).post("/api/search", json={"query": "seo"})
    assert r.status_code == 503


def test_validation(client):
    assert client.post("/api/search", data="nope", content_type="text/plain").status_code == 400
    assert client.post("/api/search", json=[1]).status_code == 400
    assert client.post("/api/search", json={"query": "   "}).status_code == 400
    assert client.post("/api/search", json={"query": "x" * 501}).status_code == 400
    assert client.post("/api/search", json={"query": "x", "k": 0}).status_code == 400
    assert client.post("/api/search", json={"query": "x", "k": 100}).status_code == 400
    assert client.post("/api/search", json={"query": "x", "k": True}).status_code == 400


def test_stats_counts_cache(client):
    client.post("/api/search", json={"query": "seo"})
    client.post("/api/search", json={"query": "seo"})
    assert client.get("/api/stats").get_json()["query_cache"] == {"hits": 1, "misses": 1}
