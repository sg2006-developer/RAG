import numpy as np
import pandas as pd
import pytest

from rag_service import Settings, create_app
from rag_service.llm import LLMError
from rag_service.store import EmbeddingStore

DIM = 8

# Each "topic" owns one axis of the embedding space, so a query about a topic
# is (nearly) parallel to that topic's chunks and orthogonal to the rest.
TOPICS = {
    "padding": (0, "18", "CSS Box Model - Margin, Padding & Borders"),
    "forms": (1, "7", "Forms and input tags in HTML"),
    "seo": (2, "6", "SEO and Core Web Vitals in HTML"),
}


def topic_vec(topic: str, noise: float = 0.0, seed: int = 0) -> list[float]:
    v = np.zeros(DIM)
    v[TOPICS[topic][0]] = 1.0
    if noise:
        v += np.random.default_rng(seed).normal(0, noise, DIM)
    return v.tolist()


@pytest.fixture
def frame() -> pd.DataFrame:
    rows = []
    for t_idx, (topic, (_, number, title)) in enumerate(TOPICS.items()):
        for j in range(4):
            rows.append(
                {
                    "number": number,
                    "title": title,
                    "start": 60.0 * j,
                    "end": 60.0 * j + 5,
                    "text": f"{topic} explained part {j}",
                    "chunk_id": j,
                    "embedding": topic_vec(topic, noise=0.05, seed=t_idx * 10 + j),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def store(frame) -> EmbeddingStore:
    return EmbeddingStore(frame)


class FakeLLM:
    """Stands in for Ollama: keyword -> topic vector, canned generation."""

    def __init__(self, fail_embed=False, fail_generate=False):
        self.fail_embed = fail_embed
        self.fail_generate = fail_generate
        self.embed_calls = 0
        self.prompts: list[str] = []

    def embed(self, texts):
        self.embed_calls += 1
        if self.fail_embed:
            raise LLMError("ollama down")
        out = []
        for t in texts:
            topic = next((k for k in TOPICS if k in t.lower()), "seo")
            out.append(topic_vec(topic))
        return out

    def generate(self, prompt):
        self.prompts.append(prompt)
        if self.fail_generate:
            raise LLMError("generation timeout")
        return "Watch video 18 at 0:00."

    def ping(self):
        return not self.fail_embed


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def make_client(store):
    def _make(llm=None, store_override=..., **settings):
        app = create_app(
            Settings(**settings),
            store=store if store_override is ... else store_override,
            llm=llm or FakeLLM(),
        )
        app.config["TESTING"] = True
        return app.test_client()

    return _make


@pytest.fixture
def client(make_client, llm):
    return make_client(llm)
