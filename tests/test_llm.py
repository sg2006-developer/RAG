import pytest
import requests

from rag_service.llm import LLMError, OllamaClient


class FakeResp:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status_code = status
        self.ok = status < 400

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


class FakeSession:
    def __init__(self, resp=None, exc=None):
        self.resp, self.exc, self.calls = resp, exc, []

    def post(self, url, json, timeout):
        self.calls.append((url, json, timeout))
        if self.exc:
            raise self.exc
        return self.resp

    def get(self, url, timeout):
        if self.exc:
            raise self.exc
        return self.resp


def client(session):
    return OllamaClient("http://ollama:11434/api/", "bge-m3", "llama3.2", 5, 9, session=session)


def test_embed_posts_to_ollama():
    s = FakeSession(FakeResp({"embeddings": [[0.1, 0.2]]}))
    assert client(s).embed(["hi"]) == [[0.1, 0.2]]
    url, body, timeout = s.calls[0]
    assert url == "http://ollama:11434/api/embed"
    assert body == {"model": "bge-m3", "input": ["hi"]} and timeout == 5


def test_generate_returns_text():
    s = FakeSession(FakeResp({"response": "  answer  "}))
    assert client(s).generate("p") == "answer"
    assert s.calls[0][1]["stream"] is False and s.calls[0][2] == 9


@pytest.mark.parametrize(
    "session",
    [
        FakeSession(exc=requests.ConnectionError("refused")),
        FakeSession(FakeResp({}, status=500)),
        FakeSession(FakeResp(ValueError("bad json"))),
        FakeSession(FakeResp({"embeddings": []})),
    ],
)
def test_embed_errors_become_llmerror(session):
    with pytest.raises(LLMError):
        client(session).embed(["hi"])


def test_empty_generation_is_error():
    with pytest.raises(LLMError):
        client(FakeSession(FakeResp({"response": ""}))).generate("p")


def test_ping():
    assert client(FakeSession(FakeResp({"models": []}))).ping() is True
    assert client(FakeSession(exc=requests.ConnectionError())).ping() is False
