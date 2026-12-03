"""If the configured Ollama model is not installed, use one that is, instead of failing every turn."""
import httpx

from app.engines.llm.brain import OllamaBrain


def _fake_ollama(monkeypatch, installed):
    calls = []

    def post(url, json=None, timeout=None):
        calls.append(json["model"])
        req = httpx.Request("POST", url)
        if json["model"] not in installed:
            return httpx.Response(404, json={"error": "model not found"}, request=req)
        return httpx.Response(200, json={"message": {"content": '{"reply": "Hi there"}'}}, request=req)

    def get(url, timeout=None):
        return httpx.Response(200, json={"models": [{"name": m} for m in installed]}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", get)
    return calls


def test_warm_up_switches_to_installed_model(monkeypatch):
    _fake_ollama(monkeypatch, ["llama3.1:8b"])
    b = OllamaBrain("http://localhost:11434", "qwen2.5:7b")
    ok, msg = b.warm_up()
    assert ok and b.model == "llama3.1:8b" and "qwen2.5:7b" in msg


def test_respond_switches_on_404(monkeypatch):
    _fake_ollama(monkeypatch, ["llama3.1:8b"])
    b = OllamaBrain("http://localhost:11434", "qwen2.5:7b")
    assert b.respond("sys", [{"role": "user", "content": "hello"}])["reply"] == "Hi there"
    assert b.model == "llama3.1:8b"


def test_nothing_installed_still_reports_clearly(monkeypatch):
    _fake_ollama(monkeypatch, [])
    ok, msg = OllamaBrain("http://localhost:11434", "qwen2.5:7b").warm_up()
    assert not ok and "ollama pull qwen2.5:7b" in msg