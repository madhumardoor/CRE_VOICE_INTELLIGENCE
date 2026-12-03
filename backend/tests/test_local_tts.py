"""Free local voice endpoint. No model files needed: the engine is replaced by a fake."""
import pytest

from app.engines.tts import local_kokoro
from app.engines.tts.local_kokoro import KokoroEngine, TTSUnavailable


class FakeEngine:
    def __init__(self, ok=True):
        self.ok, self.calls = ok, []

    def status(self):
        return {"available": self.ok, "reason": "" if self.ok else "Run: pip install kokoro-onnx soundfile"}

    def synthesize(self, text, lang, voice, speed):
        if not self.ok:
            raise TTSUnavailable("Run: pip install kokoro-onnx soundfile")
        self.calls.append((text, lang, voice, speed))
        return b"RIFF....WAVEfake"


@pytest.fixture
def fake(monkeypatch):
    def install(ok=True):
        e = FakeEngine(ok)
        monkeypatch.setattr("app.api.v1.tts.get_engine", lambda: e)
        return e
    return install


def test_tts_needs_the_api_key(client):
    assert client.post("/api/v1/tts", json={"text": "hi"}, headers={"X-API-Key": "wrong"}).status_code == 401


def test_speech_returns_wav_with_the_voice_for_the_language(client, fake):
    e = fake()
    r = client.post("/api/v1/tts", json={"text": "Hello there.", "lang": "en", "speed": 1.2})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content.startswith(b"RIFF")
    client.post("/api/v1/tts", json={"text": "नमस्ते।", "lang": "hi"})
    assert e.calls[0][2] == "af_heart" and e.calls[1][2] == "hf_alpha"


def test_kannada_and_bad_input_are_rejected(client, fake):
    fake()
    assert client.post("/api/v1/tts", json={"text": "x", "lang": "kn"}).status_code == 422
    assert client.post("/api/v1/tts", json={"text": ""}).status_code == 422
    assert client.post("/api/v1/tts", json={"text": "x" * 601}).status_code == 422


def test_not_installed_gives_503_with_the_fix_and_status_says_so(client, fake):
    fake(ok=False)
    r = client.post("/api/v1/tts", json={"text": "hi"})
    assert r.status_code == 503 and "pip install kokoro-onnx" in r.json()["detail"]
    s = client.get("/api/v1/tts/status").json()
    assert s["available"] is False and s["reason"]


def test_real_engine_reports_missing_files_without_importing_anything_heavy(tmp_path):
    e = KokoroEngine(str(tmp_path / "a.onnx"), str(tmp_path / "b.bin"))
    st = e.status()
    assert st["available"] is False
    with pytest.raises(TTSUnavailable):
        e.synthesize("hi", "en", "af_heart", 1.0)
    with pytest.raises(ValueError):
        e.synthesize("hi", "kn", "af_heart", 1.0)


def test_voices_lists_english_and_hindi_with_the_env_default(client):
    j = client.get("/api/v1/tts/voices").json()
    assert j["en"]["default"] == "af_heart" and j["hi"]["default"] == "hf_alpha"
    assert {"af_heart", "af_bella"} <= {v["id"] for v in j["en"]["voices"]}
    assert {"hf_alpha", "hf_beta"} == {v["id"] for v in j["hi"]["voices"]}
    assert "kn" not in j


def test_chosen_voice_is_used_and_unknown_voice_is_rejected(client, fake):
    e = fake()
    assert client.post("/api/v1/tts", json={"text": "Hi.", "lang": "en", "voice": "af_bella"}).status_code == 200
    assert client.post("/api/v1/tts", json={"text": "नमस्ते।", "lang": "hi", "voice": "hf_beta"}).status_code == 200
    assert [c[2] for c in e.calls] == ["af_bella", "hf_beta"]
    # a Hindi voice for English text (or a made-up name) is refused, not passed to the model
    assert client.post("/api/v1/tts", json={"text": "Hi.", "lang": "en", "voice": "hf_beta"}).status_code == 422
    assert client.post("/api/v1/tts", json={"text": "Hi.", "lang": "en", "voice": "../x"}).status_code == 422
