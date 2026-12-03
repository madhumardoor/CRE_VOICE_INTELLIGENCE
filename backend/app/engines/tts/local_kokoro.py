"""Free local text-to-speech with Kokoro (English and Hindi). Kannada is NOT supported here: the browser voice keeps that.

Needs, once:  pip install kokoro-onnx soundfile
and two files in backend/models/ (about 350 MB): kokoro-v1.0.onnx and voices-v1.0.bin
(https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0).
Nothing is imported or loaded until the first request, so the app starts fine without them."""
from __future__ import annotations

import io
import threading
from pathlib import Path

from app.core.config import get_settings

LANG_CODES = {"en": "en-us", "hi": "hi"}

# Female voices shipped in voices-v1.0.bin, best first. The first one of each language is the default
# unless KOKORO_VOICE_EN / KOKORO_VOICE_HI say otherwise.
VOICES = {
    "en": [("af_heart", "Heart (US, warm)"), ("af_bella", "Bella (US)"), ("af_nicole", "Nicole (US, soft)"),
           ("af_sarah", "Sarah (US)"), ("af_sky", "Sky (US)"), ("af_nova", "Nova (US)"),
           ("bf_emma", "Emma (British)"), ("bf_isabella", "Isabella (British)")],
    "hi": [("hf_alpha", "Alpha (Hindi)"), ("hf_beta", "Beta (Hindi)")],
}


def voice_ids(lang: str) -> list[str]:
    return [v for v, _ in VOICES.get(lang, [])]


class TTSUnavailable(Exception):
    """Kokoro is not installed or its model files are missing: the caller falls back to the browser voice."""


class KokoroEngine:
    def __init__(self, model_path: str, voices_path: str):
        self.model_path, self.voices_path = Path(model_path), Path(voices_path)
        self._kokoro = None
        self._lock = threading.Lock()  # one synthesis at a time: the ONNX session is not shared safely

    def status(self) -> dict:
        try:
            import kokoro_onnx  # noqa: F401
            import soundfile  # noqa: F401
        except ImportError:
            return {"available": False, "reason": "Run: pip install kokoro-onnx soundfile"}
        missing = [p.name for p in (self.model_path, self.voices_path) if not p.is_file()]
        if missing:
            return {"available": False, "reason": f"Missing model file(s) in {self.model_path.parent}: {', '.join(missing)}"}
        return {"available": True, "reason": ""}

    def _load(self):
        if self._kokoro is None:
            st = self.status()
            if not st["available"]:
                raise TTSUnavailable(st["reason"])
            from kokoro_onnx import Kokoro

            self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))
        return self._kokoro

    def synthesize(self, text: str, lang: str, voice: str, speed: float) -> bytes:
        """WAV bytes for `text`."""
        if lang not in LANG_CODES:
            raise ValueError(f"unsupported language {lang!r}")
        import soundfile as sf

        with self._lock:
            audio, rate = self._load().create(text, voice=voice, speed=max(0.5, min(2.0, speed)), lang=LANG_CODES[lang])
        buf = io.BytesIO()
        sf.write(buf, audio, rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()


_engine: KokoroEngine | None = None


def get_engine() -> KokoroEngine:
    global _engine
    if _engine is None:
        s = get_settings()
        _engine = KokoroEngine(s.kokoro_model_path, s.kokoro_voices_path)
    return _engine
