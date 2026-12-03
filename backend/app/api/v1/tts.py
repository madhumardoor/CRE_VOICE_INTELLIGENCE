from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.engines.tts.local_kokoro import VOICES, TTSUnavailable, get_engine, voice_ids

router = APIRouter(prefix="/tts", tags=["tts"])


class SpeakIn(BaseModel):
    text: str = Field(min_length=1, max_length=600)
    lang: str = Field(default="en", pattern="^(en|hi)$")
    speed: float = Field(default=1.1, ge=0.5, le=2.0)
    voice: str | None = Field(default=None, max_length=40)  # one of GET /tts/voices; omitted = the .env default


@router.get("/status")
def tts_status():
    """Is free local speech ready? The voice test page checks this before offering it."""
    return get_engine().status()


@router.get("/voices")
def tts_voices():
    """Voices the page can offer for each language, with the default marked (from KOKORO_VOICE_EN / _HI)."""
    s = get_settings()
    defaults = {"en": s.kokoro_voice_en, "hi": s.kokoro_voice_hi}
    return {lang: {"default": defaults[lang], "voices": [{"id": v, "label": label} for v, label in items]}
            for lang, items in VOICES.items()}


@router.post("", response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
def speak(body: SpeakIn):
    s = get_settings()
    voice = body.voice or (s.kokoro_voice_hi if body.lang == "hi" else s.kokoro_voice_en)
    if body.voice and body.voice not in voice_ids(body.lang):
        raise HTTPException(422, f"Unknown {body.lang} voice {body.voice!r}")
    try:
        wav = get_engine().synthesize(body.text, body.lang, voice, body.speed)
    except TTSUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001  (a bad voice name etc.): the page falls back to the browser voice
        raise HTTPException(500, f"Local voice failed: {type(exc).__name__}: {exc}") from exc
    return Response(content=wav, media_type="audio/wav")
