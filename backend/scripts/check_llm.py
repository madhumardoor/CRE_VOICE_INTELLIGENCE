"""Why is the model not answering?   python -m scripts.check_llm

Reads your .env, tries the main model and the backup model once each, and prints the exact reason for a failure
with the usual fix. The voice page showing `rules` on every reply means both of these are failing."""
from __future__ import annotations

import time

from app.agents.factory import _make_brain
from app.core.config import get_settings

SYSTEM = "You are a connection test. Call the respond tool with the reply 'ok'."
MESSAGES = [{"role": "user", "content": "hello"}]


def _mask(key: str) -> str:
    return "(empty)" if not key else f"{key[:4]}...{key[-3:]} ({len(key)} chars)"


def _hint(provider: str, exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    name, text = type(exc).__name__, str(exc)
    if status in (401, 403) or "api key" in text.lower() or "invalid_api_key" in text.lower():
        return "The key was rejected. Copy it again from console.groq.com (it starts with gsk_), no quotes or spaces, then restart uvicorn."
    if status == 404 or (status == 400 and "model" in text.lower()):
        return ("The host does not know this model name (Groq retired llama-3.3-70b-versatile and llama-3.1-8b-instant on "
                "2026-08-16). For Groq use OPENAI_MODEL=openai/gpt-oss-120b, or pick a name from the list below.")
    if status == 429:
        return "Rate limit reached. Wait a minute, or check your Groq usage limits."
    if status and status >= 500:
        return "The provider had a problem. Try again in a moment."
    if "Timeout" in name or "timed out" in text.lower():
        return ("Too slow for the time allowed." if provider == "ollama"
                else "No answer in time. Check your internet connection or VPN.")
    if "Connect" in name or "Connection" in name or "connect" in text.lower():
        return ("Ollama is not reachable. Start it (open the Ollama app, or run `ollama serve`) and check OLLAMA_BASE_URL."
                if provider == "ollama" else
                "Cannot reach the host. Check your internet connection, VPN or firewall, and OPENAI_BASE_URL (Groq: https://api.groq.com/openai/v1).")
    return "Unrecognised error; the message above is what the provider returned."


def _list_models(brain) -> None:
    """Ask the host which model names it serves right now (the OpenAI-compatible /models endpoint)."""
    try:
        ids = sorted(m.id for m in brain._client.models.list().data)
    except Exception as exc:  # noqa: BLE001
        print(f"    (could not list the host's models: {type(exc).__name__})")
        return
    chat = [i for i in ids if not any(w in i.lower() for w in ("whisper", "guard", "tts", "embed", "orpheus", "playai"))]
    print("    Models this key can use right now (put one in OPENAI_MODEL):")
    for i in chat[:20]:
        print(f"      {i}")


def probe(label: str, provider: str, brain) -> bool:
    if brain is None:
        print(f"[{label}] {provider}: NOT SET UP (API key empty or provider unknown)")
        return False
    t0 = time.perf_counter()
    try:
        brain.respond(SYSTEM, MESSAGES)
    except Exception as exc:  # noqa: BLE001
        print(f"[{label}] {provider}: FAILED after {time.perf_counter() - t0:.1f}s\n    {type(exc).__name__}: {str(exc)[:300]}\n    -> {_hint(provider, exc)}")
        if provider == "openai" and getattr(exc, "status_code", None) == 404:
            _list_models(brain)
        return False
    print(f"[{label}] {provider}: OK in {time.perf_counter() - t0:.1f}s (model {brain.model})")
    return True


def main() -> None:
    s = get_settings()
    main_p, backup_p = s.llm_provider.lower(), s.llm_fallback_provider.lower().strip()
    print(f"LLM_PROVIDER={main_p or '(empty)'}   LLM_FALLBACK_PROVIDER={backup_p or '(none)'}")
    print(f"OPENAI_BASE_URL={s.openai_base_url or '(OpenAI default)'}   OPENAI_MODEL={s.openai_model}   OPENAI_API_KEY={_mask(s.openai_api_key)}")
    print(f"OLLAMA_BASE_URL={s.ollama_base_url}   OLLAMA_MODEL={s.ollama_model}   TURN_DEADLINE_SECONDS={s.turn_deadline_seconds:g}\n")
    if "groq" in s.openai_base_url.lower() and s.openai_model.lower().startswith("gpt"):
        print("!! OPENAI_BASE_URL is Groq but OPENAI_MODEL is still an OpenAI model name: set OPENAI_MODEL=openai/gpt-oss-120b\n")
    if "groq" in s.openai_base_url.lower() and s.openai_model.lower() in ("llama-3.3-70b-versatile", "llama-3.1-8b-instant"):
        print(f"!! Groq retired {s.openai_model} on 2026-08-16. Set OPENAI_MODEL=openai/gpt-oss-120b (and OPENAI_REASONING_EFFORT=low).\n")
    ok_main = probe("main  ", main_p, _make_brain(main_p, s, None, 60.0)) if main_p in ("ollama", "openai", "anthropic") else False
    ok_backup = None
    if backup_p:
        ok_backup = probe("backup", backup_p, _make_brain(backup_p, s, None, 30.0))
    else:
        print("[backup] none configured (set LLM_FALLBACK_PROVIDER=openai to use Groq as the backup)")
    print()
    if ok_main or ok_backup:
        print("At least one model works, so replies can come from the model.")
    else:
        print("Neither model works, so every reply comes from the rules engine (the voice page shows `rules`). Fix the lines above.")


if __name__ == "__main__":
    main()
