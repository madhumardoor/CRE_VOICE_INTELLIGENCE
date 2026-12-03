from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "development"
    log_level: str = "INFO"
    database_url: str = "postgresql+psycopg://cre:change_me@localhost:5432/cre_voice"
    test_database_url: str = ""
    api_keys: str = ""  # comma separated
    llm_provider: str = "mock"  # "mock" = rules engine only | "ollama" = local model | "openai" = GPT | "anthropic" = Claude
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-haiku-5-5"  # fast model suits live calls; use claude-sonnet-5-5 for more nuance
    openai_api_key: str = ""
    openai_base_url: str = ""  # empty = OpenAI. Any OpenAI-compatible host works, e.g. https://api.groq.com/openai/v1
    openai_model: str = "gpt-4o-mini"  # fast and cheap; use gpt-4o (or newer) for more nuance
    openai_reasoning_effort: str = ""  # "low" for reasoning models such as openai/gpt-oss-120b on Groq (faster replies); empty = off
    kokoro_model_path: str = "models/kokoro-v1.0.onnx"  # free local English/Hindi voice; see app/engines/tts/local_kokoro.py
    kokoro_voices_path: str = "models/voices-v1.0.bin"
    kokoro_voice_en: str = "af_heart"  # warm US female; others: af_bella, af_sarah, af_nicole
    kokoro_voice_hi: str = "hf_alpha"  # Hindi female; hf_beta also available
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"  # good multilingual + JSON output; llama3.1:8b is an alternative
    ollama_num_ctx: int = 8192  # our prompt is ~3k tokens; Ollama's default window would truncate it
    llm_timeout_seconds: float = 20.0
    cre_rules_first: bool = False  # True = old rules engine answers whatever it understands (fast but robotic)
    turn_deadline_seconds: float = 8.0  # max wait for the model per turn; after that the instant rules engine answers
    ollama_timeout_seconds: float = 90.0  # local models on CPU are slow
    llm_fallback_provider: str = ""  # "" = none | "openai" (incl. Groq via OPENAI_BASE_URL) | "anthropic": backup when the main model fails
    llm_primary_timeout_seconds: float = 6.0  # with a backup configured, the main model gets this long before the backup answers
    llm_fallback_cooldown_seconds: float = 60.0  # after a main-model failure, go straight to the backup for this long

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
