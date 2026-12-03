from app.engines.llm.base import LLMProvider


class MockLLMProvider(LLMProvider):
    """Deterministic pass-through used in development and tests. No network, no cost."""

    def rephrase(self, draft: str, *, language: str = "en", context: dict | None = None) -> str:
        return draft
