from app.engines.llm.base import LLMProvider
from app.engines.llm.mock import MockLLMProvider


def get_llm_provider(name: str = "mock") -> LLMProvider:
    if name == "mock":
        return MockLLMProvider()
    raise ValueError(f"Unknown LLM provider '{name}'. Only 'mock' exists in Phase 2.")
