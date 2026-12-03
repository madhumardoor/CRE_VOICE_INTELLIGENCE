"""LLM provider interface (Phase 2).

Design: the rules engine (orchestrator + agents) decides WHAT to say and builds a
`draft` reply. A provider may rephrase the draft for tone, but never decides facts,
routing, or whether the topic is allowed. Whatever the provider returns is checked by
response_guardrails; a bad or failed reply falls back to the draft.

Phase 2 ships only `MockLLM`, which is deterministic and needs no network, so the
whole engine can be tested offline. A real provider implements `LLMProvider.generate`
and is registered in `get_llm_provider`."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class LLMRequest:
    system_prompt: str
    history: list[dict]          # [{"role": "user"|"assistant", "content": str}], oldest first
    draft: str                   # the reply the rules engine wants to send
    facts: dict = field(default_factory=dict)  # verified facts the reply may rely on


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def generate(self, request: LLMRequest) -> str:
        """Return the final reply text. May raise; the orchestrator then uses the draft."""


class MockLLM(LLMProvider):
    """Deterministic stand-in: returns the draft unchanged.

    For tests, `responder` can replace the output (for example to simulate a provider that
    returns a forbidden reply) and `calls` records every request it received."""
    name = "mock"

    def __init__(self, responder: Callable[[LLMRequest], str] | None = None):
        self.responder = responder
        self.calls: list[LLMRequest] = []

    def generate(self, request: LLMRequest) -> str:
        self.calls.append(request)
        return self.responder(request) if self.responder else request.draft


def get_llm_provider(name: str | None = None) -> LLMProvider:
    name = (name or "mock").lower()
    if name == "mock":
        return MockLLM()
    raise NotImplementedError(
        f"LLM provider '{name}' is not implemented yet. Phase 2 supports 'mock' only; "
        "add a provider class implementing LLMProvider and register it here.")
