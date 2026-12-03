from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Replaceable LLM interface. The orchestrator and agents decide WHAT to say
    (slots, business rules, guardrails); a provider may only improve HOW it is
    phrased, and its output is always re-validated by the response guardrails."""

    @abstractmethod
    def rephrase(self, draft: str, *, language: str = "en", context: dict | None = None) -> str:
        """Return a natural-sounding version of `draft` with identical facts."""
