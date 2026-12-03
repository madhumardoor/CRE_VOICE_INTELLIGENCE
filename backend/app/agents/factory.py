"""Builds the right orchestrator from settings, in one place for the API and the CLI."""
import logging

from app.agents.llm_orchestrator import LLMOrchestrator
from app.agents.orchestrator import Orchestrator
from app.agents.safety_guard import HardRulesFirst
from app.core.config import Settings, get_settings
from app.engines.llm import get_llm_provider

log = logging.getLogger(__name__)


class GuardedLLMOrchestrator(HardRulesFirst, LLMOrchestrator):
    """The model-driven orchestrator with code-level control: hard rules, rules-first (fast), grounding."""

    def __init__(self, *args, rules_first: bool = False, fast_path: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.fast_path = fast_path
        self.rules_first = rules_first  # CRE_RULES_FIRST=1 in .env turns the fast, template-style path on


def _make_brain(provider: str, s: Settings, model: str | None, timeout_cap: float | None = None):
    """One brain for `provider`, or None when it cannot be built (missing API key, unknown provider)."""
    deadline = s.turn_deadline_seconds if timeout_cap is None else min(s.turn_deadline_seconds, timeout_cap)
    if provider == "ollama":  # local: no API key needed
        from app.engines.llm.brain import OllamaBrain

        return OllamaBrain(s.ollama_base_url, model or s.ollama_model,
                           timeout=min(s.ollama_timeout_seconds, deadline), num_ctx=s.ollama_num_ctx)
    if provider == "openai" and s.openai_api_key:
        from app.engines.llm.brain import OpenAIBrain

        return OpenAIBrain(s.openai_api_key, model or s.openai_model,
                           timeout=min(s.llm_timeout_seconds, deadline), base_url=s.openai_base_url,
                           reasoning_effort=s.openai_reasoning_effort)
    if provider == "anthropic" and s.anthropic_api_key:
        from app.engines.llm.brain import AnthropicBrain

        return AnthropicBrain(s.anthropic_api_key, model or s.anthropic_model,
                              timeout=min(s.llm_timeout_seconds, deadline))
    if provider in ("openai", "anthropic"):
        log.warning("LLM provider %s selected but its API key is empty", provider)
    return None


def build_orchestrator(settings: Settings | None = None, *, force_rules: bool = False,
                       model: str | None = None) -> Orchestrator:
    """LLM_PROVIDER=ollama (local), or openai / anthropic with an API key -> that model is the conversation
    brain (the rules engine stays as fallback and as the hard-rule layer). LLM_FALLBACK_PROVIDER adds a backup
    model (e.g. Groq) that answers when the main one fails or is too slow. Anything else -> the offline
    rules engine, as before."""
    s = settings or get_settings()
    provider = s.llm_provider.lower()
    if provider in ("ollama", "openai", "anthropic") and not force_rules:
        backup_provider = s.llm_fallback_provider.lower().strip()
        backup = None
        if backup_provider and backup_provider != provider:
            backup = _make_brain(backup_provider, s, None)
            if backup is None:
                log.warning("LLM_FALLBACK_PROVIDER=%s could not be set up: running without a backup model", backup_provider)
        brain = _make_brain(provider, s, model, s.llm_primary_timeout_seconds if backup else None)
        if brain is not None:
            if backup is not None:
                from app.engines.llm.brain import FallbackBrain

                brain = FallbackBrain(brain, backup, cooldown=s.llm_fallback_cooldown_seconds)
            return GuardedLLMOrchestrator(brain, rules_first=s.cre_rules_first)
        log.warning("LLM_PROVIDER=%s could not be set up: using the offline rules engine", provider)
    return Orchestrator(llm=get_llm_provider("mock"))
