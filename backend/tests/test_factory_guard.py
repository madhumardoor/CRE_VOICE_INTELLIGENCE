"""Checks that the factory really puts the hard-rule guard in front of the model, and that tests never
talk to a real model."""
from app.agents.factory import GuardedLLMOrchestrator, build_orchestrator
from app.agents.llm_orchestrator import LLMOrchestrator
from app.agents.orchestrator import Orchestrator, SessionState
from app.agents.safety_guard import HardRulesFirst
from app.core.config import Settings
from app.engines.llm.brain import ConversationBrain


class _NeverCalledBrain(ConversationBrain):
    name = "never"

    def respond(self, system, messages):
        raise AssertionError("model was consulted")


def test_test_runs_use_the_offline_rules_engine_not_a_real_model():
    # conftest sets LLM_PROVIDER=mock; if this fails, tests would be calling Ollama (slow and non-deterministic)
    assert type(build_orchestrator()) is Orchestrator


def test_every_model_provider_is_wrapped_by_the_guard():
    o = build_orchestrator(Settings(llm_provider="ollama", _env_file=None))
    assert isinstance(o, GuardedLLMOrchestrator) and isinstance(o, HardRulesFirst) and isinstance(o, LLMOrchestrator)
    assert o.brain.name == "ollama"


def test_opt_out_is_enforced_before_the_model_even_with_the_real_factory_class():
    o = GuardedLLMOrchestrator(_NeverCalledBrain())
    st = SessionState(agent_type="requirement")
    r = o.handle(st, "Please don't call me again")
    assert r.opt_out and st.status == "opted_out" and r.engine == "rules"
    st = SessionState(agent_type="requirement")
    assert o.handle(st, "ನನಗೆ ಮತ್ತೆ ಕರೆ ಮಾಡಬೇಡಿ.").opt_out
