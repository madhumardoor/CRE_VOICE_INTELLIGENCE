"""Show EXACTLY what the model is told on a call: the opening line, the system prompt and the messages.
    python -m scripts.show_prompt --name "Rahul Shetty" --company "Prime Spaces"
    python -m scripts.show_prompt --name "Rahul" --company "Prime Spaces" --agent inventory
    python -m scripts.show_prompt --say "who is this"        (what the caller says first; default: yes, go ahead)
It runs the real orchestrator with a stand-in model that just records the prompt: no model, key or network needed."""
import argparse

from app.agents.llm_orchestrator import LLMOrchestrator
from app.agents.orchestrator import AGENTS, SessionState
from app.engines.llm.brain import ConversationBrain


class _Capture(ConversationBrain):
    name = "capture"

    def __init__(self):
        self.system, self.messages = "", []

    def respond(self, system, messages):
        self.system, self.messages = system, messages
        return {"reply": "(stand-in reply)", "intent": "information", "topic": "cre", "role": "unknown",
                "action": "continue", "fields": {}}


def render(name=None, company=None, agent=None, say="yes, go ahead") -> str:
    brain = _Capture()
    orch = LLMOrchestrator(brain)
    st = SessionState(agent_type=agent)
    if name:
        st.memory.flags["callee_name"] = name
    if company:
        st.memory.flags["callee_company"] = company
    opening = orch.opening_message(st)
    orch.handle(st, say)
    msgs = "\n".join(f"  [{m['role']}] {m['content']}" for m in brain.messages)
    return (f"=== LEAD FROM THE CALL LIST: name={name!r} company={company!r} category={agent!r}\n\n"
            f"=== OPENING LINE (spoken first)\n{opening}\n\n=== SYSTEM PROMPT ({len(brain.system)} characters)\n"
            f"{brain.system}\n\n=== MESSAGES SENT WITH IT\n{msgs}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name"), ap.add_argument("--company")
    ap.add_argument("--agent", choices=list(AGENTS), default=None)
    ap.add_argument("--say", default="yes, go ahead")
    a = ap.parse_args()
    print(render(a.name, a.company, a.agent, a.say))


if __name__ == "__main__":
    main()
