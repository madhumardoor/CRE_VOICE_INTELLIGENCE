"""Talk to the conversation engine in the terminal.
    python -m scripts.chat_cli                    (agent chosen from what you say)
    python -m scripts.chat_cli --agent broker     (requirement | inventory | broker | management)
    python -m scripts.chat_cli --name "Rahul Shetty"  (greet the lead by name)
    python -m scripts.chat_cli --rules            (force the offline rules engine, no API key needed)
    python -m scripts.chat_cli --model gpt-4o

With LLM_PROVIDER=ollama (local, free), or openai + OPENAI_API_KEY set in .env (or anthropic + ANTHROPIC_API_KEY), the LLM understands and phrases the replies;
otherwise the offline rules engine answers.
Type 'quit' to stop, '/facts' to see what the assistant has remembered.
Simulate the line: /silence (they say nothing), /hangup (they hang up; Ctrl+C does the same)."""
import argparse
import dataclasses
import json
from pathlib import Path

from app.agents.factory import build_orchestrator
from app.agents.llm_orchestrator import LLMOrchestrator
from app.agents.orchestrator import AGENTS, SessionState
from app.agents.call_handling import plan_next_action
from app.intelligence import formatting as F
from app.services.call_review import CallLogger, format_report, load


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=list(AGENTS), default=None)
    ap.add_argument("--name", default=None, help="the lead/owner name from your list, e.g. --name \"Rahul Shetty\"")
    ap.add_argument("--company", default=None, help="the lead's company from your list, e.g. --company \"Prime Spaces\"")
    ap.add_argument("--debug", action="store_true", help="show intent/domain/status/engine for each turn")
    ap.add_argument("--no-log", action="store_true", help="do not save this conversation to call_logs/")
    ap.add_argument("--rules", action="store_true", help="force the offline rules engine")
    ap.add_argument("--model", default=None, help="override the model name for this run")
    args = ap.parse_args()
    orch = build_orchestrator(force_rules=args.rules, model=args.model)
    st = SessionState(agent_type=args.agent)
    if args.name:
        st.memory.flags["callee_name"] = args.name.strip()[:80]
    if args.company:
        st.memory.flags["callee_company"] = args.company.strip()[:80]
    mode = "LLM brain with rules fallback" if isinstance(orch, LLMOrchestrator) else "offline rules engine"
    print(f"[engine: {mode}]")
    brain = getattr(orch, "brain", None)
    if hasattr(brain, "warm_up"):
        print(f"Loading model '{brain.model}' (first time can take a minute)...")
        ok, msg = brain.warm_up()
        print("Model ready." if ok else f"WARNING: {msg}\nReplies will use the offline rules engine until this is fixed.")
    opening = orch.opening_message(st)
    if hasattr(orch, "prime") and hasattr(brain, "prime"):
        print("Reading the prompt once so the first reply is quick...")
        orch.prime(st)
    logger = None if args.no_log else CallLogger(Path(__file__).resolve().parents[1] / "call_logs", args.name or args.agent or "call")
    facts = lambda: {k: F.describe(k, f.value) for k, f in st.memory.facts.items()}
    if logger:
        logger.meta(model=getattr(brain, "model", "rules"), engine=mode, agent=args.agent, name=args.name)
        logger.opening(opening)
    print("\nAI:", opening, "\n")
    while st.status == "active":
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            orch.on_call_event(st, "hangup")  # Ctrl+C = the caller hung up
            print("\n(caller hung up)")
            break
        if text.lower() in ("quit", "exit"):
            break
        if text == "/facts":
            print(json.dumps({k: F.describe(k, f.value) for k, f in st.memory.facts.items()}, indent=2, ensure_ascii=False))
            if st.memory.flags.get("notes"):
                print("notes:", st.memory.flags["notes"])
            continue
        if text == "/hangup":
            orch.on_call_event(st, "hangup")
            print("(caller hung up)")
            break
        if not text:
            continue
        try:
            r = orch.on_silence(st) if text == "/silence" else orch.handle(st, text)
        except KeyboardInterrupt:  # they hung up while we were still thinking
            orch.on_call_event(st, "hangup")
            print("\n(caller hung up while the assistant was still replying)")
            break
        if text == "/silence":
            text = "(silence)"
        if st.memory.flags.get("llm_fail_streak", 0) == 2 and not st.memory.flags.get("_warned"):
            st.memory.flags["_warned"] = True
            print("\n[!] The model is too slow on this machine. Replies now come from the instant rules engine for the rest of this call.")
        if logger:
            logger.log_turn(text, r, facts())
        tag = f"\n    [{r.intent} | {r.domain} | {r.status} | {r.engine}]" if args.debug else ""
        print("\nAI:", r.reply, tag, "\n")
    print(f"(conversation status: {st.status})")
    plan = plan_next_action(st.status, attempt=1, has_facts=bool(st.memory.facts), callback_time=st.memory.get("callback_time"))
    print(f"Next action: {plan.outcome}. {plan.follow_up}" + (f" (retry in ~{plan.retry_after_hours}h)" if plan.retry else ""))
    if logger:
        logger.end(st.status, facts(), dataclasses.asdict(plan))
        print(f"\n{format_report(load(logger.path))}\n\nSaved: {logger.path}")


if __name__ == "__main__":
    main()
