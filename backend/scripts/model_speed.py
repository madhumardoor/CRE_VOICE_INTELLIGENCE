"""How fast is the configured model on THIS machine?  python -m scripts.model_speed
A live call needs a reply in about 3 seconds or less. Over 8 seconds the caller thinks the line is dead."""
import time

from app.agents.factory import build_orchestrator
from app.agents.orchestrator import SessionState
from app.intelligence.conversation_prompt import build_system_prompt

SAMPLES = ["yes go ahead", "we need about 3000 sq ft in Whitefield", "how did you get my number"]


def main() -> None:
    orch = build_orchestrator()
    brain = getattr(orch, "brain", None)
    if brain is None:
        print("No model configured (LLM_PROVIDER=mock): nothing to measure.")
        return
    brain.timeout = 300  # measure the real time, do not cut it off
    if hasattr(brain, "warm_up"):
        print("Loading model...")
        print(brain.warm_up()[1])
    st = SessionState()
    orch.opening_message(st)
    system = build_system_prompt(orch.kb, None, st.memory)
    times = []
    for text in SAMPLES:
        t0 = time.monotonic()
        brain.respond(system, [{"role": "user", "content": text}])
        times.append(time.monotonic() - t0)
        print(f"  {times[-1]:5.1f}s  {text!r}")
    avg = sum(times) / len(times)
    verdict = "good for live calls" if avg <= 3 else "borderline" if avg <= 6 else "too slow for live calls"
    print(f"\nModel '{brain.model}': average {avg:.1f}s per reply -> {verdict}.")


if __name__ == "__main__":
    main()
