"""Call lifecycle: what to do when the person goes quiet, hangs up, or never really answers, and what the
team should do next. Pure rules in code (no model), so it behaves the same on every call.

  silence      -> gentle check-in, then offer a callback, then end politely (never nag)
  hangup       -> the call ends where it stood; whatever was captured is kept
  voicemail    -> a short, detail-free message, then end (never pitch to a machine)
  no_answer / busy / failed / wrong_number -> telephony outcomes, set by the dialer later

`plan_next_action` turns the final status into a follow-up decision. Opt-outs are never retried. The scheduler
that uses `retry_after_hours` must still apply the legal calling-hours window and per-country rules."""
import re
from dataclasses import dataclass

from app.intelligence.domain_classifier import Domain
from app.intelligence.intent_detector import Intent

HISTORY_KEY = "_history"
MAX_ATTEMPTS = 3  # dial attempts per lead before we stop
SILENCE_REPLIES = (
    "Hello? Can you hear me okay?",
    "I think the line might be unclear. Is this a bad time? I can call back later.",
)
SILENCE_END = "Looks like the line's quiet, so I'll try you another time. Thanks, bye for now."
EVENT_STATUS = {"hangup": "hung_up", "voicemail": "voicemail", "no_answer": "no_answer", "busy": "busy",
                "wrong_number": "wrong_number", "failed": "failed"}
_VOICEMAIL = re.compile(r"\b(after the (beep|tone)|leave (a |your )?(message|voicemail)|voice ?mail|"
                        r"mailbox|record your message|not available to take your call)\b", re.I)


_NUMBER_SOURCE = re.compile(r"\b(how|where)\b.{0,30}\b(get|got|have|find|found|obtain\w*)\b.{0,20}\b(number|contact|phone|details)\b|"
                            r"\bwho (gave|sold|shared) (you )?(my|the) (number|details|contact)\b|\bwhere did you (get|find) (my|this)\b", re.I)
NUMBER_SOURCE_FIRST = ("Fair question. I don't have details on where the number came from, sorry. If you'd rather not get "
                       "calls from us, just say so and I'll note it. Otherwise, got a minute?")
NUMBER_SOURCE_AGAIN = ("I understand, and I don't have that detail. I won't take more of your time. If you'd like me to note "
                       "no more calls, just say so. Take care.")


def is_number_source_question(text: str) -> bool:
    return bool(_NUMBER_SOURCE.search(text or ""))


def is_voicemail(text: str) -> bool:
    return bool(_VOICEMAIL.search(text or ""))


@dataclass
class NextAction:
    outcome: str            # short label for dashboards
    retry: bool
    retry_after_hours: int | None
    follow_up: str          # what the team or scheduler should do
    reason: str


def plan_next_action(status: str, attempt: int = 1, has_facts: bool = False,
                     callback_time: str | None = None) -> NextAction:
    """Decide the follow-up for a finished call. `attempt` is how many times we have dialled this lead."""
    more = attempt < MAX_ATTEMPTS
    if status == "opted_out":
        return NextAction("do_not_call", False, None, "Add to suppression list. Never call again.", "caller opted out")
    if status == "wrong_number":
        return NextAction("wrong_number", False, None, "Flag the contact record as a wrong number.", "wrong person or number")
    if status == "escalated":
        return NextAction("human_follow_up", False, None, "A team member should call this lead now.", "asked for a human")
    if status == "callback_scheduled":
        return NextAction("callback", True, None, f"Call back at the time they asked: {callback_time or 'see notes'}.",
                          "caller chose a time")
    if status == "completed":
        return NextAction("qualified", False, None, "Team follows up on the details captured.", "conversation completed")
    if status in ("ended_by_customer", "closed_politely"):
        return NextAction("not_interested", False, None, "No further calls unless the lead contacts us.", "caller ended the call")
    if status == "ended_early":
        return NextAction("not_interested", False, None, "No automatic retry.", "ended with little shared")
    if status == "hung_up":
        if has_facts:
            return NextAction("partial", False, None, "Team reviews what was captured and decides whether to call.",
                              "hung up after sharing details")
        return NextAction("hung_up", more and attempt < 2, 24 if more and attempt < 2 else None,
                          "One careful retry on another day." if attempt < 2 else "Stop: they hung up twice.",
                          "hung up before sharing anything")
    if status in ("no_response", "voicemail", "no_answer", "busy", "failed"):
        wait = {"no_response": 4, "voicemail": 6, "no_answer": 4, "busy": 2, "failed": 1}[status]
        if more:
            return NextAction(status, True, wait, f"Retry in about {wait} hours (attempt {attempt + 1} of {MAX_ATTEMPTS}).",
                              "could not reach a person")
        return NextAction("unreachable", False, None, "Stop dialling. Mark unreachable after repeated attempts.",
                          f"{MAX_ATTEMPTS} attempts without a conversation")
    return NextAction(status or "unknown", False, None, "Review manually.", "unrecognised status")


class CallLifecycleMixin:
    """Adds silence, hang-up and call-event handling to an orchestrator (needs _finish, _out, company)."""

    def on_silence(self, st):
        """The caller said nothing for a while. Check in twice, then close politely."""
        mem = st.memory
        streak = mem.flags.get("silence_streak", 0) if mem.flags.get("silence_turn") == mem.turn else 0
        streak += 1
        mem.flags.update(silence_streak=streak, silence_turn=mem.turn,
                         silence_total=mem.flags.get("silence_total", 0) + 1)
        if st.status != "active":
            return self._out(st, "This conversation has ended.", Intent.INFORMATION, "ended", ended=True)
        ending = streak > len(SILENCE_REPLIES)
        reply = SILENCE_END if ending else SILENCE_REPLIES[streak - 1]
        hist = mem.flags.get(HISTORY_KEY)
        if isinstance(hist, list):  # keep the model's view of the dialogue complete
            hist += [{"role": "user", "content": "(silence)"}, {"role": "assistant", "content": reply}]
        if ending:
            return self._finish(st, "no_response", reply, Intent.INFORMATION, Domain.UNKNOWN)
        return self._out(st, reply, Intent.INFORMATION, Domain.UNKNOWN)

    def on_call_event(self, st, event: str) -> str:
        """The line itself changed: hangup, voicemail, no_answer, busy, failed, wrong_number. Returns the final status.
        A call that already ended keeps its status (an opt-out is never overwritten by a later hang-up)."""
        if event not in EVENT_STATUS:
            raise ValueError(f"unknown call event: {event}")
        if st.status != "active":
            return st.status
        mem = st.memory
        st.status = EVENT_STATUS[event]
        mem.pending_slot = None
        mem.flags["ended_by"] = event
        if event == "hangup":
            mem.flags["hung_up_after_turn"] = mem.turn
            hist = mem.flags.get(HISTORY_KEY)
            if isinstance(hist, list) and hist and hist[-1].get("role") == "assistant":
                mem.flags["last_ai_line"] = hist[-1]["content"]
        return st.status

    def voicemail_reply(self, st):
        """A short message with no property details: we never pitch to a machine."""
        return self._finish(st, "voicemail",
                            f"Hi, this is an AI assistant from {self.company}. Sorry we missed you, we'll try again later. Bye.",
                            Intent.INFORMATION, Domain.UNKNOWN)
