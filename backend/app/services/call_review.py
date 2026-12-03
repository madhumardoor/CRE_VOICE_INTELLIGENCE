"""Per-turn call logs and an automatic reviewer: built for demo calls, to see exactly where a call goes wrong.

A log is a JSONL file: line 1 is {"type": "meta", ...}, then one {"type": "turn", ...} per exchange, then
{"type": "end", ...}. The same format works for the terminal chat, the API and, later, real phone calls."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

SLOW_MS = 8000  # a reply slower than this is a long silence on a phone
LONG_WORDS = 45  # spoken replies longer than this lose the listener
STIFF = re.compile(r"\b(certainly|absolutely|great question|i'?d be happy to|thank you for sharing|"
                   r"i have (noted|recorded)|is there anything else)\b", re.I)


def _norm(t: str) -> str:
    return re.sub(r"\W+", " ", t or "").strip().lower()


def _non_latin(t: str) -> bool:
    return any(c.isalpha() and ord(c) > 0x24F for c in t or "")


class CallLogger:
    """Appends one JSON line per event. Never raises: logging must not break a live call."""

    def __init__(self, directory: Path | str, label: str = "call"):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.path = self.dir / f"{stamp}_{re.sub(r'[^A-Za-z0-9_-]+', '', label) or 'call'}.jsonl"
        self.turn = 0

    def _write(self, rec: dict) -> None:
        try:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass

    def meta(self, **info) -> None:
        self._write({"type": "meta", "ts": datetime.now(timezone.utc).isoformat(), **info})

    def opening(self, text: str) -> None:
        self._write({"type": "opening", "ai": text})

    def log_turn(self, user: str, res, facts: dict | None = None) -> None:
        self.turn += 1
        self._write({"type": "turn", "n": self.turn, "user": user, "ai": res.reply, "intent": res.intent,
                     "domain": res.domain, "status": res.status, "agent": res.agent_type,
                     "engine": getattr(res, "engine", ""), "latency_ms": getattr(res, "latency_ms", 0),
                     "note": getattr(res, "note", ""), "violations": list(res.guardrail_violations),
                     "facts": facts or {}})

    def end(self, status: str, facts: dict | None = None, next_action: dict | None = None) -> None:
        self._write({"type": "end", "status": status, "facts": facts or {}, "next_action": next_action or {}})


def load(path: Path | str) -> list[dict]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def review(records: list[dict]) -> dict:
    """Returns {"turns": [...], "issues": [(turn, severity, text)], "summary": {...}}."""
    turns = [r for r in records if r.get("type") == "turn"]
    issues, seen_ai = [], {}
    for t in turns:
        n, ai, user = t["n"], t.get("ai", ""), t.get("user", "")
        if t.get("note", "").startswith("llm_error"):
            issues.append((n, "HIGH", f"model failed, rules engine answered instead ({t['note'][10:]})"))
        if t.get("violations"):
            issues.append((n, "HIGH", "reply was blocked or rewritten by a safety check: " + ", ".join(t["violations"])))
        if t.get("note") == "grounding_reverted":
            issues.append((n, "HIGH", "model recorded a fact the caller never said; it was reverted"))
        if t.get("latency_ms", 0) > SLOW_MS:
            issues.append((n, "MED", f"slow: {t['latency_ms'] / 1000:.1f}s of silence before the reply"))
        if len(ai.split()) > LONG_WORDS:
            issues.append((n, "MED", f"reply is {len(ai.split())} words: too long to listen to"))
        if STIFF.search(ai):
            issues.append((n, "LOW", "stiff call-centre phrase"))
        if _norm(ai) and _norm(ai) == _norm(user):
            issues.append((n, "HIGH", "reply just repeats what the caller said"))
        if _norm(ai) in seen_ai and _norm(ai):
            issues.append((n, "MED", f"repeats its own reply from turn {seen_ai[_norm(ai)]}"))
        seen_ai.setdefault(_norm(ai), n)
        if _non_latin(user) and not _non_latin(ai):
            issues.append((n, "MED", "caller used another script (Kannada/Hindi...) but the reply was not in it"))
        if t.get("status") == "active" and "?" not in ai:
            issues.append((n, "LOW", "no question asked: the call may stall"))
    ends = [r for r in records if r.get("type") == "end"]
    status = ends[-1]["status"] if ends else (turns[-1]["status"] if turns else "no turns")
    if status == "hung_up":
        last = next((r for r in reversed(records) if r.get("type") == "end"), {})
        issues.append((turns[-1]["n"] if turns else 0, "MED",
                       "caller hung up" + (f" after: {last['last_ai_line']!r}" if last.get("last_ai_line") else "") + ": check what lost them"))
    if status == "no_response":
        issues.append((turns[-1]["n"] if turns else 0, "LOW", "caller went silent and the call was closed politely"))
    if turns and status in ("ended_early", "ended_by_customer") and len(turns) <= 4:
        issues.append((turns[-1]["n"], "MED", f"call ended after only {len(turns)} turns ({status}): check why"))
    engines = [t.get("engine") for t in turns]
    lat = [t["latency_ms"] for t in turns if t.get("latency_ms")]
    summary = {"turns": len(turns), "llm_turns": engines.count("llm"), "rules_turns": engines.count("rules"),
               "avg_latency_s": round(sum(lat) / len(lat) / 1000, 1) if lat else 0,
               "max_latency_s": round(max(lat) / 1000, 1) if lat else 0, "final_status": status,
               "issue_count": len(issues), "facts_captured": len((ends[-1] if ends else (turns[-1] if turns else {})).get("facts", {}))}
    return {"turns": turns, "issues": sorted(issues), "summary": summary}


def format_report(records: list[dict]) -> str:
    rep, lines = review(records), []
    by_turn: dict[int, list] = {}
    for n, sev, text in rep["issues"]:
        by_turn.setdefault(n, []).append((sev, text))
    meta = next((r for r in records if r.get("type") == "meta"), {})
    lines.append("CALL REVIEW" + (f"  ({meta.get('model', '')}, agent={meta.get('agent')}, name={meta.get('name')})" if meta else ""))
    op = next((r for r in records if r.get("type") == "opening"), None)
    if op:
        lines.append(f"\nAI : {op['ai']}")
    for t in rep["turns"]:
        lines.append(f"\n[{t['n']}] You: {t['user']}\n    AI : {t['ai']}")
        lines.append(f"    ({t['engine']}, {t['latency_ms'] / 1000:.1f}s, {t['intent']}/{t['domain']}, {t['status']})")
        for sev, text in by_turn.get(t["n"], []):
            lines.append(f"    !! {sev}: {text}")
    s = rep["summary"]
    lines.append(f"\nSUMMARY: {s['turns']} turns | model {s['llm_turns']} / rules {s['rules_turns']} | "
                 f"reply time avg {s['avg_latency_s']}s, max {s['max_latency_s']}s | ended: {s['final_status']} | "
                 f"{s['issue_count']} issue(s)")
    return "\n".join(lines)
