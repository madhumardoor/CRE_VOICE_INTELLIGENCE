"""Call logs and the reviewer that points at where a demo call went wrong."""
from types import SimpleNamespace as NS

from app.services.call_review import CallLogger, format_report, load, review


def res(reply, **kw):
    base = dict(reply=reply, intent="information", domain="cre", status="active", agent_type="broker",
                engine="llm", latency_ms=1500, note="", guardrail_violations=[])
    return NS(**{**base, **kw})


def make_log(tmp_path, turns, end="completed"):
    lg = CallLogger(tmp_path, "t")
    lg.meta(model="m", agent="broker", name="Rahul")
    lg.opening("Hi Rahul, this is an AI assistant. Do you have a minute?")
    for user, r in turns:
        lg.log_turn(user, r, {"city": "Pune"})
    lg.end(end, {"city": "Pune"})
    return load(lg.path)


def issues(records):
    return [(n, sev, text) for n, sev, text in review(records)["issues"]]


def test_a_clean_call_has_no_issues(tmp_path):
    rec = make_log(tmp_path, [("yes", res("Great. Which company are you with?")),
                              ("Prime", res("Nice. Which cities do you cover?"))])
    assert review(rec)["issues"] == [] and review(rec)["summary"]["turns"] == 2


def test_model_failure_slow_reply_and_blocked_reply_are_flagged_high_or_med(tmp_path):
    rec = make_log(tmp_path, [
        ("hi", res("Which company are you with?", engine="rules", note="llm_error:ReadTimeout: timed out", latency_ms=90000)),
        ("ok", res("Sorry.", guardrail_violations=["claims_to_be_human"]))])
    text = " | ".join(t for _, _, t in issues(rec))
    assert "model failed" in text and "ReadTimeout" in text and "slow: 90.0s" in text and "claims_to_be_human" in text


def test_echo_repeat_long_stiff_and_no_question_are_flagged(tmp_path):
    long_reply = " ".join(["word"] * 50) + "?"
    rec = make_log(tmp_path, [
        ("I need an office", res("I need an office")),                       # echo (and no question)
        ("yes", res("Which city?")),
        ("ok", res("Which city?")),                                          # repeats itself
        ("hmm", res(long_reply)),
        ("fine", res("Certainly! Noted."))])                                 # stiff + no question
    text = " | ".join(t for _, _, t in issues(rec))
    for expect in ("just repeats", "repeats its own reply from turn 2", "too long to listen", "stiff", "no question"):
        assert expect in text


def test_replying_in_english_to_kannada_is_flagged(tmp_path):
    rec = make_log(tmp_path, [("ನಮಗೆ ಆಫೀಸ್ ಬೇಕು", res("Which city do you need it in?"))])
    assert any("another script" in t for _, _, t in issues(rec))


def test_very_short_call_that_ends_early_is_flagged(tmp_path):
    rec = make_log(tmp_path, [("not interested", res("Understood, thanks.", status="ended_early"))], end="ended_early")
    assert any("ended after only 1 turns" in t for _, _, t in issues(rec))


def test_logger_never_raises_and_report_is_readable(tmp_path):
    lg = CallLogger(tmp_path / "a" / "b", "weird name!/\\")
    lg.log_turn("hi", res("Hello?"))
    assert lg.path.name.endswith("_weirdname.jsonl") and lg.path.exists()
    lg.path = tmp_path / "gone" / "x.jsonl"  # unwritable path: logging must not break the call
    lg.log_turn("hi", res("Hello?"))
    rep = format_report(make_log(tmp_path, [("yes", res("Great. Which company are you with?"))]))
    assert "CALL REVIEW" in rep and "[1] You: yes" in rep and "SUMMARY: 1 turns" in rep


def test_load_skips_corrupt_lines(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text('{"type": "turn", "n": 1, "user": "a", "ai": "b?", "status": "active"}\nnot json\n', encoding="utf-8")
    assert len(load(f)) == 1
