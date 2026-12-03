"""Review a logged call and see exactly where it went wrong.
    python -m scripts.review_call                (newest log in call_logs/)
    python -m scripts.review_call call_logs\\20261202_101500_Rahul.jsonl
    python -m scripts.review_call --all          (one-line summary of every logged call)"""
import argparse
from pathlib import Path

from app.services.call_review import format_report, load, review

LOG_DIR = Path(__file__).resolve().parents[1] / "call_logs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    logs = sorted(LOG_DIR.glob("*.jsonl"))
    if args.all:
        for f in logs:
            s = review(load(f))["summary"]
            print(f"{f.name}: {s['turns']} turns, model {s['llm_turns']}/rules {s['rules_turns']}, "
                  f"max {s['max_latency_s']}s, {s['final_status']}, {s['issue_count']} issue(s)")
        return
    path = Path(args.path) if args.path else (logs[-1] if logs else None)
    if not path or not path.exists():
        print("No call logs yet. Run: python -m scripts.chat_cli --debug   (logs are saved to call_logs/)")
        return
    print(format_report(load(path)))


if __name__ == "__main__":
    main()
