from app.intelligence.intent_detector import URGENT

HUMAN_REPLY = "Certainly. I can arrange for someone from our team to contact you."
URGENT_NOTE = ("That sounds urgent. I'm flagging it for our team right away so a person can follow up.")


def is_urgent(text: str) -> bool:
    return bool(URGENT.search(text))
