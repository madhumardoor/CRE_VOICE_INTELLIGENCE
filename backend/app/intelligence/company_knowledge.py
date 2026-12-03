"""Verified company knowledge (spec section 8). Answers come ONLY from the JSON
files in app/knowledge_base. A null/empty value is never guessed: the assistant
says it is not confirmed and offers to have the team clarify."""
import json
import re
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"
UNKNOWN = ("I don't have that information confirmed right now. "
           "I can arrange for our team to clarify it.")
FILES = ("company_profile", "company_services", "company_locations", "company_faq",
         "company_policies", "company_contact_details")

TOPICS = [  # (topic, pattern), most specific first
    ("contact", r"\b(contact|phone|call you|email|website|reach you|reach your|get in touch)\b"),
    ("location", r"\b(where (are you|is your)|located|location|address|head ?office|based)\b"),
    ("countries", r"\b(which|what) (countries|cities)|operate in|operating in\b"),
    ("brokers", r"\bbrokers?\b"),
    ("property_types", r"\b(what|which) (types? of |kinds? of )?propert\w*|what are (the )?propert\w+|types? of propert|propert\w+ (you|do you|does your)"),
    ("services", r"\bservices?\b|\bdo you offer\b|\bwhat do you offer\b"),
    ("about", r"\bwhat do you do\b|\bwhat does your (company|firm|business)\b|\babout (your|the) company\b|"
              r"\bwho are you\b|\bwhat company\b|\bwhich company\b|\bwho do you work for\b"),
]
TOPIC_RX = [(t, re.compile(rx, re.I)) for t, rx in TOPICS]


class CompanyKnowledge:
    def __init__(self, kb_dir: Path | str | None = None):
        d = Path(kb_dir) if kb_dir else DEFAULT_DIR
        self.data: dict[str, dict] = {}
        for name in FILES:
            f = d / f"{name}.json"
            self.data[name] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

    @property
    def company_name(self) -> str | None:
        return (self.data["company_profile"].get("company_name") or None)

    @staticmethod
    def _join(items, last: str = " and ") -> str:
        items = [str(i) for i in items if i]
        return ", ".join(items[:-1]) + (last if len(items) > 1 else "") + items[-1] if items else ""

    def topic_for(self, text: str) -> str | None:
        for t, rx in TOPIC_RX:
            if rx.search(text):
                return t
        return None

    def answer(self, text: str) -> str:
        for faq in self.data["company_faq"].get("faqs", []):
            if any(k.lower() in text.lower() for k in faq.get("keywords", [])) and faq.get("answer"):
                return faq["answer"]
        topic = self.topic_for(text)
        d = self.data
        if topic == "about" and d["company_profile"].get("what_we_do"):
            name = self.company_name
            return (f"I'm calling on behalf of {name}. " if name else "") + d["company_profile"]["what_we_do"]
        if topic == "location" and d["company_locations"].get("head_office_address"):
            return (f"Our head office is at {d['company_locations']['head_office_address']}.")
        if topic == "countries":
            cs, cities = d["company_locations"].get("operating_countries"), d["company_locations"].get("operating_cities")
            if cs or cities:
                parts = ([f"We operate in {self._join(cs)}"] if cs else []) + ([f"including {self._join(cities)}"] if cities else [])
                return " ".join(parts) + "."
        if topic == "brokers" and d["company_services"].get("works_with_brokers") is not None:
            return ("Yes, we work with brokers." if d["company_services"]["works_with_brokers"]
                    else "We do not currently work with brokers.")
        if topic == "property_types" and d["company_services"].get("property_types_handled"):
            return f"We handle {self._join(d['company_services']['property_types_handled'])}."
        if topic == "services" and d["company_services"].get("services"):
            return f"Our services include {self._join(d['company_services']['services'])}."
        if topic == "contact":
            c = d["company_contact_details"]
            phones = c.get("phone")
            parts = []
            if phones:
                parts.append("call us on " + (self._join(phones, " or ") if isinstance(phones, list) else phones))
            if c.get("email"):
                parts.append(f"email us at {c['email']}")
            msg = ("You can " + (", or ".join(parts)) + ".") if parts else ""
            if c.get("website"):
                msg = (msg + f" Our website is {c['website']}.").strip()
            if msg:
                return msg
        return UNKNOWN
