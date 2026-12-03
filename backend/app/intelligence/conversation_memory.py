"""Language-independent conversation memory (spec 4.7). Facts are stored as
structured values, never as text in a particular language, so a customer who
switches language keeps one combined requirement. Corrections are preserved in
each fact's history."""
from typing import Any

from pydantic import BaseModel, Field


class Fact(BaseModel):
    value: Any
    source: str = "stated"  # "stated" by the customer, or "inferred" by the system
    turn: int = 0
    history: list[dict] = Field(default_factory=list)  # previous values, oldest first


class ConversationMemory(BaseModel):
    facts: dict[str, Fact] = Field(default_factory=dict)
    pending_slot: str | None = None
    asked: dict[str, int] = Field(default_factory=dict)
    turn: int = 0
    language: str = "en"
    flags: dict[str, Any] = Field(default_factory=dict)

    def get(self, key: str, default=None):
        f = self.facts.get(key)
        return f.value if f else default

    def has(self, key: str) -> bool:
        return key in self.facts

    def is_inferred(self, key: str) -> bool:
        f = self.facts.get(key)
        return bool(f and f.source == "inferred")

    def set(self, key: str, value: Any, source: str = "stated") -> str:
        """Returns 'new', 'changed' or 'same'. Stated facts are never overwritten
        by inferred ones; replaced values are kept in history."""
        old = self.facts.get(key)
        if old is None:
            self.facts[key] = Fact(value=value, source=source, turn=self.turn)
            return "new"
        if source == "inferred" and old.source == "stated":
            return "same"
        if old.value == value:
            if source == "stated" and old.source == "inferred":
                old.source = "stated"
            return "same"
        old.history.append({"value": old.value, "turn": old.turn, "source": old.source})
        old.value, old.source, old.turn = value, source, self.turn
        return "changed"

    def add_to_list(self, key: str, items: list) -> str:
        cur = list(self.get(key) or [])
        merged = cur + [i for i in items if i not in cur]
        if merged == cur:
            return "same"
        return self.set(key, merged)

    def corrections(self) -> list[dict]:
        return [{"field": k, "previous": f.history[-1]["value"], "current": f.value}
                for k, f in self.facts.items() if f.history]
