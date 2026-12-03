"""Conversation memory (Phase 2): per-conversation state plus a small in-process store.

The store is in memory on purpose. Calls, transcripts and consent tables belong to a later
phase, so nothing is persisted yet and state is lost on restart. `to_dict`/`from_dict`
give the JSON shape a database-backed store can reuse unchanged."""
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

MAX_TURNS = 200  # oldest turns are dropped beyond this; slots are never dropped


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Turn:
    role: str            # "user" | "assistant"
    text: str
    at: str = field(default_factory=_now)
    meta: dict = field(default_factory=dict)


@dataclass
class ConversationState:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # new -> discovery -> collecting -> confirming -> complete -> ended
    stage: str = "new"
    role: str | None = None            # requirement | inventory | broker | investor
    role_hint: str | None = None       # from a known contact type; the caller's own words override it
    contact_id: str | None = None
    language: str = "en"
    slots: dict = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)       # slots the caller declined / did not know
    ask_counts: dict = field(default_factory=dict)         # question key -> times asked
    pending: str | None = None         # question key last asked
    last_question: str | None = None
    confused_count: int = 0
    discovery_asks: int = 0
    flags: dict = field(default_factory=dict)  # opt_out, human_requested, urgent, callback ...
    result: dict | None = None
    turns: list[Turn] = field(default_factory=list)
    created_at: str = field(default_factory=_now)

    def add(self, role: str, text: str, **meta) -> None:
        self.turns.append(Turn(role=role, text=text, meta=meta))
        if len(self.turns) > MAX_TURNS:
            del self.turns[: len(self.turns) - MAX_TURNS]

    def history(self, n: int = 12) -> list[dict]:
        return [{"role": t.role, "content": t.text} for t in self.turns[-n:]]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ConversationState":
        d = dict(d)
        d["turns"] = [Turn(**t) for t in d.get("turns", [])]
        return cls(**d)


class ConversationStore:
    """Thread-safe in-memory store keyed by conversation id."""

    def __init__(self):
        self._items: dict[str, ConversationState] = {}
        self._lock = threading.Lock()

    def create(self, **kwargs) -> ConversationState:
        state = ConversationState(**kwargs)
        with self._lock:
            self._items[state.id] = state
        return state

    def get(self, conversation_id: str) -> ConversationState | None:
        with self._lock:
            return self._items.get(str(conversation_id))

    def save(self, state: ConversationState) -> None:
        with self._lock:
            self._items[state.id] = state

    def delete(self, conversation_id: str) -> bool:
        with self._lock:
            return self._items.pop(str(conversation_id), None) is not None

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
