import uuid
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.agents.factory import build_orchestrator
from app.agents.orchestrator import AGENTS, Orchestrator
from app.database.models import AgentSession
from app.database.session import get_db
from app.intelligence import formatting as F
from app.intelligence.conversation_memory import ConversationMemory
from app.schemas.conversation import MessageRequest, MessageResponse, StartRequest, StartResponse
from app.services import conversation_service as svc

router = APIRouter(prefix="/conversations", tags=["conversations"])


@lru_cache
def get_orchestrator() -> Orchestrator:
    return build_orchestrator()


def _facts_view(mem: ConversationMemory) -> dict:
    return {k: {"value": f.value, "display": F.describe(k, f.value), "source": f.source,
                "previous_values": [h["value"] for h in f.history]} for k, f in mem.facts.items()}


@router.post("/start", response_model=StartResponse, status_code=201)
def start(body: StartRequest, db: Session = Depends(get_db), orch: Orchestrator = Depends(get_orchestrator)):
    row, opening = svc.start_session(db, orch, agent_type=body.agent_type, contact_type=body.contact_type,
                                     contact_id=body.contact_id, phone=body.phone,
                                     contact_name=body.contact_name)
    return StartResponse(session_id=str(row.id), agent_type=row.agent_type, status=row.status, opening_message=opening)


@router.post("/message", response_model=MessageResponse)
def message(body: MessageRequest, db: Session = Depends(get_db), orch: Orchestrator = Depends(get_orchestrator)):
    row, res, missing = svc.handle_message(db, orch, body.session_id, body.text)
    return MessageResponse(session_id=str(row.id), reply=res.reply, intent=res.intent, domain=res.domain,
                           agent_type=res.agent_type, status=res.status, ended=res.ended,
                           escalation_requested=res.escalation_requested, missing_slots=missing,
                           facts=_facts_view(ConversationMemory.model_validate(row.memory)),
                           guardrail_violations=res.guardrail_violations,
                           engine=getattr(res, "engine", ""), latency_ms=getattr(res, "latency_ms", 0))


@router.get("/{session_id}")
def get_conversation(session_id: uuid.UUID, db: Session = Depends(get_db)):
    row = db.get(AgentSession, session_id)
    if row is None:
        raise HTTPException(404, "Session not found")
    mem = ConversationMemory.model_validate(row.memory)
    agent = AGENTS.get(row.agent_type) if row.agent_type else None
    return {
        "session_id": str(row.id), "agent_type": row.agent_type, "status": row.status, "language": row.language,
        "contact_id": str(row.contact_id) if row.contact_id else None,
        "escalation_requested": row.escalation_requested, "started_at": row.created_at, "ended_at": row.ended_at,
        "messages": [{"seq": m.seq, "speaker": m.speaker, "text": m.text, "intent": m.intent, "domain": m.domain}
                     for m in row.messages],
        "facts": _facts_view(mem), "flags": mem.flags,
        "structured": agent.structured(mem, row.contact_type).model_dump() if agent else None,
    }
