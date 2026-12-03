import uuid
from datetime import datetime, timezone

from fastapi import HTTPException
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.agents.orchestrator import AGENTS, Orchestrator, SessionState, select_agent
from app.database.models import AgentSession, ContactSuppression, Contact, ConversationMessage
from app.intelligence.conversation_memory import ConversationMemory


def is_suppressed(db: Session, contact_id, phone) -> bool:
    conds = []
    if contact_id:
        conds.append(ContactSuppression.contact_id == contact_id)
    if phone:
        conds.append(ContactSuppression.phone == phone)
    return bool(conds) and db.scalars(select(ContactSuppression.id).where(or_(*conds)).limit(1)).first() is not None


def _add_msg(db, session_id, seq, speaker, text, intent=None, domain=None, language="en"):
    db.add(ConversationMessage(session_id=session_id, seq=seq, speaker=speaker, text=text, intent=intent,
                               domain=domain, language=language, created_at=datetime.now(timezone.utc)))


def start_session(db: Session, orch: Orchestrator, *, agent_type, contact_type, contact_id, phone, contact_name=None):
    contact = None
    if contact_id:
        contact = db.get(Contact, uuid.UUID(contact_id))
        if contact is None:
            raise HTTPException(422, f"contact_id {contact_id} does not exist")
        phone = phone or contact.phone
        contact_type = contact_type or contact.contact_type.value
    if is_suppressed(db, contact.id if contact else None, phone):
        raise HTTPException(403, "This contact has opted out. No conversation may be started.")
    agent_type = agent_type or select_agent("", contact_type)
    st = SessionState(agent_type=agent_type, contact_type=contact_type)
    name = (contact_name or (contact.full_name if contact else None) or "").strip()
    if name:  # the lead's name from the CRM / call list: used to greet them and never asked for again
        st.memory.flags["callee_name"] = name[:80]
    opening = orch.opening_message(st)
    row = AgentSession(contact_id=contact.id if contact else None, phone=phone, contact_type=contact_type,
                       agent_type=agent_type, status="active", memory=st.memory.model_dump(mode="json"))
    db.add(row)
    db.flush()
    _add_msg(db, row.id, 0, "assistant", opening)
    db.commit()
    return row, opening


def handle_message(db: Session, orch: Orchestrator, session_id: str, text: str):
    try:
        sid = uuid.UUID(session_id)
    except ValueError as exc:
        raise HTTPException(422, "session_id is not a valid UUID") from exc
    row = db.get(AgentSession, sid)
    if row is None:
        raise HTTPException(404, "Session not found")
    st = SessionState(memory=ConversationMemory.model_validate(row.memory), agent_type=row.agent_type,
                      contact_type=row.contact_type, status=row.status)
    res = orch.handle(st, text)
    seq = len(row.messages)
    _add_msg(db, sid, seq, "customer", text, res.intent, res.domain, st.memory.language)
    _add_msg(db, sid, seq + 1, "assistant", res.reply, None, res.domain, st.memory.language)

    if res.opt_out:  # enforced in the database, not just in the reply text
        if row.contact_id or row.phone:
            db.add(ContactSuppression(contact_id=row.contact_id, phone=row.phone, reason="opt_out",
                                      source_session_id=sid, created_at=datetime.now(timezone.utc)))
            st.memory.flags["suppression_recorded"] = True
        else:
            st.memory.flags["suppression_recorded"] = False  # anonymous test session: nothing to suppress
    row.memory = st.memory.model_dump(mode="json")
    row.agent_type, row.status = st.agent_type, st.status
    row.escalation_requested = bool(st.memory.flags.get("escalation_requested"))
    row.language = st.memory.language
    if st.status != "active":
        row.ended_at = datetime.now(timezone.utc)
    db.commit()
    agent = AGENTS.get(st.agent_type) if st.agent_type else None
    return row, res, (agent.missing(st.memory) if agent else [])
