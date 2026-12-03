import logging

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from sqlalchemy import text

from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.database.session import engine

setup_logging(get_settings().log_level)
log = logging.getLogger("cre")

app = FastAPI(title="CRE Voice Intelligence", version="0.1.0",
              description="Phase 1: foundation backend (organizations, contacts, properties, "
                          "inventory, requirements).")
app.include_router(api_router)


@app.get("/voice-test", include_in_schema=False)
def voice_test():
    """Browser microphone test page for the conversation engine (it asks for your API key; the page itself is static)."""
    return FileResponse(Path(__file__).parent / "static" / "voice_test.html")


@app.get("/health", tags=["system"])
def health():
    """Unauthenticated liveness + DB connectivity check."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"status": "ok", "database": "up"}
    except Exception:  # noqa: BLE001
        log.exception("health check: database unreachable")
        return {"status": "degraded", "database": "down"}
