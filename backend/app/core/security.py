import secrets

from fastapi import Depends, HTTPException, status
from fastapi.security import APIKeyHeader

from app.core.config import get_settings

_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Depends(_header)) -> str:
    """Phase 1 authentication: static API keys from the environment.
    Fails closed: if no keys are configured, every request is rejected."""
    valid = get_settings().api_key_set
    if key and any(secrets.compare_digest(key, v) for v in valid):
        return key
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")
