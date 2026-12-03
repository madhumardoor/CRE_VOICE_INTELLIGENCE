from fastapi import APIRouter, Depends

from app.api.v1 import contacts, conversations, inventory, organizations, properties, requirements, tts
from app.core.security import require_api_key

api_router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])
for module in (organizations, contacts, properties, inventory, requirements, conversations, tts):
    api_router.include_router(module.router)
