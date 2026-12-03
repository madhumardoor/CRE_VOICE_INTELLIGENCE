"""Which agent handles the caller. Explicit statements by the caller win over a role hint
taken from a known contact type, and a role is never guessed from a bare property word."""
import re

from app.intelligence.entity_extractor import Extraction

# Phase 1 contact_type -> agent. Only a starting hint: the caller's own words override it.
CONTACT_TYPE_ROLE = {
    "corporate_tenant": "requirement", "corporate_buyer": "requirement",
    "property_owner": "inventory", "seller": "inventory", "developer": "inventory",
    "property_operator": "inventory", "facility_manager": "inventory", "inventory_manager": "inventory",
    "broker": "broker", "investor": "investor",
}

_BROKER = re.compile(
    r"\b(i'?m|i am|we are|we'?re|this is)\b.{0,25}\b(brokers?|brokerage|real estate agents?|property agents?|"
    r"consultants?|channel partners?)\b|\bmy clients?\b|\bour clients?\b|\bi have a client\b|"
    r"\bchannel partner\b|\bco-?broking\b", re.I)
COMMISSION_RX = re.compile(r"\b(commission|brokerage|revenue[- ]shar\w*|referral fee|co-?broking)\b", re.I)
_NEEDS = re.compile(r"\b(requirement|requirements|client|looking|need|needs|want|wanted|require|searching|seeking)\b", re.I)
_INVENTORY = re.compile(
    r"\b(i|we) (own|am selling|are selling|am leasing|are leasing|have (a|an|some|\d[\d,]*)\b[^.?!]{0,40}"
    r"\b(office|warehouse|building|property|land|plot|shop|space|floor|showroom|godown|factory|hotel|resort))\b|"
    r"\b(i|we) (want|wish|would like|plan|am planning|are planning) to (sell|lease out|rent out|let out)\b|"
    r"\blease out\b|\brent out\b|\bmy (property|building|warehouse|office|land|plot|shop|showroom)\b|"
    r"\bavailable (for|to) (lease|rent|sale)\b|\b(i'?m|i am|we are|we'?re) (the |an? )?(owner|landlord)s?\b", re.I)
_INVESTOR = re.compile(r"\b(invest(or|ors|ing|ment|ments)?|portfolio|yield|roi)\b", re.I)
_REQUIREMENT = re.compile(r"\b(need|needs|looking for|looking to|want|wanted|require|requirement|searching|"
                          r"seeking|interested in|in the market for)\b", re.I)

_CLIENT = re.compile(r"\b(client|clients|requirement|requirements|looking for|needs?|wants?|buyer|tenant)\b", re.I)
_LISTING = re.compile(r"\b(listing|listings|inventory|mandate|exclusive|available|have a (property|building|"
                      r"warehouse|office)|for (lease|rent|sale)|owner|landlord)\b", re.I)


def detect_role(text: str, ex: Extraction) -> tuple[str | None, bool]:
    """(role, strong). `strong` means the caller said it explicitly, so it may replace a role
    already chosen earlier in the conversation."""
    if _BROKER.search(text):
        return "broker", True
    inv = _INVENTORY.search(text)
    if inv and not _NEEDS.search(text):
        return "inventory", True
    if ex.transaction_type == "sell":
        return "inventory", True
    if _INVESTOR.search(text):
        return "investor", True
    if ex.transaction_type in ("lease", "buy") or _REQUIREMENT.search(text):
        return "requirement", False
    if COMMISSION_RX.search(text):
        return "broker", False
    return None, False


def detect_broker_focus(text: str) -> str | None:
    client, listing = bool(_CLIENT.search(text)), bool(_LISTING.search(text))
    if client and not listing:
        return "client_requirement"
    if listing and not client:
        return "listing"
    return None
