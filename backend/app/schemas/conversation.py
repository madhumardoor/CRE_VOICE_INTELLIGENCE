"""Structured extraction schemas (spec section 12). Unknown fields are null;
`inferred_fields` separates what the system inferred from what was stated."""
from pydantic import BaseModel, Field


class AreaOut(BaseModel):
    value: float | None = None
    min: float | None = None
    max: float | None = None
    unit: str | None = None


class MoneyOut(BaseModel):
    value: float | None = None
    min: float | None = None
    currency: str | None = None
    basis: str | None = None      # total | per_area
    period: str | None = None     # month | year
    area_unit: str | None = None
    original_text: str | None = None
    basis_inferred: bool = False


class TimelineOut(BaseModel):
    value: int | None = None
    unit: str | None = None
    kind: str | None = None


class PropertySpec(BaseModel):
    category: str | None = None
    transaction: str | None = None
    country: str | None = None
    city: str | None = None
    locality: str | None = None
    building_grade: str | None = None


class BaseExtraction(BaseModel):
    agent_type: str
    contact_type: str | None = None
    preferred_language: str | None = None
    contact_name: str | None = None
    organization: str | None = None
    missing_information: list[str] = Field(default_factory=list)
    inferred_fields: list[str] = Field(default_factory=list)
    corrections: list[dict] = Field(default_factory=list)
    follow_up_required: bool = False
    urgent: bool = False


class RequirementExtraction(BaseExtraction):
    property_requirement: PropertySpec = Field(default_factory=PropertySpec)
    area: AreaOut | None = None
    budget: MoneyOut | None = None
    timeline: TimelineOut | None = None
    site_visit_interest: bool | None = None
    site_visit_preference: str | None = None
    headcount: int | None = None


class InventoryExtraction(BaseExtraction):
    property: PropertySpec = Field(default_factory=PropertySpec)
    property_name: str | None = None
    available_area: AreaOut | None = None
    asking: MoneyOut | None = None
    availability: str | None = None
    listing_authority: bool | None = None
    verified: bool = False  # collected by phone/text: never treated as verified availability


class BrokerExtraction(BaseExtraction):
    brokerage_company: str | None = None
    operating_cities: list[str] = Field(default_factory=list)
    specializations: list[str] = Field(default_factory=list)
    has_active_listings: bool | None = None
    has_client_requirements: bool | None = None
    exclusive_mandate: bool | None = None
    collaboration_interest: bool | None = None
    commission_expectation_pct: float | None = None


class ManagementExtraction(BaseExtraction):
    managed_property: str | None = None
    city: str | None = None
    occupancy: str | None = None
    vacant_units: str | None = None
    maintenance_issue: str | None = None
    lease_expirations: str | None = None
    management_requirement: str | None = None


# ---------- API models ----------
class StartRequest(BaseModel):
    agent_type: str | None = Field(default=None, pattern="^(requirement|inventory|broker|management)$")
    contact_type: str | None = None
    contact_id: str | None = None
    contact_name: str | None = Field(default=None, max_length=80)
    phone: str | None = None


class StartResponse(BaseModel):
    session_id: str
    agent_type: str | None
    status: str
    opening_message: str


class MessageRequest(BaseModel):
    session_id: str
    text: str = Field(min_length=1, max_length=2000)


class MessageResponse(BaseModel):
    session_id: str
    reply: str
    intent: str
    domain: str
    agent_type: str | None
    status: str
    ended: bool
    escalation_requested: bool
    missing_slots: list[str]
    facts: dict
    guardrail_violations: list[str]
    engine: str = ""  # which engine produced this reply: "llm" or "rules"
    latency_ms: int = 0
