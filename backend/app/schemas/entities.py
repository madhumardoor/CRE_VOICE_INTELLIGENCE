import re
import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator, model_validator
from typing_extensions import Annotated

from app.core import enums as E
from app.core.category_fields import validate_attributes
from app.schemas.common import ORMModel

Currency = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]  # ISO 4217 shape
Positive = Annotated[Decimal, Field(gt=0)]
_E164 = re.compile(r"^\+[1-9]\d{6,14}$")


# ---------- Organizations ----------
class OrganizationBase(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    org_type: E.OrganizationType
    country: str | None = None
    city: str | None = None
    website: str | None = None
    notes: str | None = None


class OrganizationCreate(OrganizationBase):
    pass


class OrganizationUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    org_type: E.OrganizationType | None = None
    country: str | None = None
    city: str | None = None
    website: str | None = None
    notes: str | None = None


class OrganizationOut(OrganizationBase, ORMModel):
    id: uuid.UUID
    is_synthetic: bool
    created_at: datetime
    updated_at: datetime


# ---------- Contacts ----------
def _check_phone(v: str | None) -> str | None:
    if v is not None and not _E164.match(v):
        raise ValueError("phone must be in E.164 format, e.g. +919000000001")
    return v


class ContactBase(BaseModel):
    organization_id: uuid.UUID | None = None
    full_name: str = Field(min_length=1, max_length=255)
    designation: str | None = None
    contact_type: E.ContactType
    phone: str | None = None
    email: str | None = None
    preferred_language: E.Language | None = None
    country: str | None = None
    city: str | None = None
    profile: dict | None = None

    _phone = field_validator("phone")(_check_phone)

    @field_validator("email")
    @classmethod
    def _email(cls, v):
        if v is not None and not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", v):
            raise ValueError("invalid email")
        return v


class ContactCreate(ContactBase):
    pass


class ContactUpdate(BaseModel):
    organization_id: uuid.UUID | None = None
    full_name: str | None = Field(default=None, min_length=1, max_length=255)
    designation: str | None = None
    contact_type: E.ContactType | None = None
    phone: str | None = None
    email: str | None = None
    preferred_language: E.Language | None = None
    country: str | None = None
    city: str | None = None
    profile: dict | None = None

    _phone = field_validator("phone")(_check_phone)


class ContactOut(ContactBase, ORMModel):
    id: uuid.UUID
    is_synthetic: bool
    created_at: datetime
    updated_at: datetime


# ---------- Properties ----------
class PropertyBase(BaseModel):
    owner_contact_id: uuid.UUID | None = None
    owner_organization_id: uuid.UUID | None = None
    name: str = Field(min_length=1, max_length=255)
    category: E.PropertyCategory
    address: str | None = None
    locality: str | None = None
    city: str = Field(min_length=1)
    country: str = "India"
    total_area: Positive | None = None
    area_unit: E.AreaUnit | None = None
    building_grade: Literal["A", "B", "C"] | None = None
    attributes: dict | None = None

    @model_validator(mode="after")
    def _check(self):
        if self.total_area is not None and self.area_unit is None:
            raise ValueError("area_unit is required when total_area is given")
        validate_attributes(self.category, self.attributes)
        return self


class PropertyCreate(PropertyBase):
    pass


class PropertyUpdate(BaseModel):
    owner_contact_id: uuid.UUID | None = None
    owner_organization_id: uuid.UUID | None = None
    name: str | None = Field(default=None, min_length=1, max_length=255)
    category: E.PropertyCategory | None = None
    address: str | None = None
    locality: str | None = None
    city: str | None = None
    country: str | None = None
    total_area: Positive | None = None
    area_unit: E.AreaUnit | None = None
    building_grade: Literal["A", "B", "C"] | None = None
    attributes: dict | None = None


class PropertyOut(PropertyBase, ORMModel):
    id: uuid.UUID
    is_synthetic: bool
    created_at: datetime
    updated_at: datetime


# ---------- Units ----------
class UnitCreate(BaseModel):
    unit_label: str = Field(min_length=1, max_length=80)
    floor: str | None = None
    area: Positive | None = None
    area_unit: E.AreaUnit | None = None
    attributes: dict | None = None

    @model_validator(mode="after")
    def _check(self):
        if self.area is not None and self.area_unit is None:
            raise ValueError("area_unit is required when area is given")
        return self


class UnitOut(UnitCreate, ORMModel):
    id: uuid.UUID
    property_id: uuid.UUID


# ---------- Inventory ----------
class InventoryBase(BaseModel):
    property_id: uuid.UUID
    unit_id: uuid.UUID | None = None
    transaction_type: Literal[E.TransactionType.lease, E.TransactionType.sell]
    status: E.InventoryStatus = E.InventoryStatus.available
    available_area: Positive | None = None
    area_unit: E.AreaUnit | None = None
    currency: Currency | None = None
    asking_rent: Positive | None = None
    rent_basis: Literal["total", "per_area"] | None = None
    rent_period: E.RentPeriod | None = None
    asking_price: Positive | None = None
    security_deposit: Decimal | None = Field(default=None, ge=0)
    lock_in_months: int | None = Field(default=None, ge=0)
    availability_date: date | None = None
    exclusive_mandate: bool | None = None
    source: str | None = None

    @model_validator(mode="after")
    def _check(self):
        if self.available_area is not None and self.area_unit is None:
            raise ValueError("area_unit is required when available_area is given")
        money = self.asking_rent or self.asking_price or self.security_deposit
        if money is not None and self.currency is None:
            raise ValueError("currency is required when any amount is given")
        if self.asking_rent is not None and (self.rent_period is None or self.rent_basis is None):
            raise ValueError("rent_period (month|year) and rent_basis (total|per_area) are "
                             "required with asking_rent; monthly and annual rent are never assumed")
        if self.rent_basis == "per_area" and self.asking_rent is not None and self.area_unit is None:
            raise ValueError("area_unit is required for per_area rent")
        if self.transaction_type == E.TransactionType.lease and self.asking_price is not None:
            raise ValueError("asking_price applies to sale inventory, not lease")
        if self.transaction_type == E.TransactionType.sell and self.asking_rent is not None:
            raise ValueError("asking_rent applies to lease inventory, not sale")
        return self


class InventoryCreate(InventoryBase):
    pass


class InventoryUpdate(BaseModel):
    """Partial update. Rent/price fields are validated against the stored record."""
    status: E.InventoryStatus | None = None
    available_area: Positive | None = None
    area_unit: E.AreaUnit | None = None
    currency: Currency | None = None
    asking_rent: Positive | None = None
    rent_basis: Literal["total", "per_area"] | None = None
    rent_period: E.RentPeriod | None = None
    asking_price: Positive | None = None
    security_deposit: Decimal | None = Field(default=None, ge=0)
    lock_in_months: int | None = Field(default=None, ge=0)
    availability_date: date | None = None
    exclusive_mandate: bool | None = None
    source: str | None = None


class InventoryVerify(BaseModel):
    verified: bool = True
    source: str = Field(min_length=1)


class InventoryOut(InventoryBase, ORMModel):
    id: uuid.UUID
    verified: bool
    verified_at: datetime | None
    created_at: datetime
    updated_at: datetime


class InventoryHistoryOut(ORMModel):
    id: uuid.UUID
    inventory_id: uuid.UUID
    changed_at: datetime
    change_type: str
    changes: dict | None


# ---------- Requirements ----------
class RequirementBase(BaseModel):
    contact_id: uuid.UUID
    category: E.PropertyCategory
    transaction_type: E.TransactionType
    country: str | None = None
    city: str | None = None
    locality: str | None = None
    area_min: Positive | None = None
    area_max: Positive | None = None
    area_unit: E.AreaUnit | None = None
    currency: Currency | None = None
    budget_min: Positive | None = None
    budget_max: Positive | None = None
    budget_basis: Literal["total", "per_area"] | None = None
    budget_period: E.RentPeriod | None = None
    building_grade: Literal["A", "B", "C"] | None = None
    possession_within_months: int | None = Field(default=None, ge=0)
    preferred_language: E.Language | None = None
    notes: str | None = None
    attributes: dict | None = None

    @model_validator(mode="after")
    def _check(self):
        if (self.area_min or self.area_max) and self.area_unit is None:
            raise ValueError("area_unit is required when an area is given")
        if self.area_min and self.area_max and self.area_min > self.area_max:
            raise ValueError("area_min cannot exceed area_max")
        if (self.budget_min or self.budget_max):
            if self.currency is None:
                raise ValueError("currency is required when a budget is given")
            if self.budget_min and self.budget_max and self.budget_min > self.budget_max:
                raise ValueError("budget_min cannot exceed budget_max")
            if self.transaction_type == E.TransactionType.lease and (
                    self.budget_period is None or self.budget_basis is None):
                raise ValueError("lease budgets need budget_period (month|year) and "
                                 "budget_basis (total|per_area)")
        return self


class RequirementCreate(RequirementBase):
    pass


class RequirementUpdate(BaseModel):
    status: E.RequirementStatus | None = None
    notes: str | None = None
    attributes: dict | None = None


class RequirementOut(RequirementBase, ORMModel):
    id: uuid.UUID
    status: E.RequirementStatus
    is_synthetic: bool
    created_at: datetime
    updated_at: datetime
