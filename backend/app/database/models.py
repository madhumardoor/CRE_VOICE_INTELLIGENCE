"""Phase 1 tables: organizations, contacts, properties, property_units,
property_inventory (+ inventory_history), requirements.

The remaining tables from the spec (calls, transcripts, consent, suppression,
etc.) are deliberately deferred to the phases that need them.
"""
import uuid
from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import (Boolean, Date, DateTime, Enum, ForeignKey, Index, Numeric,
                        String, Text, UniqueConstraint)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core import enums as E
from app.database.base import Base, JsonType, TimestampMixin, UUIDPrimaryKeyMixin


def _enum(e):
    # Stored as VARCHAR + CHECK, so adding values never needs ALTER TYPE.
    return Enum(e, native_enum=False, length=40, values_callable=lambda x: [m.value for m in x],
                create_constraint=True, name=f"ck_{e.__name__.lower()}")


class Organization(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "organizations"
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    org_type: Mapped[E.OrganizationType] = mapped_column(_enum(E.OrganizationType), nullable=False)
    country: Mapped[str | None] = mapped_column(String(80))
    city: Mapped[str | None] = mapped_column(String(120))
    website: Mapped[str | None] = mapped_column(String(255))
    notes: Mapped[str | None] = mapped_column(Text)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    contacts: Mapped[list["Contact"]] = relationship(back_populates="organization")
    __table_args__ = (Index("ix_organizations_name", "name"),)


class Contact(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "contacts"
    organization_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("organizations.id"))
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    designation: Mapped[str | None] = mapped_column(String(120))
    contact_type: Mapped[E.ContactType] = mapped_column(_enum(E.ContactType), nullable=False)
    phone: Mapped[str | None] = mapped_column(String(32), unique=True)  # E.164
    email: Mapped[str | None] = mapped_column(String(255))
    preferred_language: Mapped[E.Language | None] = mapped_column(_enum(E.Language))
    country: Mapped[str | None] = mapped_column(String(80))
    city: Mapped[str | None] = mapped_column(String(120))
    # Broker-specific details live here until the Broker agent phase.
    profile: Mapped[dict | None] = mapped_column(JsonType)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    organization: Mapped[Organization | None] = relationship(back_populates="contacts")
    __table_args__ = (Index("ix_contacts_type", "contact_type"), Index("ix_contacts_org", "organization_id"))


class Property(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "properties"
    owner_contact_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("contacts.id"))
    owner_organization_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("organizations.id"))
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[E.PropertyCategory] = mapped_column(_enum(E.PropertyCategory), nullable=False)
    address: Mapped[str | None] = mapped_column(Text)
    locality: Mapped[str | None] = mapped_column(String(120))
    city: Mapped[str] = mapped_column(String(120), nullable=False)
    country: Mapped[str] = mapped_column(String(80), nullable=False, default="India")
    total_area: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    area_unit: Mapped[E.AreaUnit | None] = mapped_column(_enum(E.AreaUnit))
    building_grade: Mapped[str | None] = mapped_column(String(8))
    attributes: Mapped[dict | None] = mapped_column(JsonType)  # category-specific fields
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    units: Mapped[list["PropertyUnit"]] = relationship(back_populates="property", cascade="all, delete-orphan")
    inventory: Mapped[list["PropertyInventory"]] = relationship(back_populates="property")
    __table_args__ = (Index("ix_properties_cat_city", "category", "city", "locality"),)


class PropertyUnit(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "property_units"
    property_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("properties.id"), nullable=False)
    unit_label: Mapped[str] = mapped_column(String(80), nullable=False)
    floor: Mapped[str | None] = mapped_column(String(20))
    area: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    area_unit: Mapped[E.AreaUnit | None] = mapped_column(_enum(E.AreaUnit))
    attributes: Mapped[dict | None] = mapped_column(JsonType)
    property: Mapped[Property] = relationship(back_populates="units")
    __table_args__ = (UniqueConstraint("property_id", "unit_label", name="uq_unit_per_property"),)


class PropertyInventory(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Availability record. `verified` stays False until a human or authorised
    source confirms it, so downstream voice agents never present unverified
    availability as confirmed."""
    __tablename__ = "property_inventory"
    property_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("properties.id"), nullable=False)
    unit_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("property_units.id"))
    transaction_type: Mapped[E.TransactionType] = mapped_column(_enum(E.TransactionType), nullable=False)
    status: Mapped[E.InventoryStatus] = mapped_column(_enum(E.InventoryStatus), nullable=False,
                                                      default=E.InventoryStatus.available)
    available_area: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    area_unit: Mapped[E.AreaUnit | None] = mapped_column(_enum(E.AreaUnit))
    currency: Mapped[str | None] = mapped_column(String(3))  # ISO 4217
    asking_rent: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))
    rent_basis: Mapped[str | None] = mapped_column(String(20))  # total | per_area
    rent_period: Mapped[E.RentPeriod | None] = mapped_column(_enum(E.RentPeriod))
    asking_price: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))
    security_deposit: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))
    lock_in_months: Mapped[int | None]
    availability_date: Mapped[date | None] = mapped_column(Date)
    exclusive_mandate: Mapped[bool | None] = mapped_column(Boolean)
    verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    source: Mapped[str | None] = mapped_column(String(120))
    property: Mapped[Property] = relationship(back_populates="inventory")
    history: Mapped[list["InventoryHistory"]] = relationship(back_populates="inventory")
    __table_args__ = (Index("ix_inventory_status", "status", "transaction_type"),)


class InventoryHistory(UUIDPrimaryKeyMixin, Base):
    """Append-only change log; spec: 'Preserve inventory history'."""
    __tablename__ = "inventory_history"
    inventory_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("property_inventory.id"), nullable=False)
    changed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    change_type: Mapped[str] = mapped_column(String(20), nullable=False)  # created | updated
    changes: Mapped[dict | None] = mapped_column(JsonType)  # {field: {"old":..,"new":..}}
    inventory: Mapped[PropertyInventory] = relationship(back_populates="history")


class Requirement(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "requirements"
    contact_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("contacts.id"), nullable=False)
    category: Mapped[E.PropertyCategory] = mapped_column(_enum(E.PropertyCategory), nullable=False)
    transaction_type: Mapped[E.TransactionType] = mapped_column(_enum(E.TransactionType), nullable=False)
    country: Mapped[str | None] = mapped_column(String(80))
    city: Mapped[str | None] = mapped_column(String(120))
    locality: Mapped[str | None] = mapped_column(String(120))
    area_min: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    area_max: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    area_unit: Mapped[E.AreaUnit | None] = mapped_column(_enum(E.AreaUnit))
    currency: Mapped[str | None] = mapped_column(String(3))
    budget_min: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))
    budget_max: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))
    budget_basis: Mapped[str | None] = mapped_column(String(20))  # total | per_area
    budget_period: Mapped[E.RentPeriod | None] = mapped_column(_enum(E.RentPeriod))
    building_grade: Mapped[str | None] = mapped_column(String(8))
    possession_within_months: Mapped[int | None]
    preferred_language: Mapped[E.Language | None] = mapped_column(_enum(E.Language))
    status: Mapped[E.RequirementStatus] = mapped_column(_enum(E.RequirementStatus), nullable=False,
                                                        default=E.RequirementStatus.open)
    notes: Mapped[str | None] = mapped_column(Text)
    attributes: Mapped[dict | None] = mapped_column(JsonType)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    __table_args__ = (Index("ix_requirements_lookup", "category", "city", "status"),)


# ---------------- Phase 2: conversations ----------------
class AgentSession(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """One conversation. `memory` holds the language-independent ConversationMemory as JSON."""
    __tablename__ = "agent_sessions"
    contact_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("contacts.id"))
    phone: Mapped[str | None] = mapped_column(String(32))
    contact_type: Mapped[str | None] = mapped_column(String(40))
    agent_type: Mapped[str | None] = mapped_column(String(20))
    channel: Mapped[str] = mapped_column(String(20), default="text", nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="active", nullable=False)
    language: Mapped[str] = mapped_column(String(8), default="en", nullable=False)
    memory: Mapped[dict] = mapped_column(JsonType, nullable=False)
    escalation_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    messages: Mapped[list["ConversationMessage"]] = relationship(
        back_populates="session", order_by="ConversationMessage.seq")
    __table_args__ = (Index("ix_sessions_contact", "contact_id"), Index("ix_sessions_status", "status"))


class ConversationMessage(UUIDPrimaryKeyMixin, Base):
    """Original-language message text; never replaced by a normalised version."""
    __tablename__ = "conversation_messages"
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("agent_sessions.id"), nullable=False)
    seq: Mapped[int] = mapped_column(nullable=False)
    speaker: Mapped[str] = mapped_column(String(12), nullable=False)  # customer | assistant
    text: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str] = mapped_column(String(8), default="en", nullable=False)
    intent: Mapped[str | None] = mapped_column(String(30))
    domain: Mapped[str | None] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    session: Mapped[AgentSession] = relationship(back_populates="messages")
    __table_args__ = (UniqueConstraint("session_id", "seq", name="uq_message_seq"),)


class ContactSuppression(UUIDPrimaryKeyMixin, Base):
    """Do-not-contact list. Checked before any conversation starts."""
    __tablename__ = "contact_suppression"
    contact_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("contacts.id"))
    phone: Mapped[str | None] = mapped_column(String(32))
    reason: Mapped[str] = mapped_column(String(40), nullable=False, default="opt_out")
    source_session_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("agent_sessions.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    __table_args__ = (Index("ix_suppression_phone", "phone"), Index("ix_suppression_contact", "contact_id"))
