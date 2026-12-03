from enum import Enum


class PropertyCategory(str, Enum):
    office = "office"
    warehouse = "warehouse"
    industrial = "industrial"
    retail = "retail"
    shopping_complex = "shopping_complex"
    coworking = "coworking"
    commercial_land = "commercial_land"
    hotel = "hotel"
    hospitality = "hospitality"
    other = "other"


class TransactionType(str, Enum):
    lease = "lease"
    buy = "buy"
    sell = "sell"
    property_management = "property_management"
    investment = "investment"


class ContactType(str, Enum):
    corporate_tenant = "corporate_tenant"
    corporate_buyer = "corporate_buyer"
    property_owner = "property_owner"
    broker = "broker"
    seller = "seller"
    investor = "investor"
    developer = "developer"
    property_operator = "property_operator"
    facility_manager = "facility_manager"
    inventory_manager = "inventory_manager"


class OrganizationType(str, Enum):
    corporate = "corporate"
    brokerage = "brokerage"
    developer = "developer"
    owner_entity = "owner_entity"
    operator = "operator"
    investor = "investor"
    other = "other"


class AreaUnit(str, Enum):
    sqft = "sqft"
    sqm = "sqm"
    acre = "acre"
    hectare = "hectare"


class RentPeriod(str, Enum):
    month = "month"
    year = "year"


class InventoryStatus(str, Enum):
    available = "available"
    partially_leased = "partially_leased"
    leased = "leased"
    sold = "sold"
    withdrawn = "withdrawn"


class RequirementStatus(str, Enum):
    open = "open"
    matched = "matched"
    closed = "closed"


class Language(str, Enum):
    en = "en"
    kn = "kn"
    hi = "hi"
