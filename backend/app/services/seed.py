"""Synthetic development data. Nothing here is real: names are fictional, phone
numbers use a subscriber prefix (+910...) that cannot be allocated in India, and
emails use the reserved .invalid TLD. Records are keyed by uuid5 so re-running
the seed updates in place instead of duplicating."""
import uuid
from datetime import date, datetime, timezone
from decimal import Decimal as D

from sqlalchemy.orm import Session

from app.core import enums as E
from app.database.models import (Contact, InventoryHistory, Organization, Property,
                                 PropertyInventory, PropertyUnit, Requirement)

NS = uuid.UUID("6f1c2f3e-0000-4000-8000-00000000c0de")


def _id(kind: str, key: str) -> uuid.UUID:
    return uuid.uuid5(NS, f"{kind}:{key}")


ORGS = [  # key, name, type, city
    ("tenant1", "Synthetic Software Solutions Pvt Ltd", "corporate", "Bengaluru"),
    ("tenant2", "Synthetic Logistics India Pvt Ltd", "corporate", "Bengaluru"),
    ("tenant3", "Synthetic Retail Brands Ltd", "corporate", "Mumbai"),
    ("broker1", "Synthetic Realty Brokers LLP", "brokerage", "Bengaluru"),
    ("broker2", "Synthetic Gulf Property Advisors", "brokerage", "Dubai"),
    ("owner1", "Synthetic Estates Pvt Ltd", "owner_entity", "Bengaluru"),
    ("owner2", "Synthetic Industrial Parks Ltd", "developer", "Hosur"),
    ("op1", "Synthetic Facility Services Pvt Ltd", "operator", "Bengaluru"),
]

# key, org, name, designation, type, lang, city, country
CONTACTS = [
    ("t1", "tenant1", "Anil Synthetic", "Admin Head", "corporate_tenant", "en", "Bengaluru", "India"),
    ("t2", "tenant1", "Meera Synthetic", "Facilities Director", "corporate_tenant", "kn", "Bengaluru", "India"),
    ("t3", "tenant2", "Rohit Synthetic", "Supply Chain VP", "corporate_tenant", "hi", "Bengaluru", "India"),
    ("t4", "tenant3", "Sneha Synthetic", "Expansion Manager", "corporate_tenant", "en", "Mumbai", "India"),
    ("t5", "tenant3", "Vikram Synthetic", "CFO", "corporate_buyer", "hi", "Mumbai", "India"),
    ("i1", None, "Kavita Synthetic", "Private Investor", "investor", "en", "Bengaluru", "India"),
    ("b1", "broker1", "Suresh Synthetic", "Partner", "broker", "kn", "Bengaluru", "India"),
    ("b2", "broker1", "Farah Synthetic", "Associate", "broker", "hi", "Bengaluru", "India"),
    ("b3", "broker2", "Omar Synthetic", "Director", "broker", "en", "Dubai", "UAE"),
    ("o1", "owner1", "Lakshmi Synthetic", "Managing Director", "property_owner", "kn", "Bengaluru", "India"),
    ("o2", "owner2", "Prakash Synthetic", "Director", "property_owner", "en", "Hosur", "India"),
    ("o3", None, "Deepak Synthetic", "Individual Owner", "seller", "hi", "Bengaluru", "India"),
    ("p1", "op1", "Ritu Synthetic", "Operations Manager", "property_operator", "en", "Bengaluru", "India"),
    ("p2", "op1", "Manjunath Synthetic", "Facility Manager", "facility_manager", "kn", "Bengaluru", "India"),
]

# key, owner, name, category, locality, city, country, area, unit, grade, attributes
PROPERTIES = [
    ("pr1", "o1", "Synthetic Tech Park Tower A", "office", "Whitefield", "Bengaluru", "India", 120000, "sqft", "A",
     {"floor": "3-6", "furnishing": "bare shell", "parking": "1:1000 sqft", "power": "100% backup"}),
    ("pr2", "o1", "Synthetic Business Centre", "office", "Indiranagar", "Bengaluru", "India", 45000, "sqft", "B",
     {"floor": "2", "furnishing": "fully furnished"}),
    ("pr3", "o2", "Synthetic Logistics Hub", "warehouse", "Hoskote", "Bengaluru", "India", 250000, "sqft", "A",
     {"clear_height_m": 12, "loading_docks": 18, "truck_access": "40ft container", "fire_safety": "sprinklers"}),
    ("pr4", "o2", "Synthetic Industrial Estate Plot 7", "industrial", "Hosur Road", "Hosur", "India", 5, "acre", None,
     {"industrial_zoning": "I-2", "power_capacity": "2 MVA", "logistics_access": "NH 44"}),
    ("pr5", "o1", "Synthetic High Street Shop", "retail", "Commercial Street", "Bengaluru", "India", 2400, "sqft", None,
     {"frontage_ft": 22, "visibility": "corner", "retail_type": "high street"}),
    ("pr6", "o1", "Synthetic Galleria Mall", "shopping_complex", "Koramangala", "Bengaluru", "India", 300000, "sqft", None,
     {"footfall": "25000/day", "retail_type": "mall"}),
    ("pr7", "o3", "Synthetic CoWork Hub", "coworking", "HSR Layout", "Bengaluru", "India", 18000, "sqft", "B",
     {"seat_count": 350, "furnishing": "fully furnished"}),
    ("pr8", "o2", "Synthetic Commercial Land Parcel", "commercial_land", "Devanahalli", "Bengaluru", "India", 3.5, "acre", None,
     {"zoning": "commercial", "road_access": "60 ft road", "development_potential": "office park"}),
    ("pr9", "o3", "Synthetic Grand Hotel", "hotel", "MG Road", "Bengaluru", "India", 80000, "sqft", None,
     {"room_count": 120, "operating_status": "operating", "management_or_acquisition": "acquisition"}),
    ("pr10", "o1", "Synthetic Resort Retreat", "hospitality", "Nandi Hills", "Bengaluru", "India", 6, "acre", None,
     {"room_count": 40, "operating_status": "operating"}),
    ("pr11", "o1", "Synthetic Medical Suites", "other", "Jayanagar", "Bengaluru", "India", 9000, "sqft", "B", {}),
    ("pr12", "o2", "Synthetic Free Zone Warehouse", "warehouse", "Jebel Ali", "Dubai", "UAE", 20000, "sqm", None,
     {"clear_height_m": 10, "loading_docks": 6}),
]

# key, property, txn, status, area, unit, currency, rent, basis, period, price, avail, verified
INVENTORY = [
    ("inv1", "pr1", "lease", "available", 40000, "sqft", "INR", 95, "per_area", "month", None, date(2027, 1, 1), True),
    ("inv2", "pr2", "lease", "available", 12000, "sqft", "INR", 110, "per_area", "month", None, date(2026, 12, 15), True),
    ("inv3", "pr3", "lease", "partially_leased", 80000, "sqft", "INR", 28, "per_area", "month", None, date(2027, 2, 1), False),
    ("inv4", "pr4", "sell", "available", 5, "acre", "INR", None, None, None, 450000000, None, False),
    ("inv5", "pr5", "lease", "available", 2400, "sqft", "INR", 400, "per_area", "month", None, date(2026, 12, 1), True),
    ("inv6", "pr7", "lease", "available", 5000, "sqft", "INR", 1500000, "total", "month", None, None, False),
    ("inv7", "pr8", "sell", "available", 3.5, "acre", "INR", None, None, None, 700000000, None, False),
    ("inv8", "pr9", "sell", "available", 80000, "sqft", "INR", None, None, None, 2200000000, None, False),
    ("inv9", "pr12", "lease", "available", 10000, "sqm", "AED", 45, "per_area", "year", None, date(2027, 1, 15), False),
]

# key, contact, category, txn, city, locality, amin, amax, unit, currency, bmax, basis, period, grade, months, lang
REQUIREMENTS = [
    ("rq1", "t2", "office", "lease", "Bengaluru", "Whitefield", 30000, 40000, "sqft", "INR", 100, "per_area", "month", "A", 3, "kn"),
    ("rq2", "t3", "warehouse", "lease", "Bengaluru", "Hoskote", 50000, 80000, "sqft", "INR", 30, "per_area", "month", None, 2, "hi"),
    ("rq3", "t4", "retail", "lease", "Bengaluru", "Commercial Street", 2000, 3000, "sqft", "INR", 450, "per_area", "month", None, 1, "en"),
    ("rq4", "t5", "industrial", "buy", "Hosur", None, 4, 6, "acre", "INR", 500000000, None, None, None, 6, "hi"),
    ("rq5", "i1", "commercial_land", "investment", "Bengaluru", "Devanahalli", 2, 5, "acre", "INR", 800000000, None, None, None, 12, "en"),
    ("rq6", "i1", "hotel", "buy", "Bengaluru", None, None, None, None, "INR", 2500000000, None, None, None, 9, "en"),
    ("rq7", "t1", "coworking", "lease", "Bengaluru", "HSR Layout", 4000, 6000, "sqft", "INR", 1800000, "total", "month", None, 1, "en"),
    ("rq8", "b3", "warehouse", "lease", "Dubai", "Jebel Ali", 8000, 12000, "sqm", "AED", 50, "per_area", "year", None, 3, "en"),
]


def seed(db: Session) -> dict:
    now = datetime.now(timezone.utc)
    for k, name, typ, city in ORGS:
        db.merge(Organization(id=_id("org", k), name=name, org_type=E.OrganizationType(typ),
                              city=city, country="UAE" if city == "Dubai" else "India",
                              is_synthetic=True))
    db.flush()
    for i, (k, org, name, des, typ, lang, city, country) in enumerate(CONTACTS, start=1):
        db.merge(Contact(id=_id("contact", k), organization_id=_id("org", org) if org else None,
                         full_name=name, designation=des, contact_type=E.ContactType(typ),
                         phone=f"+9100000{i:05d}", email=f"{k}@example.invalid",
                         preferred_language=E.Language(lang), city=city, country=country,
                         profile={"specialization": ["office", "warehouse"], "cities": [city]}
                         if typ == "broker" else None, is_synthetic=True))
    db.flush()
    for k, owner, name, cat, loc, city, country, area, unit, grade, attrs in PROPERTIES:
        db.merge(Property(id=_id("property", k), owner_contact_id=_id("contact", owner), name=name,
                          category=E.PropertyCategory(cat), locality=loc, city=city, country=country,
                          total_area=D(str(area)), area_unit=E.AreaUnit(unit), building_grade=grade,
                          attributes=attrs, is_synthetic=True))
    db.flush()
    for label, floor, area in (("3A", "3", 20000), ("3B", "3", 20000), ("4A", "4", 20000)):
        db.merge(PropertyUnit(id=_id("unit", f"pr1-{label}"), property_id=_id("property", "pr1"),
                              unit_label=label, floor=floor, area=D(area), area_unit=E.AreaUnit.sqft))
    db.flush()
    for k, prop, txn, status, area, unit, cur, rent, basis, period, price, avail, verified in INVENTORY:
        iid = _id("inventory", k)
        existed = db.get(PropertyInventory, iid) is not None
        inv = db.merge(PropertyInventory(
            id=iid, property_id=_id("property", prop), transaction_type=E.TransactionType(txn),
            status=E.InventoryStatus(status), available_area=D(str(area)), area_unit=E.AreaUnit(unit),
            currency=cur, asking_rent=D(str(rent)) if rent else None, rent_basis=basis,
            rent_period=E.RentPeriod(period) if period else None,
            asking_price=D(str(price)) if price else None, availability_date=avail,
            verified=verified, verified_at=now if verified else None, source="synthetic seed"))
        if not existed:
            db.flush()
            db.add(InventoryHistory(inventory_id=iid, changed_at=now, change_type="created",
                                    changes={"source": "synthetic seed"}))
    for (k, contact, cat, txn, city, loc, amin, amax, unit, cur, bmax, basis, period, grade,
         months, lang) in REQUIREMENTS:
        db.merge(Requirement(
            id=_id("requirement", k), contact_id=_id("contact", contact),
            category=E.PropertyCategory(cat), transaction_type=E.TransactionType(txn),
            country="UAE" if city == "Dubai" else "India", city=city, locality=loc,
            area_min=D(str(amin)) if amin else None, area_max=D(str(amax)) if amax else None,
            area_unit=E.AreaUnit(unit) if unit else None, currency=cur,
            budget_max=D(str(bmax)), budget_basis=basis,
            budget_period=E.RentPeriod(period) if period else None, building_grade=grade,
            possession_within_months=months, preferred_language=E.Language(lang), is_synthetic=True))
    db.commit()
    return {"organizations": len(ORGS), "contacts": len(CONTACTS), "properties": len(PROPERTIES),
            "inventory": len(INVENTORY), "requirements": len(REQUIREMENTS)}
