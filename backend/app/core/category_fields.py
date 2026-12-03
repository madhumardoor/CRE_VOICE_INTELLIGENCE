"""Configurable per-category attribute fields (spec section 3.1).

Property.attributes (JSONB) may only contain keys registered here. To add a
field, add it to this registry; no migration is needed.
"""
from app.core.enums import PropertyCategory as C

CATEGORY_FIELDS: dict[C, set[str]] = {
    C.office: {"grade", "floor", "furnishing", "parking", "power", "carpet_area",
               "built_up_area", "super_built_up_area"},
    C.warehouse: {"storage_capacity", "clear_height_m", "loading_docks", "truck_access",
                  "industrial_power", "floor_loading", "fire_safety", "storage_configuration"},
    C.retail: {"frontage_ft", "footfall", "floor", "visibility", "parking", "retail_type"},
    C.shopping_complex: {"frontage_ft", "footfall", "floor", "visibility", "parking", "retail_type"},
    C.industrial: {"industrial_zoning", "power_capacity", "manufacturing_suitability",
                   "logistics_access", "land_area", "built_up_area"},
    C.hotel: {"room_count", "star_classification", "occupancy", "facilities",
              "operating_status", "management_or_acquisition"},
    C.hospitality: {"room_count", "star_classification", "occupancy", "facilities",
                    "operating_status", "management_or_acquisition"},
    C.commercial_land: {"zoning", "permitted_use", "ownership", "road_access",
                        "development_potential"},
    C.coworking: {"seat_count", "grade", "furnishing", "parking", "operator_brand"},
    C.other: set(),
}


def validate_attributes(category: C, attributes: dict | None) -> None:
    unknown = set(attributes or {}) - CATEGORY_FIELDS[category]
    if unknown:
        raise ValueError(
            f"Unknown attribute(s) for category '{category.value}': {sorted(unknown)}. "
            f"Allowed: {sorted(CATEGORY_FIELDS[category])}"
        )
