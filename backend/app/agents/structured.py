from app.intelligence.conversation_memory import ConversationMemory
from app.intelligence.entity_extractor import CITY_COUNTRY
from app.schemas.conversation import AreaOut, MoneyOut, PropertySpec, TimelineOut


def area(v):
    return AreaOut(**v) if v else None


def money(v):
    return MoneyOut(**{k: v.get(k) for k in MoneyOut.model_fields if k in v}) if v else None


def timeline(v):
    return TimelineOut(**v) if isinstance(v, dict) else None


def prop_spec(mem: ConversationMemory, cat_key="property_category") -> tuple[PropertySpec, list[str]]:
    city = mem.get("city")
    inferred = [k for k, f in mem.facts.items() if f.source == "inferred"]
    country = None
    if city:
        country = CITY_COUNTRY.get(city, "India")
        inferred.append("country")
    return PropertySpec(category=mem.get(cat_key), transaction=mem.get("transaction_type"), country=country,
                        city=city, locality=mem.get("locality"), building_grade=mem.get("building_grade")), inferred


def common(mem: ConversationMemory, agent, contact_type):
    return dict(agent_type=agent.agent_type, contact_type=contact_type, preferred_language=mem.language,
                contact_name=mem.get("contact_name"), organization=mem.get("organization"),
                missing_information=agent.missing(mem), corrections=mem.corrections(),
                follow_up_required=bool(mem.facts) and not mem.flags.get("opted_out"),
                urgent=bool(mem.flags.get("urgent")))
