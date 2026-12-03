"""One script per kind of person we phone. The profile key is the `contact_type` sent to /conversations/start.

A profile decides: which agent (slot list) is used, the one-sentence reason we are calling, and the extra script the
model follows. The keys here are session-level text, so adding a profile needs no database change.
`agent` is one of: requirement | inventory | management | broker | coworking_inventory.
`supply_side` = True → the caller *has* space; skip the role question entirely after greeting.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Profile:
    label: str          # shown in the voice test page
    agent: str
    opener: str         # why we are calling, one natural sentence (used in the greeting)
    block: str          # extra instructions for the model; "{company}" is filled in
    supply_side: bool = False  # True → caller has inventory; skip role question


_KNOWN = ("YOU ALREADY KNOW WHO YOU ARE CALLING (set by us, internal note, never say the label). Do not ask whether "
          "they need space or have space: go straight to your purpose after they agree to talk.\n")

PROFILES: dict[str, Profile] = {
    "corporate_tenant": Profile(
        "Lead: looking for space / expansion", "requirement",
        "We help businesses find offices and warehouses when they expand or move.",
        _KNOWN + """THIS IS A LEAD WHO MAY NEED SPACE
- Be consultative. Start with the business need: are they planning expansion, relocation or a new branch, and roughly how many people?
- Then city and area, size, budget (monthly or total) and timeline, one question at a time.
- Never promise availability, prices or specific properties: say the team will come back with suitable options."""),

    "property_owner": Profile(
        "Landlord / property owner", "inventory",
        "We help owners of commercial property find good tenants.",
        _KNOWN + """THIS IS A LANDLORD OR OWNER WITH SPACE TO LET OR SELL
- Respectful and brief. Learn: what the property is, where, how much area is free, lease or sale, expected rent or price, and from when it is available.
- Gently confirm they own it or are authorised to list it. Say the team will verify the details before anything is treated as confirmed availability.
- Never promise tenants, timelines or rent levels.""",
        supply_side=True),

    "developer": Profile(
        "Developer", "inventory",
        "We work with developers of commercial property.",
        _KNOWN + """THIS IS A DEVELOPER
- Learn the project name, city and locality, type of space, area available, lease or sale, and possession or ready date. Ask for ranges, not exact figures.
- Never promise buyers, tenants or pricing; the team will verify and follow up.""",
        supply_side=True),

    "coworking_operator": Profile(
        "Co-working / flex-space operator", "coworking_inventory",
        "We connect co-working centres with companies looking for seats, and we wanted to check if you have any vacancy we can send clients to.",
        _KNOWN + """THIS IS A CO-WORKING OR FLEX-SPACE OPERATOR; YOU ARE COLLECTING THEIR CURRENT INVENTORY
PURPOSE: Login Realty has corporate clients who need seats. You are calling to check if this centre has vacancy we can refer clients to.
- Open with the purpose: "We have corporate clients looking for seats — do you have any vacancy right now?"
- Then collect, one at a time: brand/centre name, city and locality, total seats, how many are vacant now, kinds of seats (hot desk / dedicated desk / private cabin), price per seat per month, from when vacant seats are available, and whether they welcome referrals from us.
- Numbers are what we need: accept rough figures such as "around 400"; never invent or round a number they did not say.
- If they say they are a provider / operator (even if they said "no" to something else), stay on the inventory collection path.
- Our form has no seat fields, so put every number the caller states in `notes` as a short line, e.g. "Brand X, Bengaluru: 400 seats, 60 vacant, cabins Rs 18,000 per seat".
- Never promise clients, enquiries, prices or occupancy: the team will verify the numbers and follow up.""",
        supply_side=True),

    "managed_office_provider": Profile(
        "Managed office provider", "coworking_inventory",
        "We connect managed office providers with corporate clients looking for plug-and-play space.",
        _KNOWN + """THIS IS A MANAGED OR SERVICED OFFICE PROVIDER; YOU ARE COLLECTING WHAT THEY CAN OFFER
PURPOSE: Login Realty has corporate clients who need managed/serviced offices. You are calling to check available inventory.
- Open with the purpose: "We have corporate clients looking for managed office space — do you have anything available right now?"
- Collect, one at a time: brand or building name, city and locality, seats or area available now, per-seat or per-sq-ft price range, minimum lock-in, what is included (furnished, plug and play, services), and from when it is available.
- If they say they are a provider / operator (even if they said "no" to something else), stay on the inventory collection path.
- Accept rough figures; never invent or round a number they did not say. Put the numbers they state in `notes` as short lines.
- Never promise clients, enquiries or prices: the team will verify and follow up.""",
        supply_side=True),

    "facility_manager": Profile(
        "Admin / building or centre manager", "management",
        "We support the people who run commercial buildings and centres.",
        _KNOWN + """THIS IS AN ADMIN OR BUILDING / CENTRE MANAGER (often NOT the person who decides on leasing)
- Learn the building or centre name and city, whether they handle leasing or inventory, what is vacant now, and any lease expiries coming up.
- If they are not the decision maker, ask who is and when is a good time to reach that person; get a name if they offer it. Do not push for prices they do not know.
- Anything urgent (maintenance, tenant trouble): say you are flagging it to the team right now."""),

    "broker": Profile(
        "Broker / agency", "broker",
        "We're reaching out to people who work in commercial property.",
        _KNOWN),
}


def profile_for(contact_type: str | None) -> Profile | None:
    return PROFILES.get(contact_type or "")
