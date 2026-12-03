"""Domain enforcement in code (spec section 7). The assistant only discusses
commercial real estate, verified company information and the ongoing business
conversation. This runs BEFORE any agent or LLM and decides whether the message
may be answered at all."""
import re
from enum import Enum

from app.intelligence.intent_detector import is_question


class Domain(str, Enum):
    CRE = "cre"
    COMPANY = "company"
    SMALL_TALK = "small_talk"
    OFF_TOPIC = "off_topic"
    UNKNOWN = "unknown"


CRE_WORDS = re.compile(  # property-specific: these win even if an off-topic word is present
    r"\b(office|offices|warehouse|warehouses|godown|industrial|factory|retail|shop|showroom|"
    r"mall|shopping|co-?working|land|plot|hotel|resort|hospitality|property|properties|"
    r"commercial|lease|leasing|tenant|landlord|broker|brokerage|mandate|"
    r"commission|partnership|inventory|listing|listings|sq\.?\s?ft|sqft|square\s*f(ee|oo)t|sqm|square\s*met(re|er)s?|"
    r"acres?|hectares?|lakh|lakhs|crore|crores|possession|occupancy|vacant|vacancy|"
    r"maintenance|facility|parking|site visit|lock-?in|cam charges|rent|rental)\b", re.I)
WEAK_CRE_WORDS = re.compile(  # generic words: only count when no off-topic topic is detected
    r"\b(owner|budget|space|building|floor|deposit|square|sale|buy|sell|invest|investment|"
    r"investor|developer|manage|management)\b", re.I)

OFF_TOPIC = [
    ("sports", r"\b(cricket|ipl|football|soccer|tennis|badminton|hockey|nba|fifa|world cup|"
               r"olympics?|who won|final score|match score|the match|yesterday'?s match)\b"),
    ("politics", r"\b(politic\w*|election\w*|prime minister|chief minister|president|parliament|"
                 r"\bvote\b|voting|bjp|congress party|government policy)\b"),
    ("entertainment", r"\b(movie|movies|film|films|bollywood|hollywood|actor|actress|netflix|song|"
                      r"songs|singer|web series|celebrity|concert)\b"),
    ("programming", r"\b(python|javascript|java|c\+\+|html|css|sql|programming|coding|write (a |some )?code|"
                    r"debug|algorithm|function in|software bug)\b"),
    ("medical", r"\b(headache|fever|medicine|doctor|symptom\w*|diagnos\w*|disease|pain|diabetes|"
                r"prescription|treatment)\b"),
    ("personal_advice", r"\b(relationship|girlfriend|boyfriend|marriage advice|should i marry|"
                        r"my wife|my husband|breakup|dating|life advice)\b"),
    ("finance", r"\b(stock market|share price|stocks?|bitcoin|crypto\w*|mutual funds?|forex|"
                r"nifty|sensex|loan advice|tax advice)\b"),
    ("food", r"\b(restaurants?|cafes?|pizza|biryani|burger|food|menu|dessert|cook(ing)?|chef)\b"),
    ("shopping", r"\b(mobile phones?|smartphones?|iphone|android|laptops?|headphones?|televisions?|\btv\b|"
                 r"shoes|clothes|jeans|gadgets?|bike|motorcycle|second[- ]hand car|best (phone|car))\b"),
    ("residential", r"\b(residential|apartments?|flats?|villas?|bhk|\bpg\b|paying guest|independent house)\b"),
    ("trivia", r"\b(capital of|who invented|who discovered|how tall is|tell me a joke|joke|riddle|"
               r"write (me )?a (poem|story|song)|recipe|weather|horoscope|translate this)\b"),
]
OFF_TOPIC_RX = [(n, re.compile(rx, re.I)) for n, rx in OFF_TOPIC]

COMPANY_RX = re.compile(
    r"\b(your (company|firm|organi[sz]ation|business|team|office address|head ?office|website|services?)|"
    r"where are you (located|based|from)|where do you (work|operate)|where'?s your (office|company)|where is your|what do you do|what does your|who are you|"
    r"which (countries|cities)|do you (work|deal|operate|handle|offer)|what (services|properties|types)|what are (the )?propert\w+|which propert\w+|what (kind|kinds|type|types) of propert\w+|propert\w+ (do|does|can|will) (you|your)|propert\w+ you(\'?ll| will)? (lend|lease|handle|deal|offer)|"
    r"how can i (contact|reach)|your (phone|email|contact|address)|about (your|the) company|"
    r"what company|which company|who do you work for|operate in|work with brokers|"
    r"founder|who (founded|started|owns)|headquarters?|head ?office|your (website|email|number|clients|customers|"
    r"offices?|locations?|fees?|charges|brokerage)|do you charge|zero brokerage|gcc|key locations|"
    r"(which|what) (areas|locations) (do you|are you)|who are your (clients|customers)|why choose|what makes you)\b", re.I)

SMALL_TALK_RX = re.compile(
    r"^\s*(hi|hello|hey|namaste|good (morning|afternoon|evening)|thanks|thank you|bye|goodbye|"
    r"ok|okay|yes|no|sure|yeah|yep|nope|fine|alright|please|sorry|pardon|hmm+)\b[\s\w,.!?']{0,30}$", re.I)


def classify_domain(text: str) -> tuple[Domain, str | None]:
    """Returns (domain, off_topic_category). CRE words win over off-topic words, so a
    message mixing both is treated as business and only its business part is
    acted on (the agents never answer the unrelated part)."""
    if CRE_WORDS.search(text):
        # an explicit company question that also contains a CRE word ("what properties do you handle")
        if COMPANY_RX.search(text):
            return Domain.COMPANY, None
        return Domain.CRE, None
    for name, rx in OFF_TOPIC_RX:
        if rx.search(text):
            return Domain.OFF_TOPIC, name
    if WEAK_CRE_WORDS.search(text) and not is_question(text):  # "best phone to buy?" is not real estate
        return (Domain.COMPANY, None) if COMPANY_RX.search(text) else (Domain.CRE, None)
    if COMPANY_RX.search(text):
        return Domain.COMPANY, None
    if SMALL_TALK_RX.match(text):
        return Domain.SMALL_TALK, None
    return Domain.UNKNOWN, None  # the orchestrator decides whether an agent can use it as an answer
