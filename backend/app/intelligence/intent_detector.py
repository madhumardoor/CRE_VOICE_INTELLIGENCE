import re
from enum import Enum


class Intent(str, Enum):
    OPT_OUT = "opt_out"
    ASK_IDENTITY = "ask_identity"
    HUMAN_REQUEST = "human_request"
    CONTACT_REQUEST = "contact_request"   # caller asks for a phone/WhatsApp number to reach us
    CALLBACK = "callback_request"
    END_REQUEST = "end_request"
    UPSET = "upset"
    CONFUSED = "confused"
    GOODBYE = "goodbye"
    GREETING = "greeting"
    AFFIRM = "affirm"
    DENY = "deny"
    INFORMATION = "information"


_STRONG_OPT = re.compile(
    r"\b(again|ever|anymore|any more|never|no more|no further|remove (me|my number)|unsubscribe|"
    r"take me off|dnd|do not disturb|stop (calling|contacting|these|the calls?)|blacklist|block (me|my number)|"
    r"leave me alone|go away|stop (bothering|harassing|disturbing|pestering)|don'?t bother me)\b", re.I)
_OPT = re.compile(
    r"\b(don'?t|do not|never|stop|quit)\s+(call|calling|contact|contacting|phone|ring|disturb|bother)\w*\b|"
    r"\bno (more|further) (calls?|contact)\b|\bremove (me|my number)\b|\btake me off\b|\bunsubscribe\b|"
    r"\bdo not disturb\b|\bdnd\b|\bstop (these )?calls?\b|\bleave me alone\b|\bgo away\b|"
    r"\bstop (bothering|harassing|disturbing|pestering)\b|\bdon'?t bother me\b", re.I)
_TIMEWORDS = re.compile(r"\b(later|tomorrow|another time|next week|evening|morning|afternoon|tonight|"
                        r"right now|at the moment|now|after \w+|in an hour|next month|weekend|monday|"
                        r"tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)
_IDENTITY = re.compile(r"\bwho (are|r) (you|u)\b|\bwho is (this|calling|speaking)\b|\bwho'?s (this|calling)\b|"
                       r"\bwho am i (talking|speaking)\b|\bmay i know who\b|\bwhat'?s your name\b|\bare you (a |an )?(human|real|robot|bot|ai|machine|person|computer|recording)\b|"
                       r"\b(from|calling from|calling you from) where\b|\bwhere (are|r) (you|u) calling\b|\bwhere('?s| is) this (call )?from\b|"
                       r"\b(which|what) (company|firm|organi[sz]ation)\b|\bwho (do|did) you (work|call)\b|\bwho called\b|"
                       r"\bis this (a )?(recording|robot|bot|machine)\b|\bam i (talking|speaking) to (a )?(human|robot|bot|machine)\b", re.I)
_HUMAN = re.compile(
    r"\b(speak|talk|connect|transfer|put me through|pass me)\b.*\b(human|person|agent|representative|executive|manager|"
    r"someone|somebody|team member|staff|supervisor)\b|\b(human|real person|live agent|representative)\b|"
    r"\bsomeone (from|in) your team\b", re.I)
# Caller wants our contact number / WhatsApp to reach us or share details
_CONTACT_REQ = re.compile(
    r"\b(can i get|give me|share|send|what'?s|what is|do you have)\b.{0,30}\byour (number|contact|wh?a?ts?a+p+|phone|mobile|cell)\b"
    r"|\b(your )?(number|contact|wh?a?ts?a+p+|phone|mobile)\b.{0,30}\b(so (that )?i can|to (send|share|contact|call|message))\b"
    r"|\b(wh?a?ts?a+p+|wp)\b.{0,20}\b(number|no\.?|contact|details)\b"
    r"|\b(number|contact|phone|mobile|wh?a?ts?a+p+).{0,20}\b(so (that )?i can|to share|to send|to contact)\b"
    r"|\bget (your|the|a) (number|contact|wh?a?ts?a+p+)\b"
    r"|\b(i want to|can i|please) (wh?a?ts?a+p+|message|text) (you|ur)\b", re.I)

_CALLBACK = re.compile(
    r"\b(call|ring|contact|reach|phone)\b.*\b(back|later|tomorrow|another time|next week|evening|morning|"
    r"afternoon|tonight|after)\b|\bcall ?back\b|\b(busy|in a meeting|driving|not a good time|bad time|"
    r"not now|can'?t talk|cannot talk|can'?t speak|not convenient|inconvenient|call me later|not available|"
    r"unavailable|on another call)\b|"
    r"\b(i'?m|i am|we are|am)\s+(now\s+)?(having|eating|at)\s+(my\s+)?(breakfast|lunch|dinner|meal|tea|coffee)\b|"
    r"\b(later|tomorrow|after( that| this| lunch| work)?|evening|morning|tonight|next week)\b.*\b(call|ring|contact|reach)( me)?\b", re.I)
_END = re.compile(r"\b(stop (this|it|that)|enough|not interested|no interest|leave it|that'?s enough|"
                  r"end (this|the) (call|chat|conversation)|hang up|disconnect)\b", re.I)
_UPSET = re.compile(
    r"\b(stupid|idiot|useless|nonsense|rubbish|bullshit|crap|shut up|fool|moron|bloody|damn|waste of (my )?time|"
    r"annoying|irritating|terrible|pathetic|worst|hate this|frustrat\w*|annoyed|irritated|angry|fed up|sick of|bored)\b|\bnot (at all )?(accurate|helpful|working|good)\b|"
    r"\b(doesn'?t|does not|isn'?t|is not) (work|working|help|helping|make sense)\b|\bmakes? no sense\b|"
    r"\byou (keep|are|r) (asking|repeating|wasting)|\bsame question\b|\bagain and again\b|\bf+u+c+k\w*", re.I)
_CONFUSED = re.compile(
    r"\b(don'?t|do not) (understand|get (it|that))\b|\bwhat do you mean\b|\bconfus(ed|ing)\b|"
    r"\bcan you (explain|repeat|clarify|simplify)\b|\bsay that again\b|\bnot sure what you mean\b|"
    r"\bwhat does that mean\b|^\s*(huh|what|why|where|when|which|how|who|pardon|sorry)\s*\??\s*$", re.I)
_GOODBYE = re.compile(r"\b(bye|goodbye|good ?night|thanks|thank you|that'?s (all|it)|that is all|"
                      r"nothing (else|more)|no that'?s it|we'?re done)\b", re.I)
_GREETING = re.compile(r"^\s*(hi|hello|hey|namaste|good (morning|afternoon|evening))\b", re.I)
_AFFIRM = re.compile(r"^\s*(yes|yeah|yep|yup|sure|ok|okay|correct|right|definitely|of course|absolutely|"
                     r"go ahead|please do|that'?s right|fine|alright|sounds good)\b", re.I)
_DENY = re.compile(r"^\s*(no|nope|nah|not really|not interested|never mind)\b", re.I)
URGENT = re.compile(r"\b(urgent(ly)?|emergency|fire|flood(ed|ing)?|leak(age|ing)?|power (outage|failure|cut)|"
                    r"collapse|short circuit|safety (issue|hazard)|gas leak)\b", re.I)


# Minimal multilingual safety net: a customer must be able to stop calls in any supported language even
# before full Kannada/Hindi support (Phase 3) exists. Opt-out always wins.
_OPT_ML = re.compile(
    r"ಕರೆ\s*ಮಾಡಬೇಡ|ಫೋನ್\s*ಮಾಡಬೇಡ|ಕರೆ\s*ಮಾಡ(ಬೇಡಿ|ಬೇಡ)|"
    r"कॉल\s*मत|फ़?ोन\s*मत|फोन\s*न\s*करें|कॉल\s*न\s*करें|परेशान\s*मत|दोबारा\s*कॉल\s*मत|"
    r"\b(call|phone|fone)\s+(mat|nahi|nahin)\s+(karo|karna|kijiye|kariye)\b|\bmat\s+(call|phone)\s+karo\b", re.I)
_Q_START = re.compile(r"^\s*(what|which|who|whom|whose|where|when|why|how|is|are|am|do|does|did|can|could|will|would|"
                      r"should|shall|may|tell me|explain|recommend|suggest|give me|show me)\b", re.I)
_SITE_VISIT = re.compile(r"\bsite visits?\b|\bvisit (the |a )?(site|property|building|office|space)\b|"
                         r"\b(see|view) the (property|site|space|building)\b", re.I)
_PRICE_Q = re.compile(r"\b(rent|price|cost|rate|rates|charges?|how much|available|availability|vacancy)\b", re.I)


def is_question(text: str) -> bool:
    """Interrogative form. Very short messages ("Whitefield?") are treated as answers, not questions."""
    if len(text.split()) <= 3:
        return False
    return text.rstrip().endswith("?") or bool(_Q_START.match(text))


def is_site_visit_request(text: str) -> bool:
    return bool(_SITE_VISIT.search(text))


def is_price_question(text: str) -> bool:
    return is_question(text) and bool(_PRICE_Q.search(text))


def is_opt_out(text: str) -> bool:
    if _OPT_ML.search(text):
        return True
    if not _OPT.search(text):
        return False
    if _STRONG_OPT.search(text):
        return True
    # "don't call me now / tomorrow" is a callback preference, not an opt-out.
    return not _TIMEWORDS.search(text)


def detect_intent(text: str) -> Intent:
    """First match wins; ordered by how much the system must react (opt-out first)."""
    words = len(text.split())
    if is_opt_out(text):
        return Intent.OPT_OUT
    if _IDENTITY.search(text):
        return Intent.ASK_IDENTITY
    if _HUMAN.search(text):
        return Intent.HUMAN_REQUEST
    if _CONTACT_REQ.search(text):
        return Intent.CONTACT_REQUEST
    if _CALLBACK.search(text) or (re.search(r"\b(don'?t|do not) call me\b", text, re.I) and _TIMEWORDS.search(text)):
        return Intent.CALLBACK
    if _END.search(text):
        return Intent.END_REQUEST
    if _UPSET.search(text):
        return Intent.UPSET
    if _CONFUSED.search(text):
        return Intent.CONFUSED
    if words <= 8 and _GOODBYE.search(text):
        return Intent.GOODBYE
    if words <= 6 and _GREETING.match(text):
        return Intent.GREETING
    if _AFFIRM.match(text):
        return Intent.AFFIRM
    if _DENY.match(text):
        return Intent.DENY
    return Intent.INFORMATION


_CONCRETE_TIME = re.compile(
    r"\b(later|tomorrow|tonight|evening|morning|afternoon|next (week|month)|weekend|monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday|after (lunch|work|dinner|\d+)|in (an? |\d+ )?(hour|hours|minutes?|mins?|days?)|"
    r"at \d|\d\s?(am|pm)|o'?clock)\b", re.I)


def has_time_hint(text: str) -> bool:
    """True only for a concrete callback time. 'not available now' says WHEN NOT to call, not when to."""
    return bool(_CONCRETE_TIME.search(text))