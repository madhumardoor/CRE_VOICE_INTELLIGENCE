"""Expands texting shortcuts and common Indian-English spoken forms for matching only.
The original text is always stored unchanged."""
import re

_MAP = {
    # common texting shortcuts
    "u": "you", "ur": "your", "r": "are", "im": "i'm", "ive": "i've",
    "dont": "don't", "doesnt": "doesn't", "cant": "can't", "wont": "won't",
    "didnt": "didn't", "isnt": "isn't", "wat": "what", "wht": "what",
    "pls": "please", "plz": "please", "thx": "thanks", "thnx": "thanks",
    "abt": "about", "bcoz": "because", "bcz": "because",
    "wanna": "want to", "gonna": "going to", "yr": "your", "dnt": "don't",
    "youll": "you'll", "whos": "who's", "whats": "what's", "thats": "that's",
    "whers": "where's", "hows": "how's", "ull": "you'll",
    # Indian English / spoken shortcuts
    "nope": "no", "yep": "yes", "yup": "yes", "ya": "yes", "nah": "no",
    "lemme": "let me", "gimme": "give me", "kinda": "kind of", "sorta": "sort of",
    "prolly": "probably", "def": "definitely", "defo": "definitely",
    # Indian number terms (keep lower for the regex key)
    "k": "thousand", "cr": "crore", "lk": "lakh", "lacs": "lakhs",
}
_RX = re.compile(r"\b(" + "|".join(re.escape(k) for k in _MAP) + r")\b", re.I)

# Phrase-level expansions (order matters — longer phrases first)
_PHRASE_MAP = [
    # "i'm the owner" / "i am owner" → keep but also normalise shorthand
    (re.compile(r"\bi am the owner\b", re.I), "i'm the owner"),
    (re.compile(r"\bam owner\b", re.I), "i'm the owner"),
    # "no idea" / "dont know" / "not sure" on their own
    (re.compile(r"\b(no idea|i have no idea|not at all sure)\b", re.I), "i don't know"),
    # "month end" / "end of month"
    (re.compile(r"\b(month end|end of (the )?month)\b", re.I), "end of month"),
    # "sq ft" / "sqft" / "sft" / "sq feet" normalization
    (re.compile(r"\b(sq\.?\s*ft\.?|sft|sq feet|sq\. feet)\b", re.I), "sqft"),
    # Indian city name shortcuts
    (re.compile(r"\bblr\b", re.I), "Bangalore"),
    (re.compile(r"\bmum\b|\bbom\b", re.I), "Mumbai"),
    (re.compile(r"\bdel\b|\bndls?\b", re.I), "Delhi"),
    (re.compile(r"\bhyd\b", re.I), "Hyderabad"),
    (re.compile(r"\bche\b|\bmaa\b|\bchn\b", re.I), "Chennai"),
    # "per sq ft" rate normalization
    (re.compile(r"\bper sq\.?\s*ft\.?\b", re.I), "per sqft"),
    (re.compile(r"\bpsf\b", re.I), "per sqft"),
]


def normalize_chat(text: str) -> str:
    # Apply phrase-level expansions first
    for rx, repl in _PHRASE_MAP:
        text = rx.sub(repl, text)
    # Then word-level shorthand
    text = _RX.sub(lambda m: _MAP[m.group(1).lower()], text)
    # Clean up spacing around punctuation
    return re.sub(r"\s+([,.!?])", r"\1", re.sub(r"\s{2,}", " ", text)).strip()