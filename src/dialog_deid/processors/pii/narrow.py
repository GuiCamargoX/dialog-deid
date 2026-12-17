"""
Narrowing logic for PII entities.

Filters broad DATE and LOCATION entities to keep only identifying information.
"""

import re
from typing import List
from dialog_deid.core.types import Entity

# =============================================================================
# FILTERING LOGIC
# =============================================================================

MONTHS = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DOW = r"(mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:r(?:sday)?)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)"

# Strong "calendar-ish" date patterns: keep
RE_DATE_NUMERIC = re.compile(r"\b\d{1,2}[/-]\d{1,2}([/-]\d{2,4})?\b")
RE_DATE_ISO = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b")
RE_DATE_MONTHNAME = re.compile(rf"\b(\d{{1,2}}(st|nd|rd|th)?)\s+of\s+{MONTHS}\b", re.I)
RE_DATE_MONTHNAME2 = re.compile(rf"\b{MONTHS}\s+\d{{1,2}}(st|nd|rd|th)?(,?\s+\d{{2,4}})?\b", re.I)
RE_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")
RE_TIME = re.compile(r"\b\d{1,2}(:\d{2})?\s*(am|pm)\b", re.I)
RE_TIME_RANGE = re.compile(r"\b\d{1,2}\s*(to|-|till)\s*\d{1,2}\s*(am|pm)?\b", re.I)
RE_DOW_ANCHORED = re.compile(rf"\b(next|last|this)\s+{DOW}\b", re.I)

# Vague / non-PHI-ish temporal expressions: drop
RE_VAGUE_DURATION = re.compile(
    r"\b("
    r"a\s+few|few|couple|several|many|some|"
    r"\d+\s+"
    r")?(second|seconds|minute|minutes|hour|hours|day|days|week|weeks|month|months|year|years)\b",
    re.I,
)
RE_RELATIVE_GENERIC = re.compile(
    rf"\b(today|yesterday|tomorrow|tonight|now|recently|lately|currently|earlier|later|"
    rf"summer|winter|spring|autumn|fall)\b",
    re.I,
)

def keep_date_entity(span: str) -> bool:
    s = span.strip()
    if RE_DATE_NUMERIC.search(s): return True
    if RE_DATE_ISO.search(s): return True
    if RE_DATE_MONTHNAME.search(s): return True
    if RE_DATE_MONTHNAME2.search(s): return True
    if RE_TIME.search(s): return True
    if RE_TIME_RANGE.search(s): return True
    if RE_DOW_ANCHORED.search(s): return True
    if RE_YEAR.search(s): return True
    
    if RE_VAGUE_DURATION.search(s): return False
    if RE_RELATIVE_GENERIC.search(s): return False
    return False

# Location patterns
RE_LOC_SUFFIX = re.compile(
    r"\b("
    r"street|st\.|road|rd\.|avenue|ave\.|lane|ln\.|drive|dr\.|close|court|ct\.|place|pl\.|"
    r"station|stn|airport|gatwick|heathrow|"
    r"hospital|clinic|surgery|practice|"
    r"school|college|university|uni|"
    r"centre|center|hall|house|building|campus|"
    r"park|plaza|square|mall"
    r")\b",
    re.I,
)

RE_BROAD_PLACE = re.compile(
    r"\b("
    r"england|scotland|wales|uk|u\.k\.|britain|"
    r"europe|asia|africa|america|australia|"
    r"morocco|turkey|london|birmingham"
    r")\b",
    re.I,
)

RE_GENERIC_LOC = re.compile(
    r"\b(home|here|there|in\s+town|in\s+the\s+city|city\s+centre|downtown|upstairs|downstairs)\b",
    re.I,
)

def keep_location_entity(span: str, keep_cities: bool = False) -> bool:
    s = span.strip()
    if RE_GENERIC_LOC.search(s): return False
    if RE_LOC_SUFFIX.search(s): return True
    
    if not keep_cities:
        if RE_BROAD_PLACE.search(s): return False
        return False
        
    return True

def apply_narrowing(entities: List[Entity], keep_cities: bool = False) -> List[Entity]:
    """
    Filter entities to keep only identifying DATE and LOCATION.
    
    Args:
        entities: List of detected entities.
        keep_cities: If True, keep city-level locations.
        
    Returns:
        Filtered list of entities.
    """
    new_ents: List[Entity] = []
    
    for e in entities:
        cat = str(e.category).upper()
        span = e.span_text
        
        if cat == "DATE":
            if keep_date_entity(span):
                new_ents.append(e)
            # else drop
        elif cat == "LOCATION":
            if keep_location_entity(span, keep_cities=keep_cities):
                new_ents.append(e)
            # else drop
        else:
            # Keep Name, ID, Contact, Org, etc. as is
            new_ents.append(e)
            
    return new_ents
