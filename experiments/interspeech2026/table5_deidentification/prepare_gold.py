#!/usr/bin/env python3
"""
Narrow gold-label schema for DATE and LOCATION in your JSONL annotations.

Goal (practical + reviewer-friendly):
- Keep only *identifying* dates (calendar dates, exact times, years) and drop vague
  duration/relative-time phrases that aren't PHI-like.
- Keep only *specific* locations (addresses, streets, stations, hospitals/clinics/schools, venues)
  and drop broad regions/countries or generic “at home / in the city” style mentions.

Input JSONL format (per line):
{
  "session_id": "...",
  "segment_index": ...,
  "text": "...",
  "entities": [{"start_char":..., "end_char":..., "span_text":"...", "category":"DATE"|"LOCATION"|...}, ...]
}

Output: same JSONL but with DATE/LOCATION entities filtered.

Usage:
  python experiments/interspeech2026/table5_deidentification/prepare_gold.py --in gold.jsonl --out gold.narrow.jsonl
"""

import argparse
import json
import re
from typing import Dict, Any, List, Tuple

# ---------------------------
# DATE narrowing rules
# ---------------------------

MONTHS = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DOW = r"(mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:r(?:sday)?)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)"

# Strong "calendar-ish" date patterns: keep
RE_DATE_NUMERIC = re.compile(r"\b\d{1,2}[/-]\d{1,2}([/-]\d{2,4})?\b")          # 1/2/2024, 01-02-24
RE_DATE_ISO = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b")                          # 2024-01-02
RE_DATE_MONTHNAME = re.compile(rf"\b(\d{{1,2}}(st|nd|rd|th)?)\s+of\s+{MONTHS}\b", re.I)  # 7th of September
RE_DATE_MONTHNAME2 = re.compile(rf"\b{MONTHS}\s+\d{{1,2}}(st|nd|rd|th)?(,?\s+\d{{2,4}})?\b", re.I)  # Sep 7, 2024
RE_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")                                  # 1999, 2024
RE_TIME = re.compile(r"\b\d{1,2}(:\d{2})?\s*(am|pm)\b", re.I)                   # 2am, 2 a.m., 7:30pm
RE_TIME_RANGE = re.compile(r"\b\d{1,2}\s*(to|-|till)\s*\d{1,2}\s*(am|pm)?\b", re.I)  # 7 till 9pm (approx)
RE_DOW_ANCHORED = re.compile(rf"\b(next|last|this)\s+{DOW}\b", re.I)            # next Friday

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
    """
    Keep only identifying dates/times:
      - numeric dates, month-name dates, ISO dates
      - explicit years (optional; keep because may identify timeline)
      - clock times / time ranges
      - anchored weekdays like "next Friday"
    Drop:
      - vague durations: "two hours", "a few minutes", "three years" (non-calendar)
      - generic relatives: "today", "the day", "in the night", "summer time"
    """
    s = span.strip()

    # Keep strong calendar/time signals:
    if RE_DATE_NUMERIC.search(s): return True
    if RE_DATE_ISO.search(s): return True
    if RE_DATE_MONTHNAME.search(s): return True
    if RE_DATE_MONTHNAME2.search(s): return True
    if RE_TIME.search(s): return True
    if RE_TIME_RANGE.search(s): return True
    if RE_DOW_ANCHORED.search(s): return True

    # Optional: keep pure years (comment out if you want to keep more info)
    if RE_YEAR.search(s): return True

    # Drop vague/relative stuff
    if RE_VAGUE_DURATION.search(s): return False
    if RE_RELATIVE_GENERIC.search(s): return False

    # Default: drop (conservative in what we keep)
    return False


# ---------------------------
# LOCATION narrowing rules
# ---------------------------

# Keep if it looks like a specific named facility / address-level thing:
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

# Drop broad places to "keep information" (not too conservative)
RE_BROAD_PLACE = re.compile(
    r"\b("
    r"england|scotland|wales|uk|u\.k\.|britain|"
    r"europe|asia|africa|america|australia|"
    r"morocco|turkey|london|birmingham"  # EXAMPLE: you can decide to keep/drop cities below
    r")\b",
    re.I,
)

# Generic non-identifying locatives:
RE_GENERIC_LOC = re.compile(
    r"\b(home|here|there|in\s+town|in\s+the\s+city|city\s+centre|downtown|upstairs|downstairs)\b",
    re.I,
)

def keep_location_entity(span: str, keep_cities: bool = False) -> bool:
    """
    Keep only more identifying locations:
      - address/facility/venue-level: "New Street Station", "Sunny Hall", "Bishop Chaloner School"
    Drop:
      - generic "home / here / city centre"
      - broad region/country
      - optionally drop city names unless keep_cities=True
    """
    s = span.strip()

    # Always drop generic location mentions:
    if RE_GENERIC_LOC.search(s):
        return False

    # Keep facility/address-level cues:
    if RE_LOC_SUFFIX.search(s):
        return True

    # If it's a single token or short phrase without a facility suffix,
    # treat it as likely broad/less identifying → drop by default.
    # (You can relax this if you want to keep cities.)
    if not keep_cities:
        # If it matches a known broad place list, drop.
        if RE_BROAD_PLACE.search(s):
            return False
        # Otherwise, also drop unknown short spans
        # (helps avoid over-redacting conversational "place" words).
        return False

    # If keep_cities=True, keep spans that look like proper nouns (capitalized in original),
    # but note: your JSONL may not preserve original casing in span_text.
    # We'll keep by default here.
    return True


# ---------------------------
# Main filter
# ---------------------------

def filter_entities(ex: Dict[str, Any], keep_cities: bool) -> Dict[str, Any]:
    text = ex.get("text", "")
    ents = ex.get("entities", []) or []

    new_ents: List[Dict[str, Any]] = []
    for e in ents:
        cat = (e.get("category") or "").upper()
        # Retrieve span_text or try to substring (if text index/offsets valid):
        span = e.get("span_text")
        if not span and "start_char" in e and "end_char" in e:
            try:
                span = text[e["start_char"]:e["end_char"]]
            except:
                span = ""
        if not span: span = ""

        if cat == "DATE":
            if keep_date_entity(span):
                new_ents.append(e)
            else:
                pass # dropped
        elif cat == "LOCATION":
            if keep_location_entity(span, keep_cities=keep_cities):
                new_ents.append(e)
            else:
                pass # dropped
        else:
            new_ents.append(e)

    ex["entities"] = new_ents
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input gold JSONL")
    ap.add_argument("--out", dest="out", required=True, help="Output filtered JSONL")
    ap.add_argument("--keep-cities", action="store_true",
                    help="If set, keep city-level LOCATIONs (otherwise keep only facility/address-level).")
    args = ap.parse_args()

    kept_date = 0
    dropped_date = 0
    kept_loc = 0
    dropped_loc = 0

    with open(args.inp, "r", encoding="utf-8") as f_in, open(args.out, "w", encoding="utf-8") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)

            # count before for DATE/LOCATION
            before = ex.get("entities", []) or []
            b_date = sum(1 for e in before if (e.get("category","").upper() == "DATE"))
            b_loc  = sum(1 for e in before if (e.get("category","").upper() == "LOCATION"))

            # filter
            ex2 = filter_entities(ex, keep_cities=args.keep_cities)

            # count after
            after = ex2.get("entities", []) or []
            a_date = sum(1 for e in after if (e.get("category","").upper() == "DATE"))
            a_loc  = sum(1 for e in after if (e.get("category","").upper() == "LOCATION"))

            kept_date += a_date
            dropped_date += (b_date - a_date)
            kept_loc += a_loc
            dropped_loc += (b_loc - a_loc)

            f_out.write(json.dumps(ex2, ensure_ascii=False) + "\n")

    print("Done.")
    print(f"DATE kept={kept_date} dropped={dropped_date}")
    print(f"LOCATION kept={kept_loc} dropped={dropped_loc}")


if __name__ == "__main__":
    main()
