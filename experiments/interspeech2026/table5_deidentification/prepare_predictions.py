#!/usr/bin/env python3
"""
Narrow predictions schema for DATE and LOCATION, matching the gold-label narrowing logic.

This script recursively processes a directory of prediction JSONL files (e.g., from Presidio),
filters out vague DATEs and broad LOCATIONs, and saves them to a new output directory
preserving the structure.

Usage:
  python experiments/interspeech2026/table5_deidentification/prepare_predictions.py --in data/pii_annotations_presidio --out data/pii_annotations_presidio_narrow
"""

import argparse
import json
import re
import os
from pathlib import Path
from typing import Dict, Any, List

# =============================================================================
# FILTERING LOGIC (Copied from prepare_gold.py for consistency)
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

# =============================================================================
# MAIN PROCESSING
# =============================================================================

def filter_entities(ex: Dict[str, Any], keep_cities: bool) -> Dict[str, Any]:
    text = ex.get("text", "")
    ents = ex.get("entities", []) or []

    new_ents: List[Dict[str, Any]] = []
    for e in ents:
        cat = (e.get("category") or "").upper()

        # Get span text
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
            # else drop
        elif cat == "LOCATION":
            if keep_location_entity(span, keep_cities=keep_cities):
                new_ents.append(e)
            # else drop
        else:
            # Keep Name, ID, Contact, Org, etc. as is
            new_ents.append(e)

    ex["entities"] = new_ents
    return ex

def process_file(in_path: Path, out_path: Path, keep_cities: bool):
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(in_path, "r", encoding="utf-8") as f_in, open(out_path, "w", encoding="utf-8") as f_out:
            for line in f_in:
                if not line.strip():
                    continue
                ex = json.loads(line)
                filtered_ex = filter_entities(ex, keep_cities=keep_cities)
                f_out.write(json.dumps(filtered_ex, ensure_ascii=False) + "\n")
    except Exception as e:
        raise ValueError("Could not filter predictions") from e

def main():
    parser = argparse.ArgumentParser(description="Filter prediction JSONLs")
    parser.add_argument("--in", dest="input_dir", required=True, help="Input directory")
    parser.add_argument("--out", dest="output_dir", required=True, help="Output directory")
    parser.add_argument("--keep-cities", action="store_true", help="Keep city-level LOCATIONs")
    args = parser.parse_args()

    input_path = Path(args.input_dir)
    output_path = Path(args.output_dir)

    if not input_path.exists():
        parser.error("Prediction directory not found. Check --in.")

    print("Filtering predictions...")

    files = list(input_path.rglob("*.jsonl"))
    print(f"Found {len(files)} files to process...")

    for f in files:
        # Compute relative path to preserve structure
        rel_path = f.relative_to(input_path)
        out_file = output_path / rel_path
        process_file(f, out_file, args.keep_cities)

    print("Done.")

if __name__ == "__main__":
    main()
