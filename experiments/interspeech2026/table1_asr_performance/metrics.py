"""Table 1 normalization, lexical cues (paper footnote 5) and stream scoring."""
import random
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
from jiwer import wer

_punct_re = re.compile(r"[^\w\s']+", re.UNICODE)
FILLED_PAUSES = {"um", "uh", "erm", "mm", "hmm", "mhm"}

def normalize_for_wer(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = _punct_re.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    toks = [t for t in text.split() if t not in FILLED_PAUSES]
    return " ".join(toks)

def normalize_for_triggers(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = _punct_re.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -------------------------
# QTP triggers (paper footnote)
# -------------------------
QTP_NEG = "no not never none nothing nowhere neither without cannot can't don't doesn't didn't isn't aren't wasn't weren't won't wouldn't shouldn't couldn't hasn't haven't hadn't".split()
QTP_MOD = [
    "maybe", "probably", "possibly", "definitely", "certainly", "unsure", "sure",
    "i think", "i guess", "i feel like", "kind of", "sort of", "almost", "likely",
    "unlikely", "seems", "seems like",
]
QTP_TMP = [
    "today", "yesterday", "tomorrow", "tonight", "now", "recently", "lately",
    "currently", "earlier", "later", "last week", "last month", "last year",
    "past week", "past month", "past year", "for months", "for years", "in weeks", "in months",
]
QTP_TRIGGERS = QTP_NEG + QTP_MOD + QTP_TMP

def extract_triggers(text: str) -> List[str]:
    t = normalize_for_triggers(text)
    padded = f" {t} "
    hits = []
    for trig in QTP_TRIGGERS:
        trig_n = normalize_for_triggers(trig)
        if f" {trig_n} " in padded:
            hits.append(trig_n)
    return hits

def qtp_f1(ref_text: str, hyp_text: str) -> float:
    ref = set(extract_triggers(ref_text))
    hyp = set(extract_triggers(hyp_text))
    if not ref and not hyp:
        return 1.0
    if not ref and hyp:
        return 0.0
    tp = len(ref & hyp)
    prec = tp / len(hyp) if hyp else 0.0
    rec = tp / len(ref) if ref else 0.0
    return (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

def compute_swer_and_qtp(
    ref_streams: Dict[str, Tuple[str, List[Tuple[float, float]]]],
    hyp_text: Dict[str, str],
    mapping: Dict[str, Optional[str]],
) -> Tuple[float, float]:
    swers = []
    qtps = []
    for ref_spk, hyp_spk in mapping.items():
        ref_txt, _ = ref_streams[ref_spk]
        hyp_txt = hyp_text.get(hyp_spk, "") if hyp_spk else ""
        ref_norm = normalize_for_wer(ref_txt)
        hyp_norm = normalize_for_wer(hyp_txt)
        if ref_norm:
            swers.append(wer(ref_norm, hyp_norm))
        qtps.append(qtp_f1(ref_txt, hyp_txt))
    mean_swer = float(np.mean(swers)) if swers else 0.0
    mean_qtp = float(np.mean(qtps)) if qtps else 0.0
    return mean_swer, mean_qtp


# -------------------------
# Bootstrap CI
# -------------------------
def bootstrap_ci(values: List[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    rng = random.Random(seed)
    vals = [v for v in values if np.isfinite(v)]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(vals))
    boots = []
    for _ in range(n_boot):
        samp = [vals[rng.randrange(0, len(vals))] for _ in range(len(vals))]
        boots.append(float(np.mean(samp)))
    boots.sort()
    lo = boots[int((alpha / 2) * len(boots))]
    hi = boots[int((1 - alpha / 2) * len(boots)) - 1]
    return mean, lo, hi
