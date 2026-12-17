"""
Evaluation metrics for dialogue ASR.

Provides:
- WER: Word Error Rate using Levenshtein distance
- rWER: Role-aware WER (one stream per role)
- QTP-F1: Qualifier/Temporal Preservation F1 for dialogue cues
"""

import re
from collections import Counter
from typing import Dict, List, Literal, Optional, Tuple, Any
import numpy as np

# =============================================================================
# Constants: Cue Lists for QTP-F1
# =============================================================================

NEGATION_CUES = [
    "no", "not", "never", "none", "nothing", "nowhere", "neither",
    "without", "cannot", "can't", "don't", "doesn't", "didn't",
    "isn't", "aren't", "wasn't", "weren't", "won't", "wouldn't",
    "shouldn't", "couldn't", "hasn't", "haven't", "hadn't"
]

MODALITY_CUES = [
    "maybe", "probably", "possibly", "definitely", "certainly",
    "unsure", "sure", "i think", "i guess", "i feel like",
    "kind of", "sort of", "almost", "likely", "unlikely",
    "seems", "seems like"
]

TEMPORAL_SINGLE = [
    "today", "yesterday", "tomorrow", "tonight", "now",
    "recently", "lately", "currently", "earlier", "later"
]

TEMPORAL_MULTI = [
    "last week", "last month", "last year",
    "past week", "past month", "past year",
    "for months", "for years", "in weeks", "in months"
]

# Filled pauses removed before WER computation (paper protocol)
FILLED_PAUSES = {"um", "uh", "erm", "mm", "hmm", "mhm"}

# Date patterns for explicit date detection
DATE_PATTERNS = [
    r'\d{1,2}/\d{1,2}/\d{2,4}',           # MM/DD/YYYY or DD/MM/YYYY
    r'\d{4}-\d{1,2}-\d{1,2}',              # YYYY-MM-DD
    r'(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?',
    r'\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?(?:,?\s+\d{4})?',
]


# =============================================================================
# Text Normalization
# =============================================================================

def normalize_text(
    text: str,
    remove_fillers: bool = False,
    remove_bracketed: bool = False,
) -> str:
    """
    Normalize text for WER/rWER/QTP-F1 computation.

    Steps:
    1. Lowercase
    2. Optionally remove bracketed annotations (e.g. [laughter], [inaudible])
    3. Normalize apostrophes/quotes to ASCII
    4. Remove punctuation except apostrophes inside contractions
    5. Collapse multiple spaces
    6. Optionally remove filled pauses (um, uh, ...) — paper WER protocol

    Args:
        text: Raw input text
        remove_fillers: Drop FILLED_PAUSES tokens (paper WER protocol)
        remove_bracketed: Strip [bracketed] transcriber annotations first

    Returns:
        Normalized text string
    """
    if not text:
        return ""

    # Lowercase
    text = text.lower()

    # Remove bracketed transcriber annotations before punctuation stripping
    if remove_bracketed:
        text = re.sub(r"\[[^\]]*\]", " ", text)
    
    # Normalize apostrophes and quotes to ASCII
    text = text.replace("'", "'").replace("'", "'")
    text = text.replace(""", '"').replace(""", '"')
    text = text.replace("'", "'")
    
    # Remove punctuation except apostrophes in contractions
    # First, protect contractions by marking them
    text = re.sub(r"(\w)'(\w)", r"\1__APOSTROPHE__\2", text)
    
    # Remove all other punctuation
    text = re.sub(r"[^\w\s]", " ", text)
    
    # Restore apostrophes
    text = text.replace("__APOSTROPHE__", "'")
    
    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Remove filled pauses (paper WER protocol)
    if remove_fillers and text:
        text = " ".join(t for t in text.split() if t not in FILLED_PAUSES)

    return text


def tokenize(
    text: str,
    remove_fillers: bool = False,
    remove_bracketed: bool = False,
) -> List[str]:
    """
    Tokenize normalized text by splitting on whitespace.

    Args:
        text: Normalized text
        remove_fillers: Drop FILLED_PAUSES tokens (paper WER protocol)
        remove_bracketed: Strip [bracketed] transcriber annotations

    Returns:
        List of tokens
    """
    normalized = normalize_text(
        text, remove_fillers=remove_fillers, remove_bracketed=remove_bracketed
    )
    if not normalized:
        return []
    return normalized.split()


# =============================================================================
# WER: Word Error Rate
# =============================================================================

def levenshtein_counts(ref_tokens: List[str], hyp_tokens: List[str]) -> Tuple[int, int, int]:
    """
    Compute Levenshtein edit operations (substitutions, deletions, insertions).
    
    Uses dynamic programming to compute the edit distance and backtrack
    to count specific operations.
    
    Args:
        ref_tokens: List of reference tokens
        hyp_tokens: List of hypothesis tokens
        
    Returns:
        Tuple of (substitutions, deletions, insertions)
    """
    n_ref = len(ref_tokens)
    n_hyp = len(hyp_tokens)
    
    # DP table: dp[i][j] = min edit distance for ref[:i] and hyp[:j]
    dp = [[0] * (n_hyp + 1) for _ in range(n_ref + 1)]
    
    # Backtrack table: stores operation at each cell
    # 'M' = match, 'S' = substitution, 'D' = deletion, 'I' = insertion
    ops = [['' for _ in range(n_hyp + 1)] for _ in range(n_ref + 1)]
    
    # Initialize
    for i in range(n_ref + 1):
        dp[i][0] = i
        ops[i][0] = 'D'  # Delete from ref
    for j in range(n_hyp + 1):
        dp[0][j] = j
        ops[0][j] = 'I'  # Insert from hyp
    ops[0][0] = ''
    
    # Fill DP table
    for i in range(1, n_ref + 1):
        for j in range(1, n_hyp + 1):
            if ref_tokens[i-1] == hyp_tokens[j-1]:
                dp[i][j] = dp[i-1][j-1]
                ops[i][j] = 'M'  # Match
            else:
                sub_cost = dp[i-1][j-1] + 1
                del_cost = dp[i-1][j] + 1
                ins_cost = dp[i][j-1] + 1
                
                min_cost = min(sub_cost, del_cost, ins_cost)
                dp[i][j] = min_cost
                
                if min_cost == sub_cost:
                    ops[i][j] = 'S'
                elif min_cost == del_cost:
                    ops[i][j] = 'D'
                else:
                    ops[i][j] = 'I'
    
    # Backtrack to count operations
    substitutions = 0
    deletions = 0
    insertions = 0
    
    i, j = n_ref, n_hyp
    while i > 0 or j > 0:
        op = ops[i][j]
        if op == 'M':
            i -= 1
            j -= 1
        elif op == 'S':
            substitutions += 1
            i -= 1
            j -= 1
        elif op == 'D':
            deletions += 1
            i -= 1
        elif op == 'I':
            insertions += 1
            j -= 1
        else:
            break
    
    return substitutions, deletions, insertions


def compute_wer(
    ref_text: str,
    hyp_text: str,
    remove_fillers: bool = True,
    remove_bracketed: bool = True,
) -> Dict[str, Any]:
    """
    Compute Word Error Rate between reference and hypothesis texts.

    WER = (S + D + I) / N_ref

    By default follows the paper protocol: filled pauses (um, uh, ...) and
    [bracketed] transcriber annotations are removed before scoring.

    Args:
        ref_text: Reference (gold) text
        hyp_text: Hypothesis (ASR) text
        remove_fillers: Remove filled pauses before scoring (paper default)
        remove_bracketed: Strip [bracketed] annotations before scoring

    Returns:
        Dictionary with:
        - wer: Word Error Rate (0.0 to 1.0+)
        - substitutions: Number of substitution errors
        - deletions: Number of deletion errors
        - insertions: Number of insertion errors
        - n_ref: Number of reference tokens
    """
    ref_tokens = tokenize(ref_text, remove_fillers=remove_fillers, remove_bracketed=remove_bracketed)
    hyp_tokens = tokenize(hyp_text, remove_fillers=remove_fillers, remove_bracketed=remove_bracketed)
    
    n_ref = len(ref_tokens)
    n_hyp = len(hyp_tokens)
    
    # Edge case: empty reference
    if n_ref == 0:
        if n_hyp == 0:
            return {
                "wer": 0.0,
                "substitutions": 0,
                "deletions": 0,
                "insertions": 0,
                "n_ref": 0
            }
        else:
            return {
                "wer": 1.0,
                "substitutions": 0,
                "deletions": 0,
                "insertions": n_hyp,
                "n_ref": 0
            }
    
    substitutions, deletions, insertions = levenshtein_counts(ref_tokens, hyp_tokens)
    wer = (substitutions + deletions + insertions) / n_ref
    
    return {
        "wer": wer,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "n_ref": n_ref
    }


# =============================================================================
# rWER: Role-aware Word Error Rate
# =============================================================================

def _role_streams(segments):
    """Group aligned text by role, keeping the original order within each stream."""
    streams = {}
    skipped = 0
    for seg in segments:
        role = (seg.get("role") or "").strip().casefold()
        ref, hyp = seg.get("ref_text"), seg.get("hyp_text")
        if not role or ref is None or hyp is None:
            skipped += 1
            continue
        refs, hyps = streams.setdefault(role, ([], []))
        refs.append(ref)
        hyps.append(hyp)
    return {role: (" ".join(refs), " ".join(hyps))
            for role, (refs, hyps) in streams.items()}, skipped


def compute_rwer(segments: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Average WER across roles with reference words, weighting each role equally."""
    streams, skipped = _role_streams(segments)
    by_role = {role: compute_wer(ref, hyp) for role, (ref, hyp) in streams.items()}
    scores = [result["wer"] for result in by_role.values() if result["n_ref"]]
    result = {
        "rwer": sum(scores) / len(scores) if scores else 0.0,
        "by_role": by_role,
        "skipped_segments": skipped,
    }
    # Preserve the original flat fields for callers using named roles.
    for role, metrics in by_role.items():
        result[f"{role}_wer"] = metrics["wer"]
        result[f"{role}_counts"] = {key: value for key, value in metrics.items() if key != "wer"}
    return result


# =============================================================================
# sWER: Speaker-attributed Word Error Rate (for AMI/multi-speaker)
# =============================================================================

def compute_speaker_overlap_matrix(
    ref_segments: List[Dict[str, Any]],
    hyp_segments: List[Dict[str, Any]],
) -> Tuple[List[str], List[str], np.ndarray]:
    """
    Compute time overlap matrix between reference and hypothesis speakers.
    
    Uses timestamp overlap to build a cost matrix for Hungarian assignment.
    
    Args:
        ref_segments: Reference segments with 'speaker', 'start', 'end'
        hyp_segments: Hypothesis segments with 'speaker', 'start', 'end'
        
    Returns:
        Tuple of (ref_speakers, hyp_speakers, overlap_matrix)
        where overlap_matrix[i][j] = total overlap time between ref_speaker[i] and hyp_speaker[j]
    """
    import numpy as np
    
    # Get unique speakers
    ref_speakers = sorted(set(s.get("speaker", "UNK") for s in ref_segments))
    hyp_speakers = sorted(set(s.get("speaker", "UNK") for s in hyp_segments))
    
    # Build overlap matrix
    overlap = np.zeros((len(ref_speakers), len(hyp_speakers)))
    
    for ref_seg in ref_segments:
        ref_spk = ref_seg.get("speaker", "UNK")
        ref_start = ref_seg.get("start", 0)
        ref_end = ref_seg.get("end", 0)
        ref_idx = ref_speakers.index(ref_spk)
        
        for hyp_seg in hyp_segments:
            hyp_spk = hyp_seg.get("speaker", "UNK")
            hyp_start = hyp_seg.get("start", 0)
            hyp_end = hyp_seg.get("end", 0)
            hyp_idx = hyp_speakers.index(hyp_spk)
            
            # Compute overlap
            overlap_start = max(ref_start, hyp_start)
            overlap_end = min(ref_end, hyp_end)
            overlap_duration = max(0, overlap_end - overlap_start)
            
            overlap[ref_idx][hyp_idx] += overlap_duration
    
    return ref_speakers, hyp_speakers, overlap


def hungarian_speaker_mapping(
    ref_speakers: List[str],
    hyp_speakers: List[str],
    overlap_matrix: np.ndarray,
) -> Dict[str, str]:
    """
    Compute optimal speaker mapping using Hungarian algorithm.
    
    Maps hypothesis speakers to reference speakers to maximize time overlap.
    
    Args:
        ref_speakers: List of reference speaker IDs
        hyp_speakers: List of hypothesis speaker IDs
        overlap_matrix: Overlap time matrix [n_ref x n_hyp]
        
    Returns:
        Dict mapping hyp_speaker -> ref_speaker
    """
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    
    if len(ref_speakers) == 0 or len(hyp_speakers) == 0:
        return {}
    
    # Convert to cost matrix (negative overlap for minimization)
    cost_matrix = -overlap_matrix
    
    # Pad if needed (Hungarian requires square or handles rectangular)
    n_ref, n_hyp = cost_matrix.shape
    
    # Use linear_sum_assignment which handles rectangular matrices
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Build mapping
    mapping = {}
    for r, c in zip(row_ind, col_ind):
        if c < len(hyp_speakers) and r < len(ref_speakers):
            mapping[hyp_speakers[c]] = ref_speakers[r]
    
    # Map any unmapped hyp speakers to "UNMAPPED"
    for hyp_spk in hyp_speakers:
        if hyp_spk not in mapping:
            mapping[hyp_spk] = "UNMAPPED"
    
    return mapping


def compute_swer(
    ref_segments: List[Dict[str, Any]],
    hyp_segments: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compute Speaker-attributed Word Error Rate (sWER).
    
    sWER measures ASR quality with speaker attribution:
    1. Map hypothesis speakers to reference speakers via Hungarian assignment
       (maximizing time overlap)
    2. Compute WER per speaker stream
    3. Average WER across speakers
    
    From manuscript:
    sWER = (1/|S|) * sum_{s in S} WER(T^s, T_hat^{pi(s)})
    
    where S is the set of reference speakers and pi maps diarized speaker 
    labels to reference speakers.
    
    Args:
        ref_segments: Reference segments with keys:
            - speaker: Speaker ID
            - text: Reference text
            - start: Start time
            - end: End time
        hyp_segments: Hypothesis segments with keys:
            - speaker: Speaker ID (from diarization)
            - text: ASR text
            - start: Start time
            - end: End time
            
    Returns:
        Dictionary with:
        - swer: Average WER across speakers
        - speaker_wers: Dict of per-speaker WER
        - speaker_mapping: Dict mapping hyp_speaker -> ref_speaker
        - n_ref_speakers: Number of reference speakers
        - n_hyp_speakers: Number of hypothesis speakers
    """
    import numpy as np
    
    # Compute overlap matrix and get speaker mapping
    ref_speakers, hyp_speakers, overlap = compute_speaker_overlap_matrix(
        ref_segments, hyp_segments
    )
    
    speaker_mapping = hungarian_speaker_mapping(ref_speakers, hyp_speakers, overlap)
    
    # Group segments by mapped speaker
    # For reference: group by speaker
    ref_by_speaker = {spk: [] for spk in ref_speakers}
    for seg in ref_segments:
        spk = seg.get("speaker", "UNK")
        if spk in ref_by_speaker:
            ref_by_speaker[spk].append(seg.get("text", ""))
    
    # For hypothesis: group by MAPPED speaker
    hyp_by_ref_speaker = {spk: [] for spk in ref_speakers}
    for seg in hyp_segments:
        hyp_spk = seg.get("speaker", "UNK")
        ref_spk = speaker_mapping.get(hyp_spk, "UNMAPPED")
        if ref_spk in hyp_by_ref_speaker:
            hyp_by_ref_speaker[ref_spk].append(seg.get("text", ""))
    
    # Compute WER per speaker
    speaker_wers = {}
    valid_wers = []
    
    for spk in ref_speakers:
        ref_text = " ".join(ref_by_speaker[spk])
        hyp_text = " ".join(hyp_by_ref_speaker[spk])
        
        result = compute_wer(ref_text, hyp_text)
        speaker_wers[spk] = result["wer"]
        
        if result["n_ref"] > 0:
            valid_wers.append(result["wer"])
    
    # Average across speakers
    if valid_wers:
        swer = sum(valid_wers) / len(valid_wers)
    else:
        swer = 0.0
    
    return {
        "swer": swer,
        "speaker_wers": speaker_wers,
        "speaker_mapping": speaker_mapping,
        "n_ref_speakers": len(ref_speakers),
        "n_hyp_speakers": len(hyp_speakers),
    }


# =============================================================================
# aWER: Unified Attributed WER (role or speaker)
# =============================================================================

def compute_awer(
    segments: List[Dict[str, Any]],
    mode: Literal["role", "speaker"] = "role",
) -> Dict[str, Any]:
    """
    Compute attributed Word Error Rate (aWER).
    
    Dispatches to rWER (role-attributed) or sWER (speaker-attributed)
    based on mode.
    
    Args:
        segments: List of segment dicts
        mode: "role" for role streams (rWER), "speaker" for speaker streams (sWER)
        
    Returns:
        Dictionary with aWER and component metrics
    """
    if mode == "role":
        result = compute_rwer(segments)
        return {
            "awer": result["rwer"],
            "mode": "role",
            "details": result,
        }
    elif mode == "speaker":
        # For sWER, segments need both ref and hyp versions
        # This assumes aligned segments with ref_* and hyp_* fields
        ref_segments = []
        hyp_segments = []
        
        for seg in segments:
            if "ref_text" in seg and "ref_speaker" in seg:
                ref_segments.append({
                    "speaker": seg["ref_speaker"],
                    "text": seg["ref_text"],
                    "start": seg.get("start", 0),
                    "end": seg.get("end", 0),
                })
            if "hyp_text" in seg and "hyp_speaker" in seg:
                hyp_segments.append({
                    "speaker": seg["hyp_speaker"],
                    "text": seg["hyp_text"],
                    "start": seg.get("start", 0),
                    "end": seg.get("end", 0),
                })
        
        result = compute_swer(ref_segments, hyp_segments)
        return {
            "awer": result["swer"],
            "mode": "speaker",
            "details": result,
        }
    else:
        raise ValueError(f"Invalid mode: {mode}. Use 'role' or 'speaker'.")


# =============================================================================
# QTP-F1: Quality Token Preservation F1
# =============================================================================

def normalize_dates_to_placeholder(text: str) -> str:
    """
    Replace explicit dates with __DATE__ placeholder.
    
    This ensures that different date formats (01/02/2024 vs 1/2/2024)
    match as the same entity.
    
    Args:
        text: Normalized text (lowercase)
        
    Returns:
        Text with dates replaced by __DATE__
    """
    result = text
    for pattern in DATE_PATTERNS:
        result = re.sub(pattern, "__DATE__", result, flags=re.IGNORECASE)
    return result


def extract_cue_set(text: str) -> set[str]:
    """
    Extract set of unique cue types from text.
    
    Returns a set of canonical cue strings (e.g., "not", "i think", "__DATE__").
    Presence-only metric: if a cue appears multiple times, it is only in the set once.
    
    Args:
        text: Normalized text
        
    Returns:
        Set of cue strings
    """
    # Normalize dates to placeholder
    text_with_dates = normalize_dates_to_placeholder(text)
    tokens = text_with_dates.split()
    
    cues_found = set()
    i = 0
    
    # All multi-token phrases (check these first)
    multi_token_cues = [c.lower() for c in MODALITY_CUES if ' ' in c] + [c.lower() for c in TEMPORAL_MULTI]
    
    # Single-token cues
    single_token_cues = set(
        [c.lower() for c in NEGATION_CUES] +
        [c.lower() for c in MODALITY_CUES if ' ' not in c] +
        [c.lower() for c in TEMPORAL_SINGLE]
    )
    
    while i < len(tokens):
        matched = False
        
        # Check multi-token phrases first (longer matches have priority)
        # We need to check all multi-token cues. 
        # Using a sorted list by length desc ensures we catch "last week" before "last" (if "last" was a cue)
        for phrase in sorted(multi_token_cues, key=lambda x: len(x.split()), reverse=True):
            phrase_tokens = phrase.split()
            phrase_len = len(phrase_tokens)
            
            if i + phrase_len <= len(tokens):
                candidate = " ".join(tokens[i:i + phrase_len])
                if candidate == phrase:
                    cues_found.add(phrase)
                    i += phrase_len
                    matched = True
                    break
        
        if matched:
            continue
        
        # Check single-token cues
        token = tokens[i]
        
        # Check for __DATE__ placeholder (case-insensitive check handled by normalize_dates_to_placeholder returning capitalized or not? 
        # normalize_dates_to_placeholder returns __DATE__ (uppercase). 
        # But tokens are from text which is normalized (lowercase) except the placeholder substitution.
        # Let's handle both just in case.
        if token.upper() == "__DATE__":
            cues_found.add("__DATE__")
            i += 1
            continue
        
        if token in single_token_cues:
            cues_found.add(token)
            matched = True
        
        i += 1
        
    return cues_found


def compute_qtp_set(
    ref_cues: set[str],
    hyp_cues: set[str]
) -> float:
    """
    Compute QTP-F1 using set-based logic (macro-F1 style per conversation/speaker).
    
    Logic matches AMI evaluation script:
    - If both empty: 1.0 (correctly identified silence/absence)
    - If ref empty but hyp not: 0.0 (hallucination)
    - If ref not empty but hyp empty: 0.0 (missed everything)
    - Otherwise: standard F1 on sets
    
    Args:
        ref_cues: Set of cue strings from reference
        hyp_cues: Set of cue strings from hypothesis
        
    Returns:
        F1 score (0.0 to 1.0)
    """
    if not ref_cues and not hyp_cues:
        return 1.0
    
    if not ref_cues and hyp_cues:
        return 0.0
        
    # Standard F1 on sets
    tp = len(ref_cues & hyp_cues)
    precision = tp / len(hyp_cues) if hyp_cues else 0.0
    recall = tp / len(ref_cues) if ref_cues else 0.0
    
    if precision + recall > 0:
        return 2 * precision * recall / (precision + recall)
    else:
        return 0.0


def compute_qtp(
    segments: List[Dict[str, Any]],
    mode: Literal["overall", "per_role", "per_speaker"] = "overall"
) -> Dict[str, Any]:
    """
    Compute QTP-F1 for cue preservation.
    
    QTP-F1 measures how well ASR preserves decision-critical cue tokens:
    - Negation cues (no, not, never, can't, etc.)
    - Conviction/modality cues (maybe, probably, I think, etc.)
    - Temporal anchors (today, yesterday, last week, dates, etc.)
    
    Args:
        segments: List of segment dicts with keys:
            - role: a role label (for per_role)
            - ref_speaker, hyp_speaker: Speaker IDs (for per_speaker)
            - ref_text: Gold text for segment
            - hyp_text: ASR text for segment
        mode: "overall", "per_role", or "per_speaker"
        
    Returns:
        Dictionary with QTP-F1 metrics
    """
    skipped = 0
    
    if mode == "overall":
        # Concatenate all segments
        ref_texts = []
        hyp_texts = []
        
        for seg in segments:
            ref_text = seg.get("ref_text")
            hyp_text = seg.get("hyp_text")
            
            if ref_text is None or hyp_text is None:
                skipped += 1
                continue
            
            ref_texts.append(ref_text)
            hyp_texts.append(hyp_text)
        
        # Flatten whole conversation into one set comparison
        ref_concat = normalize_text(" ".join(ref_texts))
        hyp_concat = normalize_text(" ".join(hyp_texts))
        
        ref_cues = extract_cue_set(ref_concat)
        hyp_cues = extract_cue_set(hyp_concat)
        
        f1 = compute_qtp_set(ref_cues, hyp_cues)
        
        hits = len(ref_cues & hyp_cues)
        result = {
            "overall": {
                "f1": f1,
                "precision": hits / len(hyp_cues) if hyp_cues else f1,
                "recall": hits / len(ref_cues) if ref_cues else f1,
            },
            "f1": f1,
            "skipped_segments": skipped,
        }
        for name, cues in {
            "negation": NEGATION_CUES,
            "modality": MODALITY_CUES,
            "temporal": TEMPORAL_SINGLE + TEMPORAL_MULTI + ["__DATE__"],
        }.items():
            category = set(cues)
            result[name] = {"f1": compute_qtp_set(ref_cues & category, hyp_cues & category)}
        return result

    elif mode == "per_role":
        streams, skipped = _role_streams(segments)
        by_role = {
            role: {"f1": compute_qtp_set(extract_cue_set(normalize_text(ref)),
                                        extract_cue_set(normalize_text(hyp)))}
            for role, (ref, hyp) in streams.items()
        }
        scores = [value["f1"] for value in by_role.values()]
        return {
            **by_role,
            "by_role": by_role,
            "avg_f1": sum(scores) / len(scores) if scores else 0.0,
            "skipped_segments": skipped,
        }

    elif mode == "per_speaker":
        # For AMI: group by speaker, compute QTP per speaker, average
        # Uses ref_speaker/hyp_speaker with Hungarian mapping
        
        # First, get speaker mapping via time overlap
        ref_segments_for_mapping = []
        hyp_segments_for_mapping = []
        
        for seg in segments:
            if "ref_speaker" in seg and "ref_text" in seg:
                ref_segments_for_mapping.append({
                    "speaker": seg["ref_speaker"],
                    "text": seg["ref_text"],
                    "start": seg.get("start", 0),
                    "end": seg.get("end", 0),
                })
            if "hyp_speaker" in seg and "hyp_text" in seg:
                hyp_segments_for_mapping.append({
                    "speaker": seg["hyp_speaker"],
                    "text": seg["hyp_text"],
                    "start": seg.get("start", 0),
                    "end": seg.get("end", 0),
                })
        
        # Compute speaker mapping
        ref_speakers, hyp_speakers, overlap = compute_speaker_overlap_matrix(
            ref_segments_for_mapping, hyp_segments_for_mapping
        )
        speaker_mapping = hungarian_speaker_mapping(ref_speakers, hyp_speakers, overlap)
        
        # Group texts by reference speaker
        ref_by_speaker = {spk: [] for spk in ref_speakers}
        for seg in ref_segments_for_mapping:
            spk = seg.get("speaker", "UNK")
            if spk in ref_by_speaker:
                ref_by_speaker[spk].append(seg.get("text", ""))
        
        hyp_by_ref_speaker = {spk: [] for spk in ref_speakers}
        for seg in hyp_segments_for_mapping:
            hyp_spk = seg.get("speaker", "UNK")
            ref_spk = speaker_mapping.get(hyp_spk, "UNMAPPED")
            if ref_spk in hyp_by_ref_speaker:
                hyp_by_ref_speaker[ref_spk].append(seg.get("text", ""))
        
        # Compute QTP per speaker
        speaker_results = {}
        all_f1s = []
        
        for spk in ref_speakers:
            ref_text = normalize_text(" ".join(ref_by_speaker[spk]))
            hyp_text = normalize_text(" ".join(hyp_by_ref_speaker[spk]))
            
            ref_cues = extract_cue_set(ref_text)
            hyp_cues = extract_cue_set(hyp_text)
            
            f1 = compute_qtp_set(ref_cues, hyp_cues)
            speaker_results[spk] = {"f1": f1}
            all_f1s.append(f1)
        
        # Average F1 across ALL reference speakers (including empty ones)
        if all_f1s:
            avg_f1 = sum(all_f1s) / len(all_f1s)
        else:
            avg_f1 = 0.0 # Should not happen if ref_speakers is non-empty
        
        return {
            "per_speaker": speaker_results,
            "speaker_mapping": speaker_mapping,
            "avg_f1": avg_f1,
            "n_speakers": len(ref_speakers),
            "skipped_segments": skipped
        }
    
    else:
        raise ValueError(f"Invalid mode: {mode}. Must be 'overall', 'per_role', or 'per_speaker'.")


# =============================================================================
# Session-level Evaluation
# =============================================================================

def evaluate_session(segments: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute all metrics for a single session.
    
    Args:
        segments: List of segment dicts
        
    Returns:
        Dictionary with WER, rWER, and QTP-F1 results
    """
    # Compute overall WER (concatenate all segments)
    ref_texts = []
    hyp_texts = []
    
    for seg in segments:
        ref_text = seg.get("ref_text")
        hyp_text = seg.get("hyp_text")
        
        if ref_text is not None and hyp_text is not None:
            ref_texts.append(ref_text)
            hyp_texts.append(hyp_text)
    
    ref_concat = " ".join(ref_texts)
    hyp_concat = " ".join(hyp_texts)
    
    wer_result = compute_wer(ref_concat, hyp_concat)
    rwer_result = compute_rwer(segments)
    qtp_result = compute_qtp(segments, mode="overall")
    
    return {
        "wer": wer_result,
        "rwer": rwer_result,
        "qtp": qtp_result
    }
