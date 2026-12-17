#!/usr/bin/env python3
"""
Diarization-dependent evaluation metrics: DER, sWER, and QTP-F1 per stream.

Computes, per session and averaged over the corpus (mean ± bootstrap 95% CI):

- DER     : Diarization Error Rate via pyannote.metrics (collar 0.25 s).
            Requires pyannote; skipped gracefully if not installed.
- WER     : Word Error Rate on the pooled transcript, after removing filled
            pauses and [bracketed] annotations (paper protocol).
- sWER    : Speaker-attributed WER. Reference and hypothesis speaker streams
            are aligned with permutation-invariant Hungarian assignment on
            time overlap, then WER is averaged across reference streams.
- QTP-F1  : Qualifier/Temporal Preservation F1 — set-F1 of negation,
            modality/uncertainty, and temporal cue types per aligned stream,
            averaged across streams (and pooled, as QTP-F1_overall).

sWER and per-stream QTP-F1 require speaker labels on both reference and
hypothesis segments; sessions without them report WER (and DER) only.

Usage:
    # Session layout (ref: <ref-dir>/<session>/gold.json + gold.rttm)
    python -m dialog_deid.evaluation.diarization_metrics \
        --ref-dir data/references \
        --hyp-dir data/diar_whisperx \
        --output results/diarization_metrics_whisperx.json

Transcript files may be either a JSON list of segments or a dict with a
"segments" key; each segment needs "text" and, for attribution metrics,
"speaker", "start", "end". DER additionally accepts RTTM files.
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dialog_deid.evaluation.eval_metrics import (
    compute_wer,
    compute_swer,
    compute_speaker_overlap_matrix,
    hungarian_speaker_mapping,
    extract_cue_set,
    compute_qtp_set,
    normalize_text,
)


# =============================================================================
# Transcript loading and session discovery
# =============================================================================

def load_segments(path: Path) -> List[Dict[str, Any]]:
    """Load a transcript file (JSON list of segments, or dict with 'segments')."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data.get("segments", [])
    if isinstance(data, list):
        return data
    return []


def _find_session_file(directory: Path, preferred: str = "gold.json") -> Optional[Path]:
    """Pick the transcript JSON inside a session directory."""
    if not directory.is_dir():
        return None
    preferred_path = directory / preferred
    if preferred_path.exists():
        return preferred_path
    candidates = sorted(directory.glob("*.json"))
    return candidates[0] if candidates else None


def discover_sessions(ref_dir: Path, hyp_dir: Path) -> List[Tuple[str, Path, Path]]:
    """
    Pair reference and hypothesis transcripts by session ID.

    Supports both layouts on each side:
    - <dir>/<session_id>/<file>.json  ('gold.json' preferred)
    - <dir>/<session_id>.json

    Returns:
        List of (session_id, ref_path, hyp_path), sorted by session_id.
    """
    sessions = []
    ref_entries: Dict[str, Path] = {}

    for child in sorted(ref_dir.iterdir()):
        if child.is_dir():
            f = _find_session_file(child)
            if f:
                ref_entries[child.name] = f
        elif child.suffix == ".json":
            ref_entries[child.stem] = child

    for session_id, ref_path in sorted(ref_entries.items()):
        hyp_path = None
        if (hyp_dir / session_id).is_dir():
            hyp_path = _find_session_file(hyp_dir / session_id)
        elif (hyp_dir / f"{session_id}.json").exists():
            hyp_path = hyp_dir / f"{session_id}.json"
        if hyp_path:
            sessions.append((session_id, ref_path, hyp_path))

    return sessions


# =============================================================================
# DER (pyannote.metrics; optional dependency)
# =============================================================================

def load_annotation(path):
    """Load a pyannote Annotation from an RTTM or segment-JSON file."""
    from pyannote.core import Annotation, Segment

    annotation = Annotation()
    path = str(path)
    if path.endswith(".rttm"):
        with open(path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 8:
                    continue
                onset = float(parts[3])
                duration = float(parts[4])
                speaker = parts[7]
                annotation[Segment(onset, onset + duration)] = speaker
    elif path.endswith(".json"):
        for seg in load_segments(Path(path)):
            if "speaker" in seg:
                annotation[Segment(seg["start"], seg["end"])] = seg["speaker"]
    return annotation


def compute_der(ref_path: Path, hyp_path: Path, collar: float = 0.25) -> Optional[float]:
    """
    DER between reference and hypothesis files (RTTM or segment JSON).

    For session directories, a sibling 'gold.rttm' next to the
    reference JSON is preferred. Returns None if pyannote is not installed.
    """
    try:
        from pyannote.metrics.diarization import DiarizationErrorRate
    except ImportError:
        return None

    rttm = ref_path.parent / "gold.rttm"
    if rttm.exists():
        ref_path = rttm

    metric = DiarizationErrorRate(collar=collar)
    return float(metric(load_annotation(ref_path), load_annotation(hyp_path)))


# =============================================================================
# Per-session evaluation (paper recipe)
# =============================================================================

def _pooled_text(segments: List[Dict[str, Any]]) -> str:
    return " ".join(s.get("text", "").strip() for s in segments)


def _has_speakers(segments: List[Dict[str, Any]]) -> bool:
    return any(s.get("speaker") not in (None, "") for s in segments)


def compute_stream_qtp(
    ref_segments: List[Dict[str, Any]],
    hyp_segments: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    QTP-F1 per reference stream under the same Hungarian speaker alignment
    used for sWER, averaged across reference streams (paper formula).
    """
    ref_speakers, hyp_speakers, overlap = compute_speaker_overlap_matrix(
        ref_segments, hyp_segments
    )
    mapping = hungarian_speaker_mapping(ref_speakers, hyp_speakers, overlap)

    ref_by_spk = {spk: [] for spk in ref_speakers}
    for seg in ref_segments:
        spk = seg.get("speaker", "UNK")
        if spk in ref_by_spk:
            ref_by_spk[spk].append(seg.get("text", ""))

    hyp_by_ref_spk = {spk: [] for spk in ref_speakers}
    for seg in hyp_segments:
        ref_spk = mapping.get(seg.get("speaker", "UNK"), "UNMAPPED")
        if ref_spk in hyp_by_ref_spk:
            hyp_by_ref_spk[ref_spk].append(seg.get("text", ""))

    per_stream = {}
    for spk in ref_speakers:
        ref_cues = extract_cue_set(normalize_text(" ".join(ref_by_spk[spk])))
        hyp_cues = extract_cue_set(normalize_text(" ".join(hyp_by_ref_spk[spk])))
        per_stream[spk] = compute_qtp_set(ref_cues, hyp_cues)

    avg = sum(per_stream.values()) / len(per_stream) if per_stream else None
    return {"qtp_f1": avg, "per_stream": per_stream, "speaker_mapping": mapping}


def evaluate_session_dirs(
    ref_segments: List[Dict[str, Any]],
    hyp_segments: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute WER, sWER, and QTP-F1 for one session (paper recipe)."""
    result: Dict[str, Any] = {}

    # WER on pooled transcripts (paper normalization by default)
    ref_text = _pooled_text(ref_segments)
    hyp_text = _pooled_text(hyp_segments)
    result["wer"] = compute_wer(ref_text, hyp_text)["wer"]

    # QTP-F1 on pooled transcripts (no attribution needed)
    ref_cues = extract_cue_set(normalize_text(ref_text))
    hyp_cues = extract_cue_set(normalize_text(hyp_text))
    result["qtp_f1_overall"] = compute_qtp_set(ref_cues, hyp_cues)

    # Attribution-aware metrics need speaker labels on both sides
    if _has_speakers(ref_segments) and _has_speakers(hyp_segments):
        swer_res = compute_swer(ref_segments, hyp_segments)
        result["swer"] = swer_res["swer"]
        result["speaker_wers"] = swer_res["speaker_wers"]
        result["speaker_mapping"] = swer_res["speaker_mapping"]

        qtp_res = compute_stream_qtp(ref_segments, hyp_segments)
        result["qtp_f1_stream"] = qtp_res["qtp_f1"]
        result["qtp_f1_per_stream"] = qtp_res["per_stream"]
    else:
        result["swer"] = None
        result["qtp_f1_stream"] = None

    return result


# =============================================================================
# Corpus aggregation
# =============================================================================

def bootstrap_ci(
    values: List[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> Tuple[float, float, float]:
    """Mean and bootstrap (1 - alpha) CI over sessions."""
    vals = [v for v in values if v is not None]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    mean = sum(vals) / len(vals)
    boots = sorted(
        sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(n_boot)
    )
    lo = boots[int((alpha / 2) * len(boots))]
    hi = boots[int((1 - alpha / 2) * len(boots)) - 1]
    return mean, lo, hi


def summarize(per_session: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    summary = {}
    for metric in ("der", "wer", "swer", "qtp_f1_stream", "qtp_f1_overall"):
        values = [r.get(metric) for r in per_session.values()]
        n = sum(1 for v in values if v is not None)
        if n == 0:
            continue
        mean, lo, hi = bootstrap_ci(values)
        summary[metric] = {"mean": mean, "ci95": [lo, hi], "n_sessions": n}
    return summary


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Diarization-dependent metrics: DER, WER, sWER, QTP-F1.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage:")[1] if __doc__ and "Usage:" in __doc__ else None,
    )
    parser.add_argument("--ref-dir", type=Path, required=True,
                        help="Reference transcripts (e.g. data/references)")
    parser.add_argument("--hyp-dir", type=Path, required=True,
                        help="Hypothesis transcripts (e.g. data/diar_whisperx)")
    parser.add_argument("--output", "-o", type=Path, default=None,
                        help="Write per-session and summary results to this JSON file")
    parser.add_argument("--skip-der", action="store_true",
                        help="Skip DER (e.g. when pyannote is not installed)")
    args = parser.parse_args()

    sessions = discover_sessions(args.ref_dir, args.hyp_dir)
    if not sessions:
        print("No matching sessions. Check --ref-dir and --hyp-dir.")
        sys.exit(1)

    der_warned = False
    per_session: Dict[str, Dict[str, Any]] = {}
    print(f"{'Session':<20} {'DER':>8} {'WER':>8} {'sWER':>8} {'QTP-F1':>8}")
    print("-" * 57)
    for index, (session_id, ref_path, hyp_path) in enumerate(sessions, 1):
        res = evaluate_session_dirs(load_segments(ref_path), load_segments(hyp_path))

        res["der"] = None
        if not args.skip_der:
            res["der"] = compute_der(ref_path, hyp_path)
            if res["der"] is None and not der_warned:
                print("(pyannote not installed — DER skipped; use --skip-der to silence)")
                der_warned = True

        per_session[session_id] = res

        def pct(v):
            return f"{v*100:7.2f}%" if v is not None else "      --"

        qtp = f"{res['qtp_f1_stream']:8.3f}" if res["qtp_f1_stream"] is not None else "      --"
        label = f"SESSION_{index:03d}"
        print(f"{label:<20} {pct(res['der'])} {pct(res['wer'])} {pct(res['swer'])} {qtp}")

    summary = summarize(per_session)
    print("\nSummary (mean [95% bootstrap CI]):")
    labels = {
        "der": "DER",
        "wer": "WER",
        "swer": "sWER",
        "qtp_f1_stream": "QTP-F1 (per stream)",
        "qtp_f1_overall": "QTP-F1 (pooled)",
    }
    for metric, label in labels.items():
        if metric not in summary:
            continue
        s = summary[metric]
        if metric in ("der", "wer", "swer"):
            print(f"  {label:<22} {s['mean']*100:6.2f}% "
                  f"[{s['ci95'][0]*100:.2f}%, {s['ci95'][1]*100:.2f}%]  (n={s['n_sessions']})")
        else:
            print(f"  {label:<22} {s['mean']:6.3f} "
                  f"[{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]  (n={s['n_sessions']})")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per_session": per_session}, f, indent=2)
        print("\nResults written to the requested output file.")


if __name__ == "__main__":
    main()
