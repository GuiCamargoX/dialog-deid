"""Score prepared, time-stamped PSYCHS streams and export Table 3 inputs."""
import argparse
import csv
import json
from pathlib import Path
import sys

from jiwer import wer
from metrics import bootstrap_ci, compute_swer_and_qtp, normalize_for_wer

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from dialog_deid.evaluation.eval_metrics import compute_speaker_overlap_matrix, hungarian_speaker_mapping


def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    segments = data["segments"] if isinstance(data, dict) else data
    if not segments:
        raise ValueError("Empty transcript")
    for segment in segments:
        segment["speaker"] = segment.get("role") or segment.get("speaker")
        if not segment["speaker"] or not {"start", "end", "text"} <= segment.keys():
            raise ValueError("Expected start, end, text and a role or speaker on every segment.")
    return segments


def text(segments, speaker=None):
    return " ".join(s["text"].strip() for s in segments if speaker is None or s["speaker"] == speaker)


def score(ref, hyp):
    speakers, labels, overlap = compute_speaker_overlap_matrix(ref, hyp)
    assignment = hungarian_speaker_mapping(speakers, labels, overlap)
    mapping = {role: label for label, role in assignment.items() if role in speakers}
    swer, qtp = compute_swer_and_qtp(
        {s: (text(ref, s), []) for s in speakers},
        {s: text(hyp, s) for s in labels},
        {s: mapping.get(s) for s in speakers},
    )
    return {"wer": wer(normalize_for_wer(text(ref)), normalize_for_wer(text(hyp))),
            "swer": swer, "qtp_role": qtp}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr", required=True, choices=["whisperx", "aws", "azure", "long"])
    parser.add_argument("--ref-dir", type=Path, default=Path("data/psychs-bench/transcripts"))
    parser.add_argument("--hyp-dir", type=Path, help="Default: data/diar_<asr>")
    args = parser.parse_args()
    folder = args.hyp_dir or Path(f"data/diar_{args.asr}")
    rows = []
    for gold in sorted(args.ref_dir.glob("*/gold.json")):
        session = gold.parent.name
        candidates = list((folder / session).glob("*.json"))
        flat = folder / f"{session}.json"
        if flat.is_file():
            candidates.append(flat)
        if len(candidates) > 1:
            parser.error("Multiple predictions for a session. Keep one JSON per session.")
        if candidates:
            rows.append(score(load(gold), load(candidates[0])))
    if not rows:
        parser.error("No matching sessions. Check --ref-dir and --hyp-dir.")
    output = Path("data/interspeech2026/table1") / f"{args.asr}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} matched sessions → {output}")
    for key in rows[0]:
        mean, low, high = bootstrap_ci([row[key] for row in rows])
        fmt = ".3f" if key == "qtp_role" else ".2%"
        print(f"{key}: {mean:{fmt}} (95% CI {low:{fmt}}–{high:{fmt}})")


if __name__ == "__main__":
    main()
