"""Filter gold and predicted PII spans, then score one backend."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=Path("data/psychs-bench/labels/pii_gold.jsonl"))
    parser.add_argument("--pred-dir", type=Path, default=Path("data/pii_annotations_presidio"))
    args = parser.parse_args()
    if not args.gold.is_file() or not any(args.pred_dir.glob("*/*.jsonl")):
        parser.error("Provide --gold file.jsonl and --pred-dir containing <session>/*.jsonl.")
    work = HERE.parents[2] / "data/interspeech2026"
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as tmp:
        gold = Path(tmp) / "gold.jsonl"
        pred = Path(tmp) / "predictions"
        for script, source, target in [
            ("prepare_gold.py", args.gold, gold),
            ("prepare_predictions.py", args.pred_dir, pred),
        ]:
            subprocess.run([sys.executable, HERE / script, "--in", source, "--out", target], check=True)
        subprocess.run([sys.executable, HERE.parents[2] / "src/dialog_deid/evaluation/pii_metrics.py",
                        "--pred-dir", pred, "--gold-labels", gold], check=True)


if __name__ == "__main__":
    main()
