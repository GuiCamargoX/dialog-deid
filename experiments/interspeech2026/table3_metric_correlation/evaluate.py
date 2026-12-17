"""Pool PSYCHS session × system rows and report Table 3 correlations."""
import argparse
import csv
from itertools import combinations
from math import isfinite
from pathlib import Path

from scipy.stats import pearsonr, spearmanr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/interspeech2026/table1"),
                        help="One CSV per backend with wer,swer,qtp_role columns")
    args = parser.parse_args()
    columns = {"wer": [], "swer": [], "qtp_role": []}
    files = sorted(args.input_dir.glob("*.csv"))
    for path in files:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                try:
                    values = [float(row[k]) for k in columns]
                except (KeyError, TypeError, ValueError):
                    parser.error("Expected numeric wer,swer,qtp_role columns in each CSV.")
                if not all(map(isfinite, values)):
                    parser.error("Metrics must be finite.")
                for column, value in zip(columns.values(), values):
                    column.append(value)
    n = len(columns["wer"])
    if n < 3 or any(len(set(values)) < 2 for values in columns.values()):
        parser.error("Need at least three rows and variation in each metric. Run Table 1 (psychs) first.")
    print(f"{len(files)} systems, n={n} session × system pairs (paper: n=57)")
    for (a, x), (b, y) in combinations(columns.items(), 2):
        print(f"{a} vs {b}: Spearman {spearmanr(x, y)[0]:+.2f}, Pearson {pearsonr(x, y)[0]:+.2f}")


if __name__ == "__main__":
    main()
