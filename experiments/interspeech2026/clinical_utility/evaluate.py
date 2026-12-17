#!/usr/bin/env python3
"""
LOSO (Leave-One-Session-Out) evaluation for PSYCHS composite severity regression.

Uses the 11 scored sessions from psychs-bench and reports:
- RMSE, CCC, Spearman's ρ with bootstrap 95% CIs

Author: Guilherme Camargo
"""

import json
import csv
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]



def load_metadata(metadata_path: Path) -> List[Dict]:
    """Load metadata and filter to scored sessions (in_basetable=TRUE)."""
    sessions = []
    with open(metadata_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('in_basetable', '').upper() == 'TRUE':
                r_pos = int(row['r_pos'])
                sessions.append({
                    'participant_id': row['participant_id'],
                    'type': row.get('type', 'psychs'),
                    'r_pos': r_pos,
                    'audio_path': row.get('audio_path', ''),
                })
    return sessions


def load_transcript_text(transcript_path: Path) -> str:
    """Load transcript and return concatenated text."""
    with open(transcript_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if isinstance(data, dict) and 'segments' in data:
        segments = data['segments']
    elif isinstance(data, list):
        segments = data
    else:
        return ""

    return " ".join(seg.get('text', '').strip() for seg in segments)


def compute_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, CCC, Spearman's rho."""
    # RMSE
    rmse = np.sqrt(np.mean((predictions - targets) ** 2))

    # CCC
    mean_pred = np.mean(predictions)
    mean_true = np.mean(targets)
    var_pred = np.var(predictions)
    var_true = np.var(targets)
    covar = np.mean((predictions - mean_pred) * (targets - mean_true))
    ccc_denom = var_pred + var_true + (mean_pred - mean_true) ** 2
    ccc = 2 * covar / ccc_denom if ccc_denom > 0 else 0.0

    # Spearman
    if len(set(predictions)) > 1 and len(set(targets)) > 1:
        rho, _ = spearmanr(predictions, targets)
        if np.isnan(rho):
            rho = 0.0
    else:
        rho = 0.0

    return {'rmse': rmse, 'ccc': ccc, 'spearman_rho': rho}


def bootstrap_ci(predictions: np.ndarray, targets: np.ndarray, n_bootstrap: int = 1000, ci: float = 0.95) -> Dict[str, Tuple[float, float, float]]:
    """
    Compute bootstrap confidence intervals for metrics.

    Returns:
        Dict with (mean, lower, upper) for each metric.
    """
    n = len(predictions)
    rng = np.random.default_rng(42)

    metrics_bootstrap = {'rmse': [], 'ccc': [], 'spearman_rho': []}

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        boot_preds = predictions[idx]
        boot_targets = targets[idx]

        m = compute_metrics(boot_preds, boot_targets)
        for k in metrics_bootstrap:
            metrics_bootstrap[k].append(m[k])

    alpha = 1 - ci
    results = {}
    for k, vals in metrics_bootstrap.items():
        vals = np.array(vals)
        results[k] = (
            np.mean(vals),
            np.percentile(vals, 100 * alpha / 2),
            np.percentile(vals, 100 * (1 - alpha / 2))
        )

    return results


def simple_text_features(text: str) -> np.ndarray:
    """Extract simple text features for regression (for demo/feasibility)."""
    words = text.lower().split()
    n_words = len(words)

    # Simple cue counts (negation, hedging, temporal)
    negation_cues = ['no', 'not', "don't", "didn't", 'never', 'nothing', 'none', "won't", "can't", "wouldn't"]
    hedging_cues = ['maybe', 'perhaps', 'might', 'possibly', 'probably', 'think', 'guess', 'unsure']
    distress_cues = ['scared', 'anxious', 'worried', 'stressed', 'panic', 'afraid', 'nervous', 'overwhelmed']

    neg_count = sum(1 for w in words if w in negation_cues)
    hedge_count = sum(1 for w in words if w in hedging_cues)
    distress_count = sum(1 for w in words if w in distress_cues)

    # Normalize by word count
    norm = n_words if n_words > 0 else 1

    return np.array([
        n_words / 1000,  # Scaled word count
        neg_count / norm * 100,
        hedge_count / norm * 100,
        distress_count / norm * 100,
    ])


def train_simple_regressor(X_train: np.ndarray, y_train: np.ndarray) -> Tuple[np.ndarray, float]:
    """Train a simple linear regressor using least squares."""
    # Add bias
    X_bias = np.hstack([np.ones((X_train.shape[0], 1)), X_train])

    # Solve via pseudo-inverse (ridge-like regularization for stability)
    reg = 0.1
    weights = np.linalg.solve(X_bias.T @ X_bias + reg * np.eye(X_bias.shape[1]), X_bias.T @ y_train)

    return weights, 0.0


def predict_simple(X: np.ndarray, weights: np.ndarray) -> float:
    """Predict with simple regressor."""
    X_bias = np.hstack([[1], X])
    return float(X_bias @ weights)


def main():
    parser = argparse.ArgumentParser(description="LOSO ridge evaluation on de-identified, role-labelled transcripts.")
    parser.add_argument("--transcripts", type=Path, default=PROJECT_ROOT / "data/pii_redacted")
    parser.add_argument("--metadata", type=Path, default=PROJECT_ROOT / "data/psychs-bench/metadata.csv")
    args = parser.parse_args()
    if not args.metadata.is_file() or not args.transcripts.is_dir():
        parser.error("Provide --metadata CSV and --transcripts directory (see clinical_utility/README.md).")
    data_dir = PROJECT_ROOT / "data"
    metadata_path = args.metadata
    role_dir = args.transcripts  # Use role-mapped transcripts

    # Load scored sessions
    sessions = load_metadata(metadata_path)
    print(f"Found {len(sessions)} scored sessions (in_basetable=TRUE)")

    # Load transcripts and extract features
    session_data = []
    for sess in sessions:
        pid = sess['participant_id']
        itype = sess['type']
        r_pos = sess['r_pos']

        # Find transcript
        sess_dir = role_dir / pid
        if not sess_dir.exists():
            continue

        # Find file matching interview type
        transcript_file = None
        for f in sess_dir.glob("*.json"):
            if itype in f.name:
                transcript_file = f
                break

        if not transcript_file:
            continue

        text = load_transcript_text(transcript_file)
        if not text.strip():
            continue

        features = simple_text_features(text)
        session_data.append({
            'pid': pid,
            'r_pos': r_pos,
            'features': features,
            'text': text[:100] + '...'
        })

    n_sessions = len(session_data)
    print(f"\nUsable sessions: {n_sessions}")

    if n_sessions < 3:
        parser.error("Not enough sessions for LOSO evaluation")

    # LOSO evaluation
    print("\n" + "=" * 70)
    print("LOSO Evaluation")
    print("=" * 70)

    predictions = []
    targets = []

    for i, test_sess in enumerate(session_data):
        # Train on all but this session
        train_data = [s for j, s in enumerate(session_data) if j != i]

        X_train = np.array([s['features'] for s in train_data])
        y_train = np.array([s['r_pos'] for s in train_data])

        # Train
        weights, _ = train_simple_regressor(X_train, y_train)

        # Predict
        pred = predict_simple(test_sess['features'], weights)
        pred = max(0, pred)  # Clamp to non-negative

        predictions.append(pred)
        targets.append(test_sess['r_pos'])


    predictions = np.array(predictions)
    targets = np.array(targets)

    # Compute metrics
    metrics = compute_metrics(predictions, targets)

    print("\n" + "=" * 70)
    print("Results")
    print("=" * 70)

    print(f"\nPoint estimates:")
    print(f"  RMSE:         {metrics['rmse']:.2f}")
    print(f"  CCC:          {metrics['ccc']:.3f}")
    print(f"  Spearman ρ:   {metrics['spearman_rho']:.3f}")

    # Bootstrap CIs
    print(f"\nBootstrap 95% CIs (n={n_sessions}):")
    boot_results = bootstrap_ci(predictions, targets, n_bootstrap=1000)

    for metric, (mean, lower, upper) in boot_results.items():
        print(f"  {metric:<15} {mean:.3f} [{lower:.3f}, {upper:.3f}]")

    # Save results
    output_path = data_dir / "interspeech2026" / "clinical_utility_loso.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "n_sessions": n_sessions,
        "metrics": metrics,
        "bootstrap_ci": {k: {"mean": v[0], "lower": v[1], "upper": v[2]} for k, v in boot_results.items()},
    }

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print("\nAggregate results saved to data/interspeech2026/clinical_utility_loso.json")


if __name__ == "__main__":
    main()
