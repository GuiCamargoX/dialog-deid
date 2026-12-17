#!/usr/bin/env python3
"""
CLI script for computing ASR evaluation metrics.

Usage:
    python -m dialog_deid.evaluation.cli_eval_metrics --input data.jsonl --output metrics.json
    
Input format (JSONL):
    Each line is a JSON object representing a session:
    {
        "session_id": "session_001",
        "segments": [
            {"role": "teacher", "ref_text": "...", "hyp_text": "..."},
            {"role": "student", "ref_text": "...", "hyp_text": "..."},
            ...
        ]
    }
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
import csv

import numpy as np

from dialog_deid.evaluation.eval_metrics import evaluate_session


def load_sessions_from_jsonl(input_path: Path) -> List[Dict[str, Any]]:
    """
    Load sessions from JSONL file.
    
    Each line should be a JSON object with:
    - session_id: string (optional)
    - segments: list of segment dicts
    
    Args:
        input_path: Path to JSONL file
        
    Returns:
        List of session dicts
    """
    sessions = []
    
    with open(input_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                session = json.loads(line)
                if "session_id" not in session:
                    session["session_id"] = f"session_{line_num:04d}"
                sessions.append(session)
            except json.JSONDecodeError:
                print(f"Warning: Skipping line {line_num} due to JSON error")
    
    return sessions


def load_sessions_from_json(input_path: Path) -> List[Dict[str, Any]]:
    """
    Load sessions from a single JSON file containing a list.
    
    Args:
        input_path: Path to JSON file
        
    Returns:
        List of session dicts
    """
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if isinstance(data, list):
        sessions = []
        for i, session in enumerate(data):
            if "session_id" not in session:
                session["session_id"] = f"session_{i+1:04d}"
            sessions.append(session)
        return sessions
    elif isinstance(data, dict) and "segments" in data:
        # Single session
        if "session_id" not in data:
            data["session_id"] = "session_0001"
        return [data]
    else:
        raise ValueError("JSON file must contain a list of sessions or a single session dict")


def compute_aggregate_stats(values: List[float]) -> Dict[str, float]:
    """
    Compute aggregate statistics for a list of values.
    
    Args:
        values: List of metric values
        
    Returns:
        Dict with mean, std, min, max, median
    """
    if not values:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "median": 0.0,
            "n": 0
        }
    
    arr = np.array(values)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "n": len(arr)
    }


def run_evaluation(sessions: List[Dict[str, Any]], verbose: bool = True) -> Dict[str, Any]:
    """
    Run evaluation on all sessions and compute aggregate metrics.
    
    Args:
        sessions: List of session dicts
        verbose: Print progress
        
    Returns:
        Dict with per-session and aggregate results
    """
    session_results = []
    
    # Collect values for aggregation
    wer_values = []
    rwer_values = []
    role_wer_values = {}
    qtp_overall_f1_values = []
    qtp_negation_f1_values = []
    qtp_modality_f1_values = []
    qtp_temporal_f1_values = []
    
    for i, session in enumerate(sessions):
        session_id = session.get("session_id", f"session_{i+1:04d}")
        segments = session.get("segments", [])
        
        if verbose:
            print(f"Processing SESSION_{i+1:03d} ({len(segments)} segments)...")
        
        if not segments:
            print(f"  Warning: No segments in SESSION_{i+1:03d}")
            continue
        
        # Compute metrics
        result = evaluate_session(segments)
        result["session_id"] = session_id
        session_results.append(result)
        
        # Collect for aggregation
        wer_values.append(result["wer"]["wer"])
        rwer_values.append(result["rwer"]["rwer"])
        for role, metrics in result["rwer"]["by_role"].items():
            role_wer_values.setdefault(role, []).append(metrics["wer"])
        qtp_overall_f1_values.append(result["qtp"]["overall"]["f1"])
        qtp_negation_f1_values.append(result["qtp"]["negation"]["f1"])
        qtp_modality_f1_values.append(result["qtp"]["modality"]["f1"])
        qtp_temporal_f1_values.append(result["qtp"]["temporal"]["f1"])
    
    # Compute aggregates
    aggregate = {
        "wer": compute_aggregate_stats(wer_values),
        "rwer": compute_aggregate_stats(rwer_values),
        "by_role": {role: compute_aggregate_stats(values) for role, values in role_wer_values.items()},
        "qtp_overall_f1": compute_aggregate_stats(qtp_overall_f1_values),
        "qtp_negation_f1": compute_aggregate_stats(qtp_negation_f1_values),
        "qtp_modality_f1": compute_aggregate_stats(qtp_modality_f1_values),
        "qtp_temporal_f1": compute_aggregate_stats(qtp_temporal_f1_values),
    }
    
    aggregate.update({f"{role}_wer": stats for role, stats in aggregate["by_role"].items()})
    return {
        "sessions": session_results,
        "aggregate": aggregate
    }


def print_summary(results: Dict[str, Any]) -> None:
    """Print a formatted summary of results."""
    agg = results["aggregate"]
    n = agg["wer"]["n"]
    
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Sessions evaluated: {n}")
    print()
    
    print("WER (Word Error Rate):")
    print(f"  Overall WER:    {agg['wer']['mean']*100:.2f}% ± {agg['wer']['std']*100:.2f}%")
    print()
    
    print("rWER (Role-aware WER):")
    print(f"  rWER (avg):     {agg['rwer']['mean']*100:.2f}% ± {agg['rwer']['std']*100:.2f}%")
    for role, stats in agg["by_role"].items():
        print(f"  {role} WER: {stats['mean']*100:.2f}% ± {stats['std']*100:.2f}%")
    print()
    
    print("QTP-F1 (Qualifier/Temporal Preservation):")
    print(f"  Overall F1:     {agg['qtp_overall_f1']['mean']*100:.2f}% ± {agg['qtp_overall_f1']['std']*100:.2f}%")
    print(f"  Negation F1:    {agg['qtp_negation_f1']['mean']*100:.2f}% ± {agg['qtp_negation_f1']['std']*100:.2f}%")
    print(f"  Modality F1:    {agg['qtp_modality_f1']['mean']*100:.2f}% ± {agg['qtp_modality_f1']['std']*100:.2f}%")
    print(f"  Temporal F1:    {agg['qtp_temporal_f1']['mean']*100:.2f}% ± {agg['qtp_temporal_f1']['std']*100:.2f}%")
    print("=" * 60)


def save_csv_summary(results: Dict[str, Any], output_path: Path) -> None:
    """Save per-session results to CSV."""
    csv_path = output_path.with_suffix('.csv')
    
    fieldnames = [
        "session_id",
        "wer", "substitutions", "deletions", "insertions", "n_ref",
        "rwer", *(f"{role}_wer" for role in results["aggregate"]["by_role"]),
        "qtp_overall_f1", "qtp_overall_precision", "qtp_overall_recall",
        "qtp_negation_f1", "qtp_modality_f1", "qtp_temporal_f1"
    ]
    
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for session in results["sessions"]:
            row = {
                "session_id": session["session_id"],
                "wer": session["wer"]["wer"],
                "substitutions": session["wer"]["substitutions"],
                "deletions": session["wer"]["deletions"],
                "insertions": session["wer"]["insertions"],
                "n_ref": session["wer"]["n_ref"],
                "rwer": session["rwer"]["rwer"],
                **{f"{role}_wer": scores["wer"] for role, scores in session["rwer"]["by_role"].items()},
                "qtp_overall_f1": session["qtp"]["overall"]["f1"],
                "qtp_overall_precision": session["qtp"]["overall"]["precision"],
                "qtp_overall_recall": session["qtp"]["overall"]["recall"],
                "qtp_negation_f1": session["qtp"]["negation"]["f1"],
                "qtp_modality_f1": session["qtp"]["modality"]["f1"],
                "qtp_temporal_f1": session["qtp"]["temporal"]["f1"],
            }
            writer.writerow(row)
    
    print("CSV summary saved.")


def main():
    parser = argparse.ArgumentParser(
        description="Compute ASR evaluation metrics (WER, rWER, QTP-F1)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python -m dialog_deid.evaluation.cli_eval_metrics --input data/sessions.jsonl --output results/metrics.json
    python -m dialog_deid.evaluation.cli_eval_metrics --input data/sessions.json --output results/metrics.json --csv
        """
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to input file (JSONL or JSON)"
    )
    parser.add_argument(
        "--output", "-o",
        default="metrics.json",
        help="Path to output JSON file (default: metrics.json)"
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Also save per-session results as CSV"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    if not input_path.exists():
        print("Error: Input file not found")
        sys.exit(1)
    
    # Load sessions based on file extension
    if input_path.suffix.lower() == ".jsonl":
        sessions = load_sessions_from_jsonl(input_path)
    else:
        sessions = load_sessions_from_json(input_path)
    
    if not sessions:
        print("Error: No sessions found in input file")
        sys.exit(1)
    
    print(f"Loaded {len(sessions)} sessions")
    
    # Run evaluation
    results = run_evaluation(sessions, verbose=not args.quiet)
    
    # Print summary
    print_summary(results)
    
    # Save results
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nResults saved.")
    
    # Optionally save CSV
    if args.csv:
        save_csv_summary(results, output_path)


if __name__ == "__main__":
    main()
