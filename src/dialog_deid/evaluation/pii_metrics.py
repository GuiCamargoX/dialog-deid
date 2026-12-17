#!/usr/bin/env python
"""
PII Extraction Evaluation Script.

Compares PII extraction predictions against gold annotations.
Computes F1-scores by HIPAA-like category.
"""
import argparse
import json
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Any, Tuple


def load_gold_annotations(gold_path: Path) -> Dict[str, Dict[int, Dict]]:
    """
    Load gold annotations from JSONL file.
    
    Returns:
        Dict mapping session_id -> segment_index -> gold entry
    """
    gold = defaultdict(dict)
    with open(gold_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                session_id = entry["session_id"]
                seg_idx = entry["segment_index"]
                if seg_idx in gold[session_id]:
                    raise ValueError("Duplicate gold segment")
                gold[session_id][seg_idx] = entry
    return gold


def load_predictions(pred_dir: Path) -> List[Dict[str, Any]]:
    """Load prediction annotations from JSONL files in directory."""
    predictions = []
    for session_dir in pred_dir.iterdir():
        if not session_dir.is_dir():
            continue
        for jsonl_file in session_dir.glob("*.jsonl"):
            with open(jsonl_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        predictions.append(json.loads(line))
    return predictions


def entities_match(pred: Dict, gold: Dict, tolerance: int = 2) -> bool:
    """
    Check if two entities match.
    Match criteria: same category and overlapping spans (within tolerance).
    """
    if pred["category"] != gold["category"]:
        return False
    
    # Check overlap with tolerance
    pred_start, pred_end = pred["start_char"], pred["end_char"]
    gold_start, gold_end = gold["start_char"], gold["end_char"]
    
    # Allow some tolerance in character positions
    overlap = (pred_start <= gold_end + tolerance and 
               pred_end >= gold_start - tolerance)
    
    return overlap


def compute_metrics_for_category(
    predictions: List[Dict],
    gold: List[Dict],
    category: str
) -> Tuple[int, int, int]:
    """
    Compute TP, FP, FN for a specific category.
    
    Returns: (true_positives, false_positives, false_negatives)
    """
    pred_cat = [e for e in predictions if e["category"] == category]
    gold_cat = [e for e in gold if e["category"] == category]
    
    matched_gold = set()
    matched_pred = set()
    
    # Find matches
    for i, pred in enumerate(pred_cat):
        for j, g in enumerate(gold_cat):
            if j not in matched_gold and entities_match(pred, g):
                matched_pred.add(i)
                matched_gold.add(j)
                break
    
    tp = len(matched_gold)
    fp = len(pred_cat) - len(matched_pred)
    fn = len(gold_cat) - len(matched_gold)
    
    return tp, fp, fn


def compute_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """Compute precision, recall, F1 from TP, FP, FN."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    
    return precision, recall, f1


# Map categories to HIPAA-like groupings
CATEGORY_GROUPS = {
    "Names": ["NAME"],
    "Dates": ["DATE"],
    "Contact": ["CONTACT"],
    "Locations": ["LOCATION"],
    "IDs": ["ID"],
    "Organizations": ["ORG"],
    "Ages": ["AGE"],
    "Other": ["OTHER"],
}

TABLE_CATEGORIES = ["Names", "Dates", "Contact", "Locations"]


def main():
    parser = argparse.ArgumentParser(description="Evaluate PII extraction against gold labels")
    parser.add_argument("--pred-dir", "-p", type=Path, required=True,
                        help="Directory containing predicted PII annotations")
    parser.add_argument("--gold-labels", "-g", type=Path, required=True,
                        help="Path to gold pii_gold.jsonl")
    parser.add_argument("--output", "-o", type=Path, default=None,
                        help="Output JSON file for detailed results")
    
    args = parser.parse_args()
    
    # Load gold annotations
    gold_annotations = load_gold_annotations(args.gold_labels)
    print(f"Loaded gold annotations for {len(gold_annotations)} sessions")
    
    # Load predictions
    predictions = load_predictions(args.pred_dir)
    print(f"Loaded {len(predictions)} predicted segments")
    
    # Aggregate metrics
    metrics = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    total_time = 0.0
    indexed = {}
    for pred in predictions:
        key = (pred["session_id"], pred["segment_index"])
        if key in indexed:
            parser.error("Duplicate prediction for a segment")
        indexed[key] = pred

    # Score the full reference set: missing predictions must count as misses.
    total_segments = sum(map(len, gold_annotations.values()))
    missing_predictions = 0
    timed_segments = 0
    for gold_entry in (row for session in gold_annotations.values() for row in session.values()):
        key = (gold_entry["session_id"], gold_entry["segment_index"])
        pred = indexed.pop(key, None)
        if pred is None:
            missing_predictions += 1
            pred = {}
        gold_entities = gold_entry["entities"]
        pred_entities = pred.get("entities", [])
        
        # Aggregate timing
        if "time_seconds" in pred:
            total_time += pred["time_seconds"]
            timed_segments += 1
        
        # Compute metrics for each category group
        for group_name, categories in CATEGORY_GROUPS.items():
            for cat in categories:
                tp, fp, fn = compute_metrics_for_category(pred_entities, gold_entities, cat)
                metrics[group_name]["tp"] += tp
                metrics[group_name]["fp"] += fp
                metrics[group_name]["fn"] += fn
    
    # Compute F1 scores
    f1_by_cat = {}
    for group_name in CATEGORY_GROUPS.keys():
        m = metrics[group_name]
        _, _, f1 = compute_f1(m["tp"], m["fp"], m["fn"])
        f1_by_cat[group_name] = f1
    
    # Micro F1
    total_tp = sum(metrics[c]["tp"] for c in TABLE_CATEGORIES)
    total_fp = sum(metrics[c]["fp"] for c in TABLE_CATEGORIES)
    total_fn = sum(metrics[c]["fn"] for c in TABLE_CATEGORIES)
    _, _, micro_f1 = compute_f1(total_tp, total_fp, total_fn)
    
    # Macro F1
    macro_f1 = sum(f1_by_cat[c] for c in TABLE_CATEGORIES) / len(TABLE_CATEGORIES)
    
    # Print results
    print("\n" + "=" * 60)
    print("PII Extraction Evaluation Results")
    print("=" * 60)
    print(f"\nTotal segments: {total_segments}")
    if missing_predictions:
        print(f"Missing predictions: {missing_predictions}")
    if indexed:
        print(f"Missing gold: {len(indexed)}")
    
    print("\n" + "-" * 60)
    print(f"{'Category':<15} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 60)
    
    for cat in TABLE_CATEGORIES:
        m = metrics[cat]
        p, r, f1 = compute_f1(m["tp"], m["fp"], m["fn"])
        print(f"{cat:<15} {p:>9.1%} {r:>9.1%} {f1:>9.1%}")
    
    print("-" * 60)
    
    # Overall
    overall_p, overall_r, _ = compute_f1(total_tp, total_fp, total_fn)
    print(f"{'Micro':<15} {overall_p:>9.1%} {overall_r:>9.1%} {micro_f1:>9.1%}")
    print(f"{'Macro':<15} {'-':>10} {'-':>10} {macro_f1:>9.1%}")
    
    print("-" * 60)
    
    # Timing
    if total_time > 0:
        print(f"\nTotal time: {total_time:.2f}s")
        print(f"Avg per segment: {total_time/timed_segments*1000:.1f}ms")
        throughput = timed_segments / total_time * 3600
        print(f"Throughput: {throughput:.0f} segments/hr")
    
    print("=" * 60)
    
    # Entity counts
    print(f"\nEntity counts:")
    print(f"  TP: {total_tp}, FP: {total_fp}, FN: {total_fn}")
    
    # Save results
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output_data = {
            "total_segments": total_segments,
            "missing_predictions": missing_predictions,
            "missing_gold": len(indexed),
            "f1_by_category": f1_by_cat,
            "micro_f1": micro_f1,
            "macro_f1": macro_f1,
            "metrics": {k: dict(v) for k, v in metrics.items()},
            "total_time": total_time,
        }
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2)
        print("\nResults saved.")


if __name__ == '__main__':
    main()
