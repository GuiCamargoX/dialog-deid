"""
Role mapping evaluation metrics.

Compares predicted role mappings against gold standard labels.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple


def load_role_labels(labels_path: Path) -> Dict[str, Dict[str, str]]:
    """Load gold role labels."""
    with open(labels_path) as f:
        return json.load(f)


def extract_roles_from_transcript(transcript_path: Path) -> Dict[str, str]:
    """
    Extract speaker roles from a transcript JSON file.
    
    Returns mapping like {"SPEAKER_00": "S1", "SPEAKER_01": "S2"}
    or {"S1": "interviewer", "S2": "interviewee"} depending on format.
    """
    with open(transcript_path) as f:
        data = json.load(f)
    
    # Handle different formats
    if isinstance(data, dict):
        # Format: {"segments": [...], "role_mapping": {...}}
        if "role_mapping" in data:
            return data["role_mapping"]
        segments = data.get("segments", [])
    else:
        # Format: [{"speaker": "S1", ...}, ...]
        segments = data
    
    # Extract unique speakers and their roles from segments
    speakers = {}
    for seg in segments:
        speaker = seg.get("speaker", "")
        role = seg.get("role", "")
        if speaker and role:
            speakers[speaker] = role
    
    return speakers


def evaluate_role_mapping(
    pred_dir: Path,
    gold_labels: Dict[str, Dict[str, str]],
) -> Dict:
    """
    Evaluate role mapping predictions against gold labels.
    
    Args:
        pred_dir: Directory containing predicted role-mapped transcripts
        gold_labels: Gold standard role mappings
    
    Returns:
        Evaluation results with accuracy metrics
    """
    results = {
        "total_sessions": 0,
        "correct_sessions": 0,
        "incorrect_sessions": [],
        "missing_sessions": [],
        "per_session": {},
    }
    
    for session_id, gold_roles in gold_labels.items():
        results["total_sessions"] += 1
        
        # Find transcript file
        session_dir = pred_dir / session_id
        if not session_dir.exists():
            results["missing_sessions"].append(session_id)
            continue
        
        transcript_files = list(session_dir.glob("*.json"))
        if not transcript_files:
            results["missing_sessions"].append(session_id)
            continue
        
        transcript_path = transcript_files[0]
        
        try:
            pred_roles = extract_roles_from_transcript(transcript_path)
            
            # Compare predictions to gold
            # pred_roles might be {"SPEAKER_00": "S1", "SPEAKER_01": "S2"}
            # or {"S1": "interviewer", "S2": "interviewee"}
            
            correct = True
            session_result = {"gold": gold_roles, "pred": pred_roles, "match": True}
            
            # Check if S1/S2 mapping matches gold
            for speaker, gold_role in gold_roles.items():
                pred_role = pred_roles.get(speaker, "")
                if pred_role.lower() != gold_role.lower():
                    correct = False
                    session_result["match"] = False
                    break
            
            if correct:
                results["correct_sessions"] += 1
            else:
                results["incorrect_sessions"].append(session_id)
            
            results["per_session"][session_id] = session_result
            
        except Exception as e:
            results["missing_sessions"].append(session_id)
            results["per_session"][session_id] = {"error": str(e)}
    
    # Calculate accuracy
    evaluated = results["total_sessions"] - len(results["missing_sessions"])
    if evaluated > 0:
        results["accuracy"] = results["correct_sessions"] / evaluated
    else:
        results["accuracy"] = 0.0
    
    return results


def print_report(results: Dict) -> None:
    """Print evaluation report."""
    print("\n" + "=" * 50)
    print("ROLE MAPPING EVALUATION REPORT")
    print("=" * 50)
    
    print(f"\nTotal sessions: {results['total_sessions']}")
    print(f"Evaluated: {results['total_sessions'] - len(results['missing_sessions'])}")
    print(f"Missing: {len(results['missing_sessions'])}")
    print(f"Correct: {results['correct_sessions']}")
    print(f"Incorrect: {len(results['incorrect_sessions'])}")
    print(f"\nAccuracy: {results['accuracy']:.1%}")
    

def main():
    parser = argparse.ArgumentParser(description="Evaluate role mapping accuracy")
    parser.add_argument("--pred-dir", "-p", required=True, type=Path,
                        help="Directory containing predicted role-mapped transcripts")
    parser.add_argument("--gold-labels", "-g", required=True, type=Path,
                        help="Path to gold role_labels.json")
    parser.add_argument("--output", "-o", type=Path,
                        help="Output path for detailed results JSON")
    
    args = parser.parse_args()
    
    # Load gold labels
    gold_labels = load_role_labels(args.gold_labels)
    print(f"Loaded {len(gold_labels)} gold labels")
    
    # Evaluate
    results = evaluate_role_mapping(args.pred_dir, gold_labels)
    
    # Print report
    print_report(results)
    
    # Save detailed results
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print("\nDetailed results saved.")


if __name__ == "__main__":
    main()
