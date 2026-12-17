import argparse
import json
import os
import re
import jiwer
import numpy as np
from scipy import stats
from pathlib import Path

FILLERS = [
    "um", "uh", "erm", "mm", "hmm",
    "like", "you know",
    "sort of", "kind of",
    "okay", "ok", "yeah"
]

class RemoveBracketed(jiwer.AbstractTransform):
    def __init__(self):
        self.pattern = re.compile(r"\[[^\]]+\]")  # remove [inaudible], [laughter], etc.

    def process_string(self, s: str) -> str:
        return self.pattern.sub(" ", s)

    def process_list(self, inp):
        return inp

class RemoveRepeatedWords(jiwer.AbstractTransform):
    def __init__(self):
        # Matches a word boundary, a word, then one or more groups of (whitespace + same word) + word boundary
        self.pattern = re.compile(r'\b(\w+)(?:\s+\1\b)+')

    def process_string(self, s: str) -> str:
        return self.pattern.sub(r'\1', s)

    def process_list(self, inp):
        return [self.process_string(s) for s in inp]

class RemoveIsolatedLetters(jiwer.AbstractTransform):
    """
    Remove single-letter tokens that are not real words ('a', 'i').
    This cleans up stutters like 'i f i felt' -> 'i i felt'.
    """
    def process_string(self, s: str) -> str:
        words = s.split()
        cleaned = [w for w in words if len(w) > 1 or w.lower() in {"a", "i"}]
        return " ".join(cleaned)

    def process_list(self, inp):
        return [self.process_string(s) for s in inp]

def load_time_window(meeting_ids_path="data/ami_audio/meeting_ids.json"):
    """Loads the evaluation time window from meeting_ids.json."""
    try:
        if os.path.exists(meeting_ids_path):
            with open(meeting_ids_path, 'r') as f:
                data = json.load(f)
                return data.get("time_window", {})
    except Exception as e:
        print(f"Warning: Could not load time window: {type(e).__name__}")
    return {}

def filter_segments(segments, start_window, end_window):
    """
    Filters segments/words that are within the time window.
    
    Args:
        segments: List of segment dictionaries (containing 'text', 'start', 'end', and optionally 'words')
        start_window: Start time in seconds
        end_window: End time in seconds
        
    Returns:
        Filtered text string.
    """
    filtered_text_parts = []
    
    for seg in segments:
        # Check if segment overlaps with window
        seg_start = seg.get("start", 0)
        seg_end = seg.get("end", 0)
        
        # If segment is completely outside, skip
        if seg_end < start_window or seg_start > end_window:
            continue
            
        # If word-level info is available, use it for precise filtering
        if "words" in seg and seg["words"]:
            for word_info in seg["words"]:
                # specific validation for words that might be a list of strings instead of dicts in some formats
                if isinstance(word_info, str):
                    # fallback if words is list of strings (rare but possible in some simpler formats)
                    # we can't filter precisely, so we take the whole segment if it matches mostly
                    pass 
                elif isinstance(word_info, dict):
                    w_start = word_info.get("start", seg_start)
                    w_end = word_info.get("end", seg_end)
                    # Include word if its midpoint is within window (or strict logic)
                    # Strict: word must end after window start and start before window end? 
                    # Let's say: if the word center is within window
                    w_center = (w_start + w_end) / 2
                    if start_window <= w_center <= end_window:
                        filtered_text_parts.append(word_info.get("word", "").strip())
            continue
            
        # Fallback to segment level filtering if no word timestamps
        # If segment is partially inside, we include it (crude approximation) or try to proportional include
        # For fairness, if > 50% of segment is inside, we keep it? 
        # Or just checking overlap.
        # Let's keep it if the center is inside
        seg_center = (seg_start + seg_end) / 2
        if start_window <= seg_center <= end_window:
             filtered_text_parts.append(seg.get("text", "").strip())

    return " ".join(filtered_text_parts).strip()

def load_transcript_text(json_path, time_window=None):
    """Loads transcript text from JSON (list of segments or WhisperX format)."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    segments = data
    if isinstance(data, dict) and 'segments' in data:
        segments = data['segments']
    
    # Ensure segments is a list
    if not isinstance(segments, list):
        segments = []

    if time_window and "start_seconds" in time_window and "end_seconds" in time_window:
        return filter_segments(segments, time_window["start_seconds"], time_window["end_seconds"])
        
    # Concatenate text (fallback)
    return " ".join([seg.get("text", "").strip() for seg in segments])

def main():
    parser = argparse.ArgumentParser(description="Compute WER between hypothesis and gold transcripts.")
    parser.add_argument("--hyp-dir", default="data/transcript_whisper", help="Directory containing hypothesis JSON transcripts.")
    parser.add_argument("--ref-dir", default="data/gold_transcripts", help="Directory containing reference/gold JSON transcripts.")
    
    args = parser.parse_args()
    
    hyp_path = Path(args.hyp_dir)
    ref_path = Path(args.ref_dir)
    
    if not hyp_path.exists():
        print("Hypothesis directory not found")
        return
    if not ref_path.exists():
        print("Reference directory not found")
        return

    # Find matching files
    # Support both nested structure (Session/gold.json) and flat structure (Session.json)
    
    session_results = []  # Store (session_id, wer, error) triplets
    wer_scores = []

    # 1. Try iterating over subdirectories (Original behavior)
    session_dirs = [d for d in ref_path.iterdir() if d.is_dir()]
    
    # 2. Try iterating over JSON files (New flat behavior)
    ref_files = list(ref_path.glob("*.json"))
    
    transformation = jiwer.Compose([
        RemoveBracketed(),
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.Strip(),
        jiwer.RemoveSpecificWords(FILLERS),
        jiwer.RemoveMultipleSpaces(),
        RemoveRepeatedWords(),
        RemoveIsolatedLetters(),
    ])

    time_window = load_time_window()
    if time_window:
        print(f"Applying Time Window: {time_window.get('start_formatted')} - {time_window.get('end_formatted')} "
              f"({time_window.get('start_seconds')}s - {time_window.get('end_seconds')}s)")

    # helper to process a pair
    def process_pair(session_id, ref_file, hyp_file):
        try:
            ref_text = load_transcript_text(ref_file, time_window)
            hyp_text = load_transcript_text(hyp_file, time_window)
            
            ref_text_norm = transformation(ref_text)
            hyp_text_norm = transformation(hyp_text)
            
            # handle empty references
            if not ref_text_norm.strip():
                 return None, "EMPTY REF"

            wer = jiwer.wer(ref_text_norm, hyp_text_norm)
            return wer, None
        except Exception as e:
            return None, type(e).__name__

    # Strategy: Build a map of session_id -> ref_file
    ref_map = {}
    
    for d in session_dirs:
        gold_files = list(d.glob("*.json"))
        if gold_files:
            # Prefer 'gold.json'
            gold_file = next((f for f in gold_files if f.name == "gold.json"), gold_files[0])
            ref_map[d.name] = gold_file
            
    for f in ref_files:
        if f.stem not in ref_map: # Don't overwrite if dir exists (unlikely collision)
            ref_map[f.stem] = f

    # Iterate over found references and look for hypotheses
    for session_id, ref_file in sorted(ref_map.items()):
        
        # Look for hypothesis
        # 1. Check if hyp_path/session_id is a directory
        hyp_session_dir = hyp_path / session_id
        hyp_file = None
        
        if hyp_session_dir.is_dir():
            hyp_files = list(hyp_session_dir.glob("*.json"))
            if hyp_files:
                hyp_file = hyp_files[0]
        else:
            # 2. Check if hyp_path/session_id.json exists
            candidate = hyp_path / f"{session_id}.json"
            if candidate.exists():
                hyp_file = candidate
                
        if not hyp_file:
            session_results.append((session_id, None, "MISSING HYP"))
            continue
            
        wer, error = process_pair(session_id, ref_file, hyp_file)
        if error:
            session_results.append((session_id, None, error))
        else:
            wer_scores.append(wer)
            session_results.append((session_id, wer, None))

    # Print results sorted by session ID
    print(f"{'Session':<15} {'WER':<10}")
    print("-" * 25)
    
    for index, (_, wer, error) in enumerate(session_results, 1):
        label = f"SESSION_{index:03d}"
        if error:
            print(f"{label:<15} {error}")
        else:
            print(f"{label:<15} {wer * 100:.2f}%")

    if len(wer_scores) > 0:
        wer_array = np.array(wer_scores) * 100  # Convert to percentage
        
        mean_wer = np.mean(wer_array)
        std_wer = np.std(wer_array, ddof=1)  # Sample std dev
        median_wer = np.median(wer_array)
        min_wer = np.min(wer_array)
        max_wer = np.max(wer_array)
        n = len(wer_array)
        
        # 95% Confidence Interval using t-distribution
        sem = stats.sem(wer_array)  # Standard error of the mean
        ci_95 = stats.t.interval(0.95, df=n-1, loc=mean_wer, scale=sem)
        margin_of_error = (ci_95[1] - ci_95[0]) / 2
        
        print("-" * 25)
        print(f"\n{'='*40}")
        print("SUMMARY STATISTICS")
        print(f"{'='*40}")
        print(f"  N sessions:     {n}")
        print(f"  Mean WER:       {mean_wer:.2f}%")
        print(f"  Std Dev:        {std_wer:.2f}%")
        print(f"  Median WER:     {median_wer:.2f}%")
        print(f"  Min WER:        {min_wer:.2f}%")
        print(f"  Max WER:        {max_wer:.2f}%")
        print(f"  95% CI:         [{ci_95[0]:.2f}%, {ci_95[1]:.2f}%]")
        print(f"  Margin of Error: ±{margin_of_error:.2f}%")
        print(f"{'='*40}")
    else:
        print("No comparisons performed.")

if __name__ == "__main__":
    main()
