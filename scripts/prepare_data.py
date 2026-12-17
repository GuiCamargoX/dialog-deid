import os
import re
import json
import argparse
from pathlib import Path
import soundfile as sf
import numpy as np
import scipy.signal
from datetime import datetime, timedelta

# Default maximum duration in seconds (10 minutes)
MAX_DURATION_SECONDS = 600.0

def parse_time(time_str):
    """Parses timestamp HH:MM:SS.mmm into seconds."""
    # Handle cases where hours might be missing or format varies slightly if needed
    # The format seen is 00:00:02.737
    dt = datetime.strptime(time_str, "%H:%M:%S.%f")
    delta = timedelta(hours=dt.hour, minutes=dt.minute, seconds=dt.second, microseconds=dt.microsecond)
    return delta.total_seconds()

def parse_transcript(transcript_path, max_duration=None):
    """
    Parses the custom transcript format.
    Format: S<id>: <timestamp> <text>
    Example: S1: 00:00:02.737 Okay. Okay. ...
    
    Args:
        transcript_path: Path to the transcript file.
        max_duration: Maximum duration in seconds. Segments starting after this
                      are excluded. Segments spanning this limit are truncated.
                      If None, no limit is applied.
    """
    segments = []
    with open(transcript_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Regex to capture Speaker, Timestamp, and Text
    # S1: 00:00:02.737 Text...
    pattern = re.compile(r"^(S\d+):\s+(\d{2}:\d{2}:\d{2}\.\d{3})\s+(.*)")

    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        match = pattern.match(line)
        if match:
            speaker = match.group(1)
            timestamp_str = match.group(2)
            text = match.group(3)
            
            start_time = parse_time(timestamp_str)
            
            # Skip segments that start after the max duration
            if max_duration is not None and start_time >= max_duration:
                continue
            
            segments.append({
                "speaker": speaker,
                "start": start_time,
                "text": text
            })
    
    # Infer end times
    for i in range(len(segments) - 1):
        segments[i]["end"] = segments[i+1]["start"]
    
    # For the last segment, we don't have a next start time. 
    # We'll assume a reasonable duration or just give it 2 seconds.
    if segments:
        segments[-1]["end"] = segments[-1]["start"] + 2.0
    
    # Truncate end times that exceed max_duration
    if max_duration is not None:
        for seg in segments:
            if seg["end"] > max_duration:
                seg["end"] = max_duration

    return segments

def write_rttm(segments, output_path, file_id="audio"):
    """Writes segments to RTTM format."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for seg in segments:
            duration = seg["end"] - seg["start"]
            # RTTM fields: SPEAKER file_id channel_id onset duration orthography speaker_type speaker_id confidence <NA>
            # channel_id is usually 1
            f.write(f"SPEAKER {file_id} 1 {seg['start']:.3f} {duration:.3f} <NA> <NA> {seg['speaker']} <NA> <NA>\n")

def write_json(segments, output_path):
    """Writes segments to JSON format."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(segments, f, indent=2)

import librosa

def preprocess_audio(audio_path, output_path, end_time, target_sr=16000):
    """
    Trims, resamples, converts to mono, normalizes, and saves as 16-bit PCM.
    """
    # Use librosa to load (supports m4a via ffmpeg)
    # sr=None to preserve original first, or we can just load at target_sr directly
    # Loading at target_sr directly is efficient
    data, samplerate = librosa.load(audio_path, sr=target_sr, mono=True)
    
    # 1. Trim
    frames_to_keep = int(end_time * samplerate)
    if frames_to_keep < len(data):
        data = data[:frames_to_keep]
    
    # 2. Convert to Mono (librosa.load already did this if mono=True)
    # if len(data.shape) > 1 and data.shape[1] > 1:
    #     data = np.mean(data, axis=1)
    
    # 3. Resample (librosa.load already did this)
    # if samplerate != target_sr:
    #     num_samples = int(len(data) * target_sr / samplerate)
    #     data = scipy.signal.resample(data, num_samples)
    #     samplerate = target_sr
        
    # 4. Normalize (Peak normalization to 0.95)
    max_val = np.max(np.abs(data))
    if max_val > 0:
        data = data / max_val * 0.95
        
    # 5. Convert to 16-bit PCM
    # Ensure data is within [-1, 1] before scaling
    data = np.clip(data, -1.0, 1.0)
    data_int16 = (data * 32767).astype(np.int16)
    
    # Save
    sf.write(output_path, data_int16, samplerate, subtype='PCM_16')
    print("Processed audio saved.")
    print(f"  - Duration: {len(data)/samplerate:.2f}s")
    print(f"  - Sample Rate: {samplerate} Hz")
    print(f"  - Channels: 1 (Mono)")
    print(f"  - Format: PCM_16")

def process_file(transcript_path, audio_path, output_dir, max_duration=None):
    """
    Processes a single transcript and audio file pair.
    
    Args:
        transcript_path: Path to the gold transcript file.
        audio_path: Path to the original audio file.
        output_dir: Base directory for outputs.
        max_duration: Maximum duration in seconds (default: 10 minutes).
    """
    if max_duration is None:
        max_duration = MAX_DURATION_SECONDS
    
    # Get parent directory name (e.g., patient ID)
    parent_dir_name = os.path.basename(os.path.dirname(audio_path))
    
    # Define subdirectories with parent dir
    gold_dir = os.path.join(output_dir, "gold_transcripts", parent_dir_name)
    audio_dir = os.path.join(output_dir, "audio_trim", parent_dir_name)
    whisper_dir = os.path.join(output_dir, "whisper_transcript", parent_dir_name)
    
    os.makedirs(gold_dir, exist_ok=True)
    os.makedirs(audio_dir, exist_ok=True)
    os.makedirs(whisper_dir, exist_ok=True)
    
    print("Parsing transcript...")
    print(f"  Max duration: {max_duration:.1f}s ({max_duration/60:.1f} minutes)")
    segments = parse_transcript(transcript_path, max_duration=max_duration)
    
    if not segments:
        print(f"No segments found within the first {max_duration/60:.1f} minutes!")
        return

    # Determine cut-off time (end of last segment + buffer, capped at max_duration)
    last_end_time = segments[-1]["end"]
    buffer = 1.0  # 1 second buffer
    cut_off_time = min(last_end_time + buffer, max_duration)
    
    print(f"  Found {len(segments)} segments, cut-off at {cut_off_time:.2f}s")
    
    # File ID for RTTM (use filename without extension)
    file_id = os.path.splitext(os.path.basename(audio_path))[0]
    
    # Write outputs
    rttm_path = os.path.join(gold_dir, "gold.rttm")
    json_path = os.path.join(gold_dir, "gold.json")
    trimmed_audio_path = os.path.join(audio_dir, f"{file_id}_trimmed.wav")
    
    print("Writing RTTM...")
    write_rttm(segments, rttm_path, file_id=f"{file_id}_trimmed")  # Use trimmed ID for consistency
    
    print("Writing JSON...")
    write_json(segments, json_path)
    
    print(f"Processing audio (trim to {cut_off_time:.2f}s, 16kHz, Mono, PCM16)...")
    preprocess_audio(audio_path, trimmed_audio_path, cut_off_time)
    print("Finished processing.")

def main():
    parser = argparse.ArgumentParser(description="Prepare comparison data from gold transcript.")
    parser.add_argument("transcript_path", help="Path to the gold transcript text file or directory.")
    parser.add_argument("audio_path", help="Path to the original audio file or directory.")
    parser.add_argument("output_dir", nargs='?', default="data", help="Base directory to save outputs (default: data).")
    parser.add_argument("--max-duration", type=float, default=MAX_DURATION_SECONDS,
                        help=f"Maximum duration in seconds (default: {MAX_DURATION_SECONDS}s = 10 minutes). "
                             "Only segments within this duration are extracted.")
    
    args = parser.parse_args()
    
    print(f"=== Prepare Comparison Data ===")
    print(f"Max duration: {args.max_duration:.1f}s ({args.max_duration/60:.1f} minutes)")
    print()
    
    if os.path.isdir(args.transcript_path):
        # Batch mode
        if not os.path.isdir(args.audio_path):
            print("Error: If transcript_path is a directory, audio_path must also be a directory.")
            return
            
        transcript_root = Path(args.transcript_path)
        audio_root = Path(args.audio_path)
        
        # Find all .txt files in transcript directory
        transcript_files = list(transcript_root.rglob("*.txt"))
        print(f"Found {len(transcript_files)} transcript files.")
        
        for index, trans_file in enumerate(transcript_files, 1):
            # Try to find corresponding audio file
            # Strategy: Look for audio file with same stem in audio_root (recursively or matching structure)
            # Simple strategy: Search for filename stem in audio_root
            stem = trans_file.stem
            # Remove potential suffix variations if needed, but for now assume exact stem match or similar
            
            # Find audio files with same stem (wav or m4a)
            audio_matches = list(audio_root.rglob(f"{stem}.wav")) + list(audio_root.rglob(f"{stem}.m4a"))
            
            if not audio_matches:
                print(f"Warning: No matching audio for transcript {index}")
                continue
            
            # Use the first match (or handle duplicates if necessary)
            audio_file = audio_matches[0]
            
            print(f"\nProcessing pair {index}")
            try:
                process_file(str(trans_file), str(audio_file), args.output_dir, 
                            max_duration=args.max_duration)
            except Exception as e:
                print(f"Error processing pair {index}: {type(e).__name__}")
                
    else:
        # Single file mode
        process_file(args.transcript_path, args.audio_path, args.output_dir, 
                    max_duration=args.max_duration)

    print("Done.")

if __name__ == "__main__":
    main()
