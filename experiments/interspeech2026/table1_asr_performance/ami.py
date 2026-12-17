"""Table 1: score public AMI meeting windows."""
import argparse
import os
import sys
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import soundfile as sf
from jiwer import wer
from scipy.optimize import linear_sum_assignment
from dotenv import load_dotenv
from metrics import bootstrap_ci, compute_swer_and_qtp, normalize_for_wer

load_dotenv()

# Add project root to path for processor imports
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


# -------------------------
# CONFIG (paper protocol)
# -------------------------
DATASET_NAME = "edinburghcstr/ami"
SPLIT = "test"
TIME_START = 300.0
TIME_END = 900.0

DEFAULT_N_IHM_MEETINGS = 16  # AMI test split has 16 meetings
DEFAULT_N_SDM_MEETINGS = 5   # anchor subset

# Diarization (fixed, per paper)
PYANNOTE_MODEL = "pyannote/speaker-diarization-3.1"


# -------------------------
# ASR Processor Factory
# -------------------------
def get_asr_processor(asr_type, model=None, device="cpu"):
    if asr_type == "whisperx":
        from dialog_deid.processors.asr import WhisperXProcessor
        return WhisperXProcessor(model_size=model or "large-v2", device=device,
                                 compute_type="int8" if device == "cpu" else "float16", language="en")
    elif asr_type == "azure":
        from dialog_deid.processors.asr import AzureProcessor
        return AzureProcessor(language="en-US")

    elif asr_type == "aws":
        from dialog_deid.processors.asr import AWSTranscribeProcessor
        return AWSTranscribeProcessor(language="en-US")

    elif asr_type == "long":
        from dialog_deid.processors.asr import ChirpProcessor
        return ChirpProcessor(model_id="long", language_code="en-US")
    raise ValueError(asr_type)

# -------------------------
# Data structures
# -------------------------
@dataclass
class AmiSeg:
    meeting_id: str
    speaker_id: str
    begin_time: float
    end_time: float
    text: str
    audio_array: np.ndarray
    sr: int

@dataclass
class AsrSeg:
    start: float
    end: float
    text: str


# -------------------------
# Load meeting IDs + segments
# -------------------------
def get_first_meeting_ids(config: str, n: int, allow_fewer: bool = False) -> List[str]:
    from datasets import load_dataset
    ds = load_dataset(DATASET_NAME, config, split=SPLIT, streaming=True)
    seen = []
    seen_set = set()
    for ex in ds.select_columns(["meeting_id"]):
        mid = ex.get("meeting_id")
        if mid and mid not in seen_set:
            seen.append(mid)
            seen_set.add(mid)
        if len(seen) >= n:
            break
    if len(seen) < n and not allow_fewer:
        raise RuntimeError(f"Only found {len(seen)} meeting_ids for config={config} split={SPLIT}")
    return seen

def load_meeting_segments(config: str, meeting_id: str) -> List[AmiSeg]:
    from datasets import load_dataset
    ds = load_dataset(DATASET_NAME, config, split=SPLIT, streaming=True)
    out: List[AmiSeg] = []
    for ex in ds:
        if ex.get("meeting_id") != meeting_id:
            continue
        bt = float(ex["begin_time"])
        et = float(ex["end_time"])
        if et < TIME_START or bt > TIME_END:
            continue

        audio = ex["audio"]
        arr = np.asarray(audio["array"], dtype=np.float32)
        sr = int(audio["sampling_rate"])
        out.append(
            AmiSeg(
                meeting_id=meeting_id,
                speaker_id=ex["speaker_id"],
                begin_time=bt,
                end_time=et,
                text=ex["text"],
                audio_array=arr,
                sr=sr,
            )
        )
    out.sort(key=lambda s: (s.begin_time, s.end_time, s.speaker_id))
    if not out:
        raise RuntimeError(f"No segments found for meeting={meeting_id}, config={config}")
    return out


# -------------------------
# Build reference streams & meeting WAV
# -------------------------
def build_ref_streams(segs: List[AmiSeg]) -> Dict[str, Tuple[str, List[Tuple[float, float]]]]:
    """
    Build per-speaker reference text + time intervals.
    IMPORTANT: times are converted to window-relative [0, TIME_END-TIME_START]
    to match the mixture WAV and pyannote diarization output.
    """
    per_spk: Dict[str, Tuple[List[str], List[Tuple[float, float]]]] = {}
    for s in segs:
        per_spk.setdefault(s.speaker_id, ([], []))
        per_spk[s.speaker_id][0].append(s.text)

        # Clamp to [TIME_START, TIME_END] then shift so TIME_START -> 0
        st = max(float(s.begin_time), TIME_START)
        et = min(float(s.end_time), TIME_END)
        if et > st:
            per_spk[s.speaker_id][1].append((st - TIME_START, et - TIME_START))

    return {spk: (" ".join(texts), times) for spk, (texts, times) in per_spk.items()}

def build_meeting_wav_mixture(segs: List[AmiSeg], out_wav: str) -> Tuple[str, int]:
    sr = segs[0].sr
    if any(s.sr != sr for s in segs):
        raise RuntimeError("Sampling-rate mismatch; resampling needed.")

    duration = TIME_END - TIME_START
    n_samples = int(math.ceil(duration * sr))
    buf = np.zeros(n_samples, dtype=np.float32)

    for s in segs:
        start_t = max(s.begin_time, TIME_START) - TIME_START
        start_idx = int(round(start_t * sr))

        end_t = min(s.end_time, TIME_END)
        seg_dur = max(0.0, end_t - max(s.begin_time, TIME_START))
        seg_len = int(round(seg_dur * sr))
        if seg_len <= 0:
            continue

        end_idx = min(n_samples, start_idx + seg_len)
        offset = max(0, round((TIME_START - s.begin_time) * sr))
        copy_len = min(end_idx - start_idx, len(s.audio_array) - offset)
        if copy_len <= 0:
            continue

        buf[start_idx:start_idx + copy_len] += s.audio_array[offset:offset + copy_len]

    peak = float(np.max(np.abs(buf))) if buf.size else 0.0
    if peak > 1.0:
        buf = buf / peak * 0.95

    sf.write(out_wav, buf, sr, subtype="PCM_16")
    return out_wav, sr


# -------------------------
# ASR (using processor interface)
# -------------------------
def asr_segments_from_processor(processor: Any, wav_path: str) -> List[AsrSeg]:
    """Run ASR using processor interface and return segments."""
    transcript = processor.transcribe(Path(wav_path))
    out = []
    for seg in transcript.segments:
        out.append(AsrSeg(
            start=float(seg.start),
            end=float(seg.end),
            text=str(seg.text).strip()
        ))
    return out


# -------------------------
# Diarization (pyannote)
# -------------------------
def diarize_turns(pipeline: Any, wav_path: str) -> List[Tuple[float, float, str]]:
    diar_output = pipeline(wav_path)
    # pyannote 4.x returns DiarizeOutput with .speaker_diarization attribute
    if hasattr(diar_output, 'speaker_diarization'):
        annotation = diar_output.speaker_diarization
    elif hasattr(diar_output, 'annotation'):
        annotation = diar_output.annotation
    else:
        annotation = diar_output
    turns = [(float(turn.start), float(turn.end), str(label)) for turn, _, label in annotation.itertracks(yield_label=True)]
    turns.sort(key=lambda x: (x[0], x[1], x[2]))
    return turns


# -------------------------
# Assign ASR segments to diar speakers
# -------------------------
def assign_asr_to_diar_speakers(
    asr_segs: List[AsrSeg],
    diar_turns: List[Tuple[float, float, str]],
) -> Tuple[Dict[str, str], Dict[str, List[Tuple[float, float]]]]:
    hyp_times: Dict[str, List[Tuple[float, float]]] = {}
    for st, et, lab in diar_turns:
        hyp_times.setdefault(lab, []).append((st, et))

    per_lab: Dict[str, List[Tuple[float, str]]] = {}
    for a in asr_segs:
        best_lab = None
        best_ov = -1.0
        for st, et, lab in diar_turns:
            ov = max(0.0, min(a.end, et) - max(a.start, st))
            if ov > best_ov:
                best_ov = ov
                best_lab = lab
        if best_lab is None:
            continue
        per_lab.setdefault(best_lab, []).append((a.start, a.text))

    hyp_text = {lab: " ".join(txt for _, txt in sorted(items, key=lambda x: x[0])) for lab, items in per_lab.items()}
    return hyp_text, hyp_times


# -------------------------
# Hungarian mapping
# -------------------------
def overlap_sum(A: List[Tuple[float, float]], B: List[Tuple[float, float]]) -> float:
    tot = 0.0
    for a_st, a_et in A:
        for b_st, b_et in B:
            tot += max(0.0, min(a_et, b_et) - max(a_st, b_st))
    return tot

def hungarian_map_by_max_overlap(
    ref_streams: Dict[str, Tuple[str, List[Tuple[float, float]]]],
    hyp_text: Dict[str, str],
    hyp_times: Dict[str, List[Tuple[float, float]]],
) -> Dict[str, Optional[str]]:
    ref_ids = sorted(ref_streams.keys())
    hyp_ids = sorted(hyp_times.keys())

    if not ref_ids or not hyp_ids:
        return {r: None for r in ref_ids}

    cost = np.zeros((len(ref_ids), len(hyp_ids)), dtype=np.float64)
    for i, r in enumerate(ref_ids):
        ref_times = ref_streams[r][1]
        for j, h in enumerate(hyp_ids):
            cost[i, j] = -overlap_sum(ref_times, hyp_times.get(h, []))

    row_ind, col_ind = linear_sum_assignment(cost)
    mapping = {r: None for r in ref_ids}
    for i, j in zip(row_ind, col_ind):
        mapping[ref_ids[i]] = hyp_ids[j]
    return mapping


# -------------------------
# Metric computation
# -------------------------
def compute_wer_asr_only(segs: List[AmiSeg], asr_segs: List[AsrSeg]) -> float:
    """Compute WER using time-sorted reference segments."""
    # Sort segments by time to match ASR output order (match v2 logic)
    sorted_segs = sorted(segs, key=lambda s: (s.begin_time, s.end_time, s.speaker_id))
    ref_all = " ".join(s.text for s in sorted_segs)
    hyp_all = " ".join(s.text for s in asr_segs)
    ref_norm = normalize_for_wer(ref_all)
    hyp_norm = normalize_for_wer(hyp_all)
    if not ref_norm:
        return 0.0 if not hyp_norm else 1.0
    return wer(ref_norm, hyp_norm)

def eval_meeting(
    config: str,
    meeting_id: str,
    asr_processor: Any,
    diar_pipeline: Any,
    output_dir: str = ".",
    skip_diar: bool = False,
) -> Dict[str, float]:
    segs = load_meeting_segments(config, meeting_id)
    wav_path = os.path.join(output_dir, f"{meeting_id}_{config}_{int(TIME_START)}_{int(TIME_END)}.wav")
    build_meeting_wav_mixture(segs, wav_path)

    ref_streams = build_ref_streams(segs)
    asr_segs = asr_segments_from_processor(asr_processor, wav_path)

    asr_wer = compute_wer_asr_only(segs, asr_segs)

    if skip_diar:
        return {"WER": asr_wer}

    diar_turns = diarize_turns(diar_pipeline, wav_path)
    hyp_text, hyp_times = assign_asr_to_diar_speakers(asr_segs, diar_turns)
    mapping = hungarian_map_by_max_overlap(ref_streams, hyp_text, hyp_times)
    mean_swer, mean_qtp = compute_swer_and_qtp(ref_streams, hyp_text, mapping)

    return {
        "WER": asr_wer,
        "sWER": mean_swer,
        "QTP_F1spk": mean_qtp,
        "n_ref_spk": float(len(ref_streams)),
        "n_hyp_spk": float(len(hyp_times)),
    }


# -------------------------
# CLI Parser
# -------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ASR on AMI dataset with paper-style metrics (WER, sWER, QTP-F1).",
    )

    parser.add_argument(
        "--asr", "-a",
        type=str,
        default="whisperx",
        choices=["whisperx", "azure", "aws", "long"],
        help="ASR backend to use (default: whisperx)"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="Model name/size (e.g., 'large-v2' for whisperx)"
    )
    parser.add_argument(
        "--condition", "-c",
        type=str,
        default="both",
        choices=["ihm", "sdm", "both"],
        help="Audio condition to evaluate (default: both)"
    )
    parser.add_argument(
        "--n-meetings", "-n",
        type=int,
        default=None,
        help="Number of IHM meetings to evaluate (default: 16 for IHM, 5 for SDM)"
    )
    parser.add_argument(
        "--device", "-d",
        type=str,
        default="cpu",
        choices=["cuda", "cpu"],
        help="Device for local models (default: cpu)"
    )
    parser.add_argument(
        "--skip-diarization",
        action="store_true",
        help="Skip pyannote diarization (report WER only)"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="data/ami_audio_windows",
        help="Output directory for WAV files (default: data/ami_audio_windows)"
    )

    return parser.parse_args()


# -------------------------
# Main
# -------------------------
def main():
    args = parse_args()

    # Determine meeting counts
    n_ihm = args.n_meetings if args.n_meetings else DEFAULT_N_IHM_MEETINGS
    n_sdm = min(args.n_meetings if args.n_meetings else DEFAULT_N_SDM_MEETINGS, n_ihm)

    print("=" * 50)
    print(f"AMI Evaluation - {args.asr.upper()}")
    print("=" * 50)
    print(f"ASR Backend: {args.asr}")
    print(f"Condition: {args.condition}")
    print(f"N meetings: IHM={n_ihm}, SDM={n_sdm}")
    print(f"Diarization: {'disabled' if args.skip_diarization else 'pyannote/speaker-diarization-3.1'}")
    print()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize ASR processor
    print(f"Loading ASR processor: {args.asr}...")
    asr_processor = get_asr_processor(args.asr, model=args.model, device=args.device)

    # Initialize diarization pipeline
    diar_pipeline = None
    if not args.skip_diarization:
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            raise SystemExit("Set HF_TOKEN in .env for pyannote or use --skip-diarization for WER only.")

        from pyannote.audio import Pipeline as PyannotePipeline
        print(f"Loading diarization pipeline: {PYANNOTE_MODEL}...")
        try:
            diar_pipeline = PyannotePipeline.from_pretrained(PYANNOTE_MODEL, use_auth_token=hf_token)
        except TypeError:
            diar_pipeline = PyannotePipeline.from_pretrained(PYANNOTE_MODEL, token=hf_token)

    # Get meeting IDs
    ihm_meetings = get_first_meeting_ids("ihm", n_ihm)
    sdm_all = set() if args.condition == "ihm" else set(get_first_meeting_ids("sdm", 999999, allow_fewer=True))
    sdm_meetings = [m for m in ihm_meetings if m in sdm_all][:n_sdm]

    print(f"\nIHM meetings (n={len(ihm_meetings)}): {ihm_meetings[:5]} ...")
    print(f"SDM anchor subset (n={len(sdm_meetings)}): {sdm_meetings}")

    for condition, meetings in [("ihm", ihm_meetings), ("sdm", sdm_meetings)]:
        if args.condition not in (condition, "both"):
            continue
        if not meetings:
            raise SystemExit(f"No matching meetings for {condition}.")
        rows = []
        for mid in meetings:
            row = eval_meeting(condition, mid, asr_processor, diar_pipeline, args.output_dir, args.skip_diarization)
            rows.append(row)
            print(f"{condition} {mid}: {row}")
        print(f"AMI-{condition.upper()} (n={len(rows)}, mean and 95% CI)")
        for key in (["WER"] if args.skip_diarization else ["WER", "sWER", "QTP_F1spk"]):
            mean, low, high = bootstrap_ci([row[key] for row in rows])
            fmt = ".3f" if key == "QTP_F1spk" else ".2%"
            print(f"{key}: {mean:{fmt}} [{low:{fmt}}, {high:{fmt}}]")


if __name__ == "__main__":
    main()
