"""Measure cold-start time and VRAM for either stage on the AMI fixture."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version

import pynvml as nv


def measure(command):
    nv.nvmlInit()
    gpu = nv.nvmlDeviceGetHandleByIndex(0)
    baseline = peak = nv.nvmlDeviceGetMemoryInfo(gpu).used
    process_peak = 0
    env = dict(os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES=nv.nvmlDeviceGetUUID(gpu))
    env.pop("HF_TOKEN", None)
    with tempfile.TemporaryDirectory() as empty_cache:
        env.update(HF_HOME=empty_cache, PYANNOTE_CACHE=empty_cache, TORCH_HOME=empty_cache)
        start = time.monotonic()
        with subprocess.Popen(command, env=env) as child:
            while child.poll() is None:
                peak = max(peak, nv.nvmlDeviceGetMemoryInfo(gpu).used)
                for proc in nv.nvmlDeviceGetComputeRunningProcesses(gpu):
                    if proc.pid == child.pid and proc.usedGpuMemory is not None:
                        process_peak = max(process_peak, proc.usedGpuMemory)
                time.sleep(0.02)
        elapsed = time.monotonic() - start
        report = {
            "gpu": nv.nvmlDeviceGetName(gpu), "real_time_factor": round(elapsed / 600, 4),
            "exit_code": child.returncode, "wall_seconds": round(elapsed, 2),
            "baseline_mib": round(baseline / 2**20), "device_peak_mib": round(peak / 2**20),
            "process_peak_mib": round(process_peak / 2**20) if process_peak else None,
        }
        if child.returncode:
            print(json.dumps(report, indent=2))
            raise SystemExit("Stage failed; peak is incomplete")
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--model-dir", type=Path)
    stage.add_argument("--diarize", action="store_true")
    parser.add_argument("--compute-type", choices=["int8_float16", "float16"], default="int8_float16")
    args = parser.parse_args()
    source = Path("data/ami-example/audio/EN2002b")
    if not (source / "EN2002b.wav").is_file():
        parser.error("Run scripts/prepare_ami.py first")
    if args.diarize:
        from score_turns import score

        with tempfile.TemporaryDirectory() as out:
            turns = Path(out) / "turns.json"
            report = measure([sys.executable, "-m", "experiments.ami.score_turns", str(turns)])
            report.update(pyannote_audio=version("pyannote.audio"), **score(turns))
            print(json.dumps(report, indent=2))
        return
    if not (args.model_dir / "model.bin").is_file():
        parser.error("Supply the directory containing the CTranslate2 model.bin")
    with tempfile.TemporaryDirectory(dir=source.parents[1]) as out:
        report = measure([
            sys.executable, "-m", "dialog_deid.cli.main", "asr", "faster-whisper",
            "-i", str(source), "-o", out, "--model-dir", str(args.model_dir),
            "--compute-type", args.compute_type,
        ])
        report.update(compute_type=args.compute_type, faster_whisper=version("faster-whisper"),
                      ctranslate2=version("ctranslate2"))
        transcript = json.loads((Path(out) / "EN2002b/EN2002b.json").read_text())
        words = [w for s in transcript["segments"] for w in s["words"]]
        report.update(audio_seconds=transcript["duration"], words=len(words),
                      last_word_end=words[-1]["end"] if words else None)
        print(json.dumps(report, indent=2))
        if transcript["duration"] != 600 or not words or words[-1]["end"] < 570:
            raise SystemExit("Unexpected duration or missing speech near the end; check transcript")


if __name__ == "__main__":
    main()
