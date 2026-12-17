"""Shared paths and CPU settings for scripts run directly from the repository."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
DATA = ROOT / "data/ami-example"
SAMPLE = DATA / "clips/EN2002b.wav"
SAMPLE_TEXT = "My name is Jane Smith. I like reading."


def recordings():
    parser = argparse.ArgumentParser(description="Process one or more English WAV files on CPU.")
    parser.add_argument("audio", nargs="*", type=Path, default=[SAMPLE], help="Default: public AMI clip")
    paths = parser.parse_args().audio
    if len({p.stem for p in paths}) != len(paths):
        parser.error("Use distinct filenames so each recording has its own output.")
    for path in paths:
        if not path.is_file():
            parser.error("Missing audio file. For AMI samples, run python examples/setup.py")
    return paths


def diarization_config():
    from dialog_deid.core.config import DiarizationConfig

    return DiarizationConfig(
        pipeline_path=DATA / "pyannote/config.yaml",
        device="cpu", min_speakers=1, max_speakers=4,
    )
