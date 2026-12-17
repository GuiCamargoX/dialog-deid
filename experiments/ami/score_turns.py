"""Measure raw pyannote turns in the GPU worker and score separately on CPU."""
import json
import sys
from pathlib import Path

DATA = Path("data/ami-example")


def score(path):
    from pyannote.core import Annotation, Segment, Timeline
    from pyannote.database.util import load_rttm
    from pyannote.metrics.diarization import DiarizationErrorRate

    ref = load_rttm(DATA / "reference/EN2002b/gold.rttm")["EN2002b"]
    hyp = Annotation(uri="EN2002b")
    for i, (start, end, speaker) in enumerate(json.loads(path.read_text())):
        hyp[Segment(start, end), i] = speaker
    if len(hyp.labels()) != 4:
        raise ValueError(f"Expected four speakers, got {len(hyp.labels())}")
    metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)
    der = metric(ref, hyp, uem=Timeline([Segment(0, 600)]))
    return {
        "speakers": len(hyp.labels()), "der_percent": round(100 * der, 2),
        **{key: round(100 * metric[key] / metric["total"], 2)
           for key in ("missed detection", "false alarm", "confusion")},
    }


if __name__ == "__main__":
    import torch
    from dialog_deid.core.config import DiarizationConfig
    from dialog_deid.processors.diarization.pyannote import PyAnnoteDiarizer

    if not torch.cuda.is_available():
        raise SystemExit("This GPU benchmark requires CUDA-enabled PyTorch")
    config = DiarizationConfig(
        pipeline_path=DATA / "pyannote/config.yaml", min_speakers=4, max_speakers=4
    )
    turns = PyAnnoteDiarizer(config).diarize(DATA / "audio/EN2002b/EN2002b.wav")
    Path(sys.argv[1]).write_text(json.dumps([(t.start, t.end, t.speaker) for t in turns]))
