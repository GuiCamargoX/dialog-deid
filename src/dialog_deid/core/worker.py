"""Private one-shot worker; launched with the backend interpreter in isolated mode."""
import importlib.util
import json
import os
from pathlib import Path
import sys


def load_framework():
    # Share just this package, never the orchestrator's entire site-packages.
    source = Path(__file__).resolve().parents[1] / "__init__.py"
    spec = importlib.util.spec_from_file_location("dialog_deid", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)


def process(stage, audio, transcript):
    from dialog_deid.core.types import Transcript
    from dialog_deid import processors

    name = stage["processor"]
    if name == "whisperx":
        from dialog_deid.processors.asr.isolated_whisperx import transcribe

        return transcribe(stage, audio).to_dict()
    if name == "faster-whisper":
        model = processors.FasterWhisperProcessor(
            model_dir=Path(stage["model"]), device=stage["device"], compute_type=stage["compute_type"]
        )
        return model.transcribe(Path(audio)).to_dict()

    dialogue = Transcript.model_validate(transcript)
    if name == "pyannote":
        from dialog_deid.core.config import DiarizationConfig
        import torch

        if stage["device"] == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        config = DiarizationConfig(
            pipeline_path=Path(stage["model"]), device=stage["device"],
            min_speakers=stage["speakers"], max_speakers=stage["speakers"],
            batch_size=stage["batch_size"],
        )
        return processors.PyAnnoteDiarizer(config).process(Path(audio), transcript=dialogue).to_dict()
    if name == "presidio":
        import en_core_web_lg  # Check installation before Presidio can attempt a download.

        detector = processors.PresidioExtractor()
        return processors.Redactor().redact(dialogue, detector).to_dict()
    if name == "role-mapping":
        from dialog_deid.processors.role_mapping.isolated import map_roles

        return map_roles(stage, dialogue).to_dict()
    if name == "stanza":
        return processors.StanzaFeatureExtractor(Path(stage["model"])).extract(dialogue)
    raise ValueError("Unknown backend")


if __name__ == "__main__":
    # Keep Python and native library output out of the JSON channel.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as channel:
        os.dup2(2, 1)
        load_framework()
        request = json.load(sys.stdin)
        result = process(**request)
        json.dump({"processor": request["stage"]["processor"], "result": result}, channel)
