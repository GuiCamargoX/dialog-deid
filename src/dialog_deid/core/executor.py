"""One process per stage. Only the requested backend sees the input."""
import json
import os
from pathlib import Path
import subprocess

from dialog_deid.core.types import Transcript
from .recipe import Diarize, Execution, Redact, RoleMapping, Stage, Transcription


class StageError(RuntimeError):
    """A worker failed. Never include its output or input in this exception."""


def environment(name: str) -> Path:
    return Path(os.getenv("DIALOG_DEID_ENVS", "data/environments")).resolve() / name


def check_transformation(stage: Redact | RoleMapping, source: Transcript, result: Transcript) -> None:
    """Reject partial results or leaked ASR tokens and metadata at the privacy boundary."""
    if set(result.to_dict()) != {"segments"}:
        raise ValueError
    for before, after in zip(source.segments, result.segments, strict=True):
        if set(after.model_dump(exclude_none=True)) - {"start", "end", "speaker", "text"}:
            raise ValueError
        if (before.start, before.end) != (after.start, after.end):
            raise ValueError
        if isinstance(stage, RoleMapping):
            if before.text != after.text or after.speaker not in stage.roles:
                raise ValueError
        elif before.speaker != after.speaker:
            raise ValueError


def execute(stage: Stage, execution: Execution, audio: Path | None, transcript: Transcript | None):
    name = stage.processor
    root = environment(name)
    python = root / "bin/python"
    if not python.is_file():
        raise StageError(f"Missing environment: run dialog-deid install {name}")
    env = {
        "PATH": f"{root}/bin:{os.defpath}",
        "HOME": str(Path.home()),
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES", "0") if stage.device == "cuda" else "",
        "OMP_NUM_THREADS": str(execution.threads),
        "MKL_NUM_THREADS": str(execution.threads),
        "OPENBLAS_NUM_THREADS": "1",
    }
    if isinstance(stage, Transcription) and stage.device == "cuda":
        libs = root / "lib/python3.11/site-packages/nvidia"
        env["LD_LIBRARY_PATH"] = os.pathsep.join(str(libs / k / "lib") for k in ("cublas", "cudnn"))
    if isinstance(stage, Redact) and transcript is not None:
        transcript = transcript.for_redaction()
    request = {
        "stage": stage.model_dump(mode="json"),
        "audio": str(audio) if audio and isinstance(stage, (Transcription, Diarize)) else None,
        "transcript": transcript.to_dict() if transcript is not None else None,
    }
    # A fresh network namespace is mandatory; never retry with networking enabled.
    command = ["unshare", "-Urn", str(python), "-IB", str(Path(__file__).with_name("worker.py"))]
    try:
        result = subprocess.run(
            command, env=env, input=json.dumps(request).encode(), timeout=execution.timeout_seconds,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
        )
        response = json.loads(result.stdout)
        if response["processor"] != name:
            raise ValueError
        payload = response["result"]
        if name == "stanza":
            if not isinstance(payload, dict):
                raise ValueError
            return payload
        if not isinstance(payload["segments"], list):
            raise ValueError
        output = Transcript.model_validate(payload)
        if isinstance(stage, (Redact, RoleMapping)):
            if transcript is None:
                raise ValueError
            check_transformation(stage, transcript, output)
        return output
    except subprocess.TimeoutExpired:
        raise StageError(f"{name} timed out") from None
    except (OSError, subprocess.CalledProcessError, KeyError, TypeError, ValueError):
        raise StageError(f"{name} failed; check isolation, installed dependencies and local models") from None
