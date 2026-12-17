"""Local role mapping for the isolated worker."""

from pathlib import Path

from dialog_deid.core.config import RoleMappingConfig
from dialog_deid.core.types import Segment, Transcript
from .llm import LLMRoleMapper


def map_roles(stage: dict, transcript: Transcript) -> Transcript:
    """Return only timed text and validated role labels."""
    model = Path(stage["model"]).resolve(strict=True)
    if not model.is_dir():
        raise ValueError("Role mapping requires a local model directory")
    config = RoleMappingConfig(model=str(model), roles=stage["roles"], device=stage["device"])
    if config.device not in ("cpu", "cuda"):
        raise ValueError("Role mapping requires cpu or cuda")

    speakers = {segment.speaker for segment in transcript.segments}
    if any(not speaker or not speaker.strip() for speaker in speakers):
        raise ValueError("Role mapping requires a speaker on every segment")

    mapping = LLMRoleMapper(config=config).map_roles(transcript)
    if set(mapping) != speakers or not set(mapping.values()).issubset(config.roles):
        raise ValueError("Expected an allowed role for every speaker")

    # apply_mapping retains original IDs, word annotations and source metadata.
    return Transcript(
        segments=[
            Segment(start=s.start, end=s.end, text=s.text, speaker=mapping[s.speaker])
            for s in transcript.segments
        ]
    )
