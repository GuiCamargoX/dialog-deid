"""Sequential composition of isolated processing stages."""
from dataclasses import dataclass, field
from pathlib import Path

from dialog_deid.core.types import Transcript
from .executor import StageError, execute
from .recipe import Recipe, Features, Redact, Transcription, Diarize, RoleMapping


@dataclass
class PipelineResult:
    transcript: Transcript = field(repr=False)
    redacted: bool
    features: dict | None = field(default=None, repr=False)


class Pipeline:
    def __init__(self, stages: list[str | dict] | Recipe):
        if isinstance(stages, Recipe):
            self.recipe = stages
        else:
            self.recipe = Recipe.model_validate({
                "stages": [{"processor": s} if isinstance(s, str) else s for s in stages]
            })

    @classmethod
    def from_config(cls, path: str | Path):
        return cls(Recipe.load(path))

    def run(self, audio: str | Path | None = None, *, transcript: Transcript | None = None) -> PipelineResult:
        stages = self.recipe.stages
        if isinstance(stages[0], Transcription):
            if transcript is not None:
                raise ValueError("Transcription requires audio without a transcript")
        elif transcript is None:
            raise ValueError("This pipeline requires a transcript")
        path = Path(audio) if audio is not None else None
        if isinstance(stages[0], (Transcription, Diarize)) and (not path or not path.is_file()):
            raise ValueError("A local audio file is required")

        redacted = False
        features = None
        for stage in stages:
            if isinstance(stage, (Features, RoleMapping)) and not redacted:
                raise StageError("Downstream processing requires successful redaction")
            if isinstance(stage, Features):
                selected = transcript
                if stage.speakers:
                    selected = Transcript(segments=[
                        s for s in transcript.segments if s.speaker in stage.speakers
                    ])
                    if not selected.segments:
                        raise StageError("No matching speakers for feature extraction")
                features = execute(stage, self.recipe.execution, None, selected)
            else:
                transcript = execute(stage, self.recipe.execution, path, transcript)
                if isinstance(stage, Redact):
                    redacted = True
        return PipelineResult(transcript, redacted, features)
