"""Validated, local-only recipes shared by the installer and runner."""
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator

from dialog_deid.utils.resources import RESOURCE_ROOT
from .config import RoleMappingConfig


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class Transcription(Settings):
    model: Path = Path("data/ami-example/large-v3")
    device: Literal["cpu", "cuda"] = "cpu"
    compute_type: Literal["int8", "int8_float16", "float16", "float32"] = "int8"


class Whisper(Transcription):
    processor: Literal["faster-whisper"]


class WhisperX(Transcription):
    processor: Literal["whisperx"]
    batch_size: PositiveInt = 2


class Diarize(Settings):
    processor: Literal["pyannote"]
    model: Path = Path("data/ami-example/pyannote/config.yaml")
    device: Literal["cpu", "cuda"] = "cpu"
    speakers: PositiveInt = 2
    batch_size: PositiveInt = 2


class Redact(Settings):
    processor: Literal["presidio"]
    device: Literal["cpu"] = "cpu"
    model: Literal["en_core_web_lg"] = "en_core_web_lg"
    required: Literal[True] = True


class RoleMapping(Settings):
    processor: Literal["role-mapping"]
    device: Literal["cpu", "cuda"] = "cpu"
    model: Path = Path("data/models/role-mapping")
    roles: tuple[str, ...] = Field(default=("S1", "S2"), min_length=2)

    @field_validator("roles")
    @classmethod
    def validate_roles(cls, roles: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(RoleMappingConfig.validate_roles(list(roles)))


class Features(Settings):
    processor: Literal["stanza"]
    device: Literal["cpu"] = "cpu"
    model: Path = Path("data/ami-example/stanza")
    language: Literal["en"] = "en"
    speakers: tuple[str, ...] = ()


Stage = Annotated[
    Whisper | WhisperX | Diarize | Redact | RoleMapping | Features, Field(discriminator="processor")
]
BACKENDS = ("faster-whisper", "whisperx", "pyannote", "presidio", "role-mapping", "stanza")


class Execution(Settings):
    mode: Literal["isolated"] = "isolated"
    workers: Literal[1] = 1
    offline: Literal[True] = True
    threads: PositiveInt = 4
    timeout_seconds: PositiveInt = 3600


class Recipe(Settings):
    name: str = "custom"
    execution: Execution = Execution()
    stages: tuple[Stage, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_order(self):
        names = [stage.processor for stage in self.stages]
        if names != [key for key in BACKENDS if key in names]:
            raise ValueError("Duplicate or out-of-order processing stages")
        if sum(isinstance(stage, Transcription) for stage in self.stages) > 1:
            raise ValueError("Choose only one transcription backend")
        if {"role-mapping", "stanza"}.intersection(names) and "presidio" not in names:
            raise ValueError("Role mapping and features require successful Presidio redaction")
        return self

    @classmethod
    def load(cls, path: str | Path):
        if str(path) in ("default", "offline", "transcription"):
            path = RESOURCE_ROOT / "pipelines" / f"{path}.yaml"
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
