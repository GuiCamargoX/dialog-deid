"""
Configuration management using Pydantic.

Provides validated configuration classes and utilities for loading from YAML.
"""

from typing import Optional, Dict, Any, List, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None



# =============================================================================
# ASR Configuration
# =============================================================================

class ASRConfig(BaseModel):
    """ASR processing configuration."""
    model: Literal["whisperx", "azure", "chirp", "long", "faster_whisper", "faster-whisper"] = "whisperx"
    model_size: str = "large-v2"
    device: str = "cuda"
    compute_type: str = "float16"
    batch_size: int = 16
    language: Optional[str] = "en"
    
    # Azure-specific
    azure_key: Optional[str] = None
    azure_region: Optional[str] = None
    
    # Google-specific
    google_project_id: Optional[str] = None
    google_location: Optional[str] = "us-central1"


class DiarizationConfig(BaseModel):
    """Diarization configuration."""
    pipeline_path: Optional[Path] = None
    min_speakers: int = 2
    max_speakers: int = 2
    num_speakers: Optional[int] = None
    hf_token: Optional[str] = None
    device: str = "cuda"
    batch_size: int = 32


class RoleMappingConfig(BaseModel):
    """Role mapping configuration."""
    model: str = "google/gemma-3-1b-it"
    device: str = "cpu"
    max_new_tokens: int = 512
    roles: List[str] = Field(default_factory=lambda: ["S1", "S2"], min_length=2)

    @field_validator("roles")
    @classmethod
    def validate_roles(cls, roles: List[str]) -> List[str]:
        labels = [role.strip() for role in roles]
        if not all(labels) or len({label.casefold() for label in labels}) != len(labels):
            raise ValueError("Role labels must be non-empty and distinct")
        return labels


class PIIConfig(BaseModel):
    """PII extraction configuration."""
    methods: List[Literal["gemini", "presidio", "aws"]] = ["gemini", "presidio"]
    gemini_model: str = "gemini-2.0-flash"
    
    # AWS-specific
    aws_region: Optional[str] = None


# =============================================================================
# Pipeline Configuration
# =============================================================================

class PipelineConfig(BaseModel):
    """Full pipeline configuration."""
    project_name: str = "dialog-deid"
    seed: int = 42
    device: str = "cuda"
    
    asr: ASRConfig = Field(default_factory=ASRConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    role_mapping: RoleMappingConfig = Field(default_factory=RoleMappingConfig)
    pii: PIIConfig = Field(default_factory=PIIConfig)
    
    model_config = ConfigDict(extra="allow")


# =============================================================================
# Configuration Loading
# =============================================================================

def load_config(config_path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> PipelineConfig:
    """
    Load configuration from YAML file with optional overrides.
    
    Args:
        config_path: Path to YAML config file. If None, uses defaults.
        overrides: Dictionary of values to override.
    
    Returns:
        Validated PipelineConfig object.
    """
    config_dict = {}
    
    if config_path:
        if yaml is None:
            raise ImportError("PyYAML is required to load config files. Install with: pip install pyyaml")
        path = Path(config_path)
        if path.exists():
            with open(path, 'r') as f:
                config_dict = yaml.safe_load(f) or {}
    
    if overrides:
        # Deep merge overrides
        _deep_merge(config_dict, overrides)
    
    return PipelineConfig(**config_dict)


def _deep_merge(base: Dict, override: Dict) -> None:
    """Deep merge override dict into base dict (in-place)."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def save_config(config: PipelineConfig, path: str) -> None:
    """Save configuration to YAML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        yaml.safe_dump(config.model_dump(mode="json"), f, sort_keys=False)
