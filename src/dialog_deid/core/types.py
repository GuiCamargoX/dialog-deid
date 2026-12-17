"""
Pydantic data models for dialog-deid.

Provides structured types for transcripts, segments, PII entities, and annotations.
"""

import re
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, ConfigDict, Field
from pathlib import Path


# =============================================================================
# Transcript Types
# =============================================================================

class Word(BaseModel):
    """A single word with timing information."""
    word: str
    start: Optional[float] = None
    end: Optional[float] = None
    score: Optional[float] = None
    speaker: Optional[str] = None


class Segment(BaseModel):
    """A transcript segment with timing and speaker information."""
    start: float = Field(description="Start time in seconds")
    end: float = Field(description="End time in seconds")
    text: str = Field(description="Transcribed text")
    speaker: Optional[str] = Field(default=None, description="Speaker ID (e.g., SPEAKER_00, S1)")
    words: Optional[List[Word]] = Field(default=None, description="Word-level timestamps")
    
    model_config = ConfigDict(extra="allow")  # Preserve backend-specific fields.


class Transcript(BaseModel):
    """A complete transcript with metadata."""
    segments: List[Segment] = Field(default_factory=list)
    language: Optional[str] = None
    duration: Optional[float] = None
    model: Optional[str] = None  # ASR model used
    role_mapping: Optional[Dict[str, str]] = None
    
    # Source metadata
    audio_path: Optional[str] = None
    session_id: Optional[str] = None
    
    model_config = ConfigDict(extra="allow")

    def for_redaction(self) -> "Transcript":
        """Keep only timed text and anonymous speaker labels, before PII detection."""
        speakers = {s.speaker for s in self.segments if s.speaker}
        aliases = {}
        index = 0
        segments = []
        for s in self.segments:
            speaker = s.speaker
            if speaker and not re.fullmatch(r"[A-Z]|S[0-9]{1,3}|SPEAKER_[0-9]{1,3}|UNKNOWN", speaker):
                if speaker not in aliases:
                    while f"SPEAKER_{index:02d}" in speakers:
                        index += 1
                    aliases[speaker] = f"SPEAKER_{index:02d}"
                    index += 1
                speaker = aliases[speaker]
            segments.append(Segment(start=s.start, end=s.end, speaker=speaker, text=s.text))
        return Transcript(segments=segments)
    
    @property
    def full_text(self) -> str:
        """Concatenate all segment texts."""
        return " ".join(seg.text.strip() for seg in self.segments)
    
    @classmethod
    def from_whisperx(cls, data: Dict[str, Any], **kwargs) -> "Transcript":
        """Create Transcript from WhisperX output format."""
        segments = []
        raw_segments = data.get("segments", [])
        
        for seg in raw_segments:
            words = None
            if "words" in seg:
                words = [Word(**w) for w in seg["words"]]
            
            segments.append(Segment(
                start=seg.get("start", 0),
                end=seg.get("end", 0),
                text=seg.get("text", ""),
                speaker=seg.get("speaker"),
                words=words,
            ))
        
        return cls(
            segments=segments,
            language=data.get("language"),
            role_mapping=data.get("role_mapping"),
            **kwargs
        )
    
    @classmethod
    def from_json_file(cls, path: Path) -> "Transcript":
        """Load transcript from JSON file."""
        import json
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Handle different formats
        if isinstance(data, list):
            # List of segments
            segments = [Segment(**seg) for seg in data]
            return cls(segments=segments)
        elif isinstance(data, dict):
            if "segments" in data:
                return cls.from_whisperx(data)
            else:
                # Single segment or other format
                return cls(segments=[Segment(**data)])
        
        raise ValueError("Unknown transcript format")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return self.model_dump(exclude_none=True)
    
    def save(self, path: Path) -> None:
        """Save transcript to JSON file."""
        import json
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


# =============================================================================
# PII Types
# =============================================================================

PIICategory = Literal["NAME", "DATE", "CONTACT", "LOCATION", "ID", "ORG", "AGE", "OTHER"]


class Entity(BaseModel):
    """A single PII entity detected in text."""
    start_char: int = Field(description="Starting character offset (0-indexed)")
    end_char: int = Field(description="Ending character offset (exclusive)")
    span_text: str = Field(description="The exact text span")
    category: PIICategory = Field(description="PII category")
    source: Optional[str] = Field(default=None, description="Detection source (gemini, presidio, aws)")
    score: Optional[float] = Field(default=None, description="Confidence score")
    note: Optional[str] = Field(default=None, description="Optional note")


class PIIAnnotation(BaseModel):
    """PII annotations for a single segment."""
    segment_index: int = Field(description="Index of the segment in transcript")
    text: str = Field(description="Original segment text")
    speaker: Optional[str] = None
    start: Optional[float] = None
    end: Optional[float] = None
    
    # Entities from different sources
    gemini_entities: List[Entity] = Field(default_factory=list)
    presidio_entities: List[Entity] = Field(default_factory=list)
    aws_entities: List[Entity] = Field(default_factory=list)
    gold_entities: List[Entity] = Field(default_factory=list, description="Merged entities")


class PIIOutput(BaseModel):
    """Structured output containing detected PII entities."""
    entities: List[Entity] = Field(default_factory=list)


# =============================================================================
# Processing Results
# =============================================================================

class ProcessingResult(BaseModel):
    """Result from a processor."""
    success: bool = True
    input_path: Optional[str] = None
    output_path: Optional[str] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
