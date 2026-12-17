"""
PII redactor processor.
"""

import json
from pathlib import Path
from typing import List, Dict, Any

from dialog_deid.core.processor import BaseProcessor
from dialog_deid.core.types import Transcript, Segment, Entity
from .base import PIIExtractor


def apply_redaction(text: str, entities: List[Entity]) -> str:
    """
    Apply redaction to text by replacing PII spans with placeholders.
    
    Args:
        text: Original text.
        entities: List of entities to redact.
    
    Returns:
        Redacted text with PII replaced by [CATEGORY] placeholders.
    """
    if not entities:
        return text
    
    # Consume the union of overlapping spans using original text offsets.
    parts = []
    cursor = 0
    for entity in sorted(entities, key=lambda e: (e.start_char, -e.end_char)):
        start, end = entity.start_char, entity.end_char
        if not 0 <= start < end <= len(text):
            raise ValueError("Invalid PII offsets")
        if start >= cursor:
            parts.extend([text[cursor:start], f"[{entity.category}]"])
        cursor = max(cursor, end)
    parts.append(text[cursor:])
    return "".join(parts)


def _annotation_entities(annotation: Dict[str, Any]) -> List[Entity]:
    """Read either nested gold annotations or flat CLI predictions."""
    gold = annotation.get("annotations", {}).get("gold", annotation)
    if not isinstance(gold.get("entities"), list):
        raise ValueError("Expected an explicit list of detected entities")
    return [Entity(**entity) for entity in gold["entities"]]


class Redactor(BaseProcessor[Transcript]):
    """
    Redactor processor for applying PII redactions to transcripts.
    """
    
    def __init__(
        self,
        keep_original: bool = False,
    ):
        """
        Initialize redactor.
        
        Args:
            keep_original: Whether to keep original text in output.
        """
        self.keep_original = keep_original

    def redact(self, transcript: Transcript, extractor: PIIExtractor) -> Transcript:
        """Build a clean transcript without copying raw word tokens or metadata."""
        return Transcript(segments=[
            Segment(
                start=s.start, end=s.end, speaker=s.speaker,
                text=apply_redaction(s.text, extractor.extract(s.text)),
            )
            for s in transcript.for_redaction().segments
        ])
    
    def redact_segments(
        self,
        segments: List[Dict[str, Any]],
        annotations: List[Dict[str, Any]],
    ) -> List[Segment]:
        """
        Redact segments using annotations.
        
        Args:
            segments: List of segment dictionaries.
            annotations: List of annotation dictionaries (from JSONL).
        
        Returns:
            List of redacted Segment objects.
        """
        redacted_segments = []
        
        # Create index mapping for annotations
        annotation_map = {a.get("segment_index", i): a for i, a in enumerate(annotations)}
        if len(annotations) != len(segments) or set(annotation_map) != set(range(len(segments))):
            raise ValueError("Expected one annotation per transcript segment")
        
        for i, seg in enumerate(segments):
            text = seg.get("text", "")
            
            annotation = annotation_map[i]
            if annotation.get("text", text) != text:
                raise ValueError("Annotation does not match transcript text")
            redacted_text = apply_redaction(text, _annotation_entities(annotation))
            
            redacted_segment = Segment(
                start=seg.get("start", 0),
                end=seg.get("end", 0),
                text=redacted_text,
                speaker=seg.get("speaker"),
            )
            redacted_segments.append(redacted_segment)
        
        return Transcript(segments=redacted_segments).for_redaction().segments
    
    def process(
        self,
        input_path: Path,
        annotation_path: Path = None,
        **kwargs,
    ) -> Transcript:
        """
        Process a transcript file with its annotations.
        
        Args:
            input_path: Path to transcript JSON file.
            annotation_path: Path to annotation JSONL file.
        
        Returns:
            Redacted Transcript.
        """
        input_path = Path(input_path)
        
        # Load transcript
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        if isinstance(data, list):
            segments = data
        elif isinstance(data, dict):
            segments = data.get("segments", [data])
        else:
            segments = []
        
        # Load annotations if provided
        annotations = []
        if annotation_path and Path(annotation_path).exists():
            with open(annotation_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        annotations.append(json.loads(line))
        
        # Redact
        redacted_segments = self.redact_segments(segments, annotations)
        
        return Transcript(segments=redacted_segments)
    
    def process_annotations_file(
        self,
        annotations_path: Path,
    ) -> Transcript:
        """
        Process directly from annotations file (contains both text and entities).
        
        Args:
            annotations_path: Path to JSONL annotations file.
        
        Returns:
            Redacted Transcript.
        """
        annotations_path = Path(annotations_path)
        
        redacted_segments = []
        
        with open(annotations_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                
                annotation = json.loads(line)
                text = annotation.get("text", "")
                
                redacted_text = apply_redaction(text, _annotation_entities(annotation))
                
                redacted_segments.append(Segment(
                    start=annotation.get("start", 0),
                    end=annotation.get("end", 0),
                    text=redacted_text,
                    speaker=annotation.get("speaker"),
                ))
        
        return Transcript(segments=redacted_segments).for_redaction()
    
    def get_output_path(self, input_path: Path, output_dir: Path, suffix: str = ".json") -> Path:
        """Get output path preserving session directory structure."""
        input_path = Path(input_path)
        output_dir = Path(output_dir)
        
        parent_name = input_path.parent.name
        stem = input_path.stem
        
        return output_dir / parent_name / f"{stem}{suffix}"
