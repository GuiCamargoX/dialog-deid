"""
PyAnnote diarization processor.
"""

import os
import gc
from pathlib import Path
from typing import Optional, List, Dict, Any

import torch
from dataclasses import dataclass

from dialog_deid.core.processor import BaseProcessor, ProcessorRegistry
from dialog_deid.core.types import Transcript, Segment
from dialog_deid.core.config import DiarizationConfig

try:
    from pyannote.audio import Pipeline
    from pyannote.core import Annotation, Segment as PyannoteSegment
except ImportError:
    Pipeline = None


@dataclass
class SpeakerTurn:
    """A speaker turn from diarization."""
    start: float
    end: float
    speaker: str


@ProcessorRegistry.register("pyannote")
class PyAnnoteDiarizer(BaseProcessor[Transcript]):
    """
    PyAnnote-based speaker diarization processor.
    
    Assigns speaker IDs to transcript segments based on audio diarization.
    """
    
    def __init__(
        self,
        config: Optional[DiarizationConfig] = None,
        hf_token: Optional[str] = None,
        device: Optional[str] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ):
        """
        Initialize PyAnnote diarizer.
        
        Args:
            config: Diarization configuration.
            hf_token: HuggingFace token (required for pyannote models).
            device: Device to use ("cuda" or "cpu").
            min_speakers: Minimum number of speakers.
            max_speakers: Maximum number of speakers.
        """
        if Pipeline is None:
            raise ImportError(
                "pyannote.audio is required. "
                "Install with: pip install pyannote.audio"
            )
        
        self.config = config or DiarizationConfig()
        
        self.hf_token = hf_token or self.config.hf_token or os.environ.get("HF_TOKEN")
        self.device = device or self.config.device
        self.min_speakers = min_speakers or self.config.min_speakers
        self.max_speakers = max_speakers or self.config.max_speakers
        
        if self.config.pipeline_path and not self.config.pipeline_path.is_file():
            raise FileNotFoundError(self.config.pipeline_path)
        if not self.config.pipeline_path and not self.hf_token:
            print("WARNING: HF_TOKEN not set. Diarization may fail.")
        
        # Lazy load pipeline
        self._pipeline = None
    
    def _load_pipeline(self):
        """Load diarization pipeline (lazy)."""
        if self._pipeline is None:
            print(f"Loading PyAnnote diarization pipeline on {self.device}...")
            self._pipeline = Pipeline.from_pretrained(
                self.config.pipeline_path or "pyannote/speaker-diarization-3.1",
                use_auth_token=None if self.config.pipeline_path else self.hf_token,
            )
            if "batch_size" in self.config.model_fields_set:
                self._pipeline.segmentation_batch_size = self.config.batch_size
                self._pipeline.embedding_batch_size = self.config.batch_size
            if self.device == "cuda" and torch.cuda.is_available():
                self._pipeline = self._pipeline.to(torch.device("cuda"))
    
    def diarize(self, audio_path: Path) -> List[SpeakerTurn]:
        """
        Run diarization on an audio file.
        
        Args:
            audio_path: Path to the audio file.
        
        Returns:
            List of speaker turns with timing.
        """
        self._load_pipeline()
        
        diarization = self._pipeline(
            str(audio_path),
            min_speakers=self.min_speakers,
            max_speakers=self.max_speakers,
        )
        
        turns = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            turns.append(SpeakerTurn(
                start=turn.start,
                end=turn.end,
                speaker=speaker,
            ))
        
        return turns
    
    def assign_speakers(
        self,
        transcript: Transcript,
        speaker_turns: List[SpeakerTurn],
    ) -> Transcript:
        """
        Assign speaker IDs to transcript segments based on diarization.
        
        Args:
            transcript: Transcript with segments.
            speaker_turns: Speaker turns from diarization.
        
        Returns:
            Transcript with speaker IDs assigned.
        """
        new_segments = []
        
        for segment in transcript.segments:
            seg_mid = (segment.start + segment.end) / 2
            
            # Find overlapping speaker turn
            best_speaker = "UNKNOWN"
            best_overlap = 0
            
            for turn in speaker_turns:
                # Calculate overlap
                overlap_start = max(segment.start, turn.start)
                overlap_end = min(segment.end, turn.end)
                overlap = max(0, overlap_end - overlap_start)
                
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = turn.speaker
            
            # If no overlap found, use nearest speaker
            if best_overlap == 0:
                min_dist = float('inf')
                for turn in speaker_turns:
                    turn_mid = (turn.start + turn.end) / 2
                    dist = abs(seg_mid - turn_mid)
                    if dist < min_dist:
                        min_dist = dist
                        best_speaker = turn.speaker
            
            new_segment = segment.model_copy(update={"speaker": best_speaker})
            new_segments.append(new_segment)
        
        return Transcript(
            segments=new_segments,
            language=transcript.language,
            duration=transcript.duration,
            model=transcript.model,
            audio_path=transcript.audio_path,
            session_id=transcript.session_id,
        )
    
    def process(
        self,
        input_path: Path,
        transcript: Optional[Transcript] = None,
        transcript_path: Optional[Path] = None,
        **kwargs,
    ) -> Transcript:
        """
        Process audio file: diarize and assign speakers to transcript.
        
        Args:
            input_path: Path to audio file.
            transcript: Existing transcript to add speakers to.
            transcript_path: Path to transcript JSON file (alternative to transcript).
        
        Returns:
            Transcript with speaker IDs.
        """
        input_path = Path(input_path)
        
        # Load transcript if path provided
        if transcript is None and transcript_path:
            transcript = Transcript.from_json_file(transcript_path)
        
        if transcript is None:
            raise ValueError("Either transcript or transcript_path must be provided")
        
        # Run diarization
        speaker_turns = self.diarize(input_path)
        
        # Assign speakers
        result = self.assign_speakers(transcript, speaker_turns)
        
        # Cleanup
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        
        return result
    
    def unload(self):
        """Unload pipeline to free memory."""
        self._pipeline = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
