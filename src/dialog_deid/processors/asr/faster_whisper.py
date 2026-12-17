"""
Faster Whisper ASR processor.
"""

import gc
from pathlib import Path
from typing import Optional, List, Any

# Lazy import
faster_whisper = None

from dialog_deid.core.processor import ProcessorRegistry
from dialog_deid.core.types import Transcript, Segment, Word
from dialog_deid.core.config import ASRConfig
from .base import ASRProcessor


@ProcessorRegistry.register("faster-whisper")
@ProcessorRegistry.register("faster_whisper")
class FasterWhisperProcessor(ASRProcessor):
    """
    Faster Whisper ASR processor.
    
    Uses CT2-optimized Whisper models via the faster-whisper library.
    """
    
    def __init__(
        self,
        config: Optional[ASRConfig] = None,
        model_size: Optional[str] = None,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        language: Optional[str] = None,
        *,
        model_dir: Optional[Path] = None,
    ):
        super().__init__(config)
        
        if model_dir is not None and model_size is not None:
            raise ValueError("Specify either model_dir or model_size")
        self.model_dir = Path(model_dir) if model_dir is not None else None
        if self.model_dir is not None:
            # A missing tokenizer otherwise triggers a Hugging Face fallback.
            for filename in ("model.bin", "tokenizer.json"):
                if not (self.model_dir / filename).is_file():
                    raise FileNotFoundError(self.model_dir / filename)
        self.model_size = self.model_dir.name if self.model_dir else (model_size or self.config.model_size)
        # Map common names if necessary, though faster-whisper handles "large-v2"
        if not self.model_dir and self.model_size == "large-v2":
            self.model_size = "Systran/faster-whisper-large-v2"
             
        self.device = device or self.config.device
        self.compute_type = compute_type or self.config.compute_type
        self.language = language or self.config.language
        
        self._model = None
    
    def _load_model(self):
        """Lazy load the model."""
        global faster_whisper
        if faster_whisper is None:
            try:
                import faster_whisper as fw
                faster_whisper = fw
            except ImportError:
                raise ImportError(
                    "faster-whisper is required. Install with: pip install faster-whisper"
                )
        
        if self._model is None:
            print(f"Loading Faster Whisper on {self.device}...")
            # faster-whisper expects 'cuda' or 'cpu'
            device = "cuda" if "cuda" in self.device else "cpu"
            
            self._model = faster_whisper.WhisperModel(
                str(self.model_dir) if self.model_dir else self.model_size,
                device=device,
                compute_type=self.compute_type,
                local_files_only=self.model_dir is not None,
            )
    
    def transcribe(self, audio_path: Path) -> Transcript:
        self._load_model()
        
        print("Transcribing audio...")
        
        # Keep the published experiment settings distinct from the offline AMI recipe.
        options = (
            dict(word_timestamps=True, beam_size=5)
            if self.model_dir else dict(word_timestamps=False, vad_filter=True, temperature=0.0)
        )
        segments_generator, info = self._model.transcribe(
            str(audio_path),
            language=self.language,
            **options,
        )
        
        # Convert to our internal types
        internal_segments = []
        
        for seg in segments_generator:
            words = []
            if seg.words:
                for w in seg.words:
                    words.append(Word(
                        word=w.word,
                        start=w.start,
                        end=w.end,
                        score=w.probability
                    ))
            
            internal_segments.append(Segment(
                start=seg.start,
                end=seg.end,
                text=seg.text,
                speaker=None, # faster-whisper doesn't do diarization by itself
                words=words if words else None
            ))
            
        return Transcript(
            segments=internal_segments,
            language=info.language,
            duration=info.duration,
            model=f"faster-whisper-{self.model_size}",
            audio_path=None if self.model_dir else str(audio_path),
        )

    def unload(self):
        if self._model:
            del self._model
            self._model = None
        gc.collect()
