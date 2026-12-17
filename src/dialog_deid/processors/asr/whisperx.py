"""
WhisperX ASR processor.
"""

import gc
from pathlib import Path
from typing import Optional

import torch

# Lazy import for whisperx
whisperx = None


from dialog_deid.core.processor import ProcessorRegistry
from dialog_deid.core.types import Transcript, Segment, Word
from dialog_deid.core.config import ASRConfig
from .base import ASRProcessor


@ProcessorRegistry.register("whisperx")
class WhisperXProcessor(ASRProcessor):
    """
    WhisperX-based ASR processor.
    
    Provides transcription with word-level timestamps using the WhisperX library.
    """
    
    def __init__(
        self,
        config: Optional[ASRConfig] = None,
        model_size: Optional[str] = None,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        batch_size: Optional[int] = None,
        language: Optional[str] = None,
    ):
        """
        Initialize WhisperX processor.
        
        Args:
            config: ASR configuration.
            model_size: Override model size (e.g., "large-v2").
            device: Override device ("cuda" or "cpu").
            compute_type: Override compute type ("float16", "int8").
            batch_size: Override batch size.
            language: Override language code.
        """
        super().__init__(config)
        
        # Allow parameter overrides
        self.model_size = model_size or self.config.model_size
        self.device = device or self.config.device
        self.compute_type = compute_type or self.config.compute_type
        self.batch_size = batch_size or self.config.batch_size
        self.language = language or self.config.language
        
        # Lazy loading
        self._model = None
        self._align_model = None
        self._align_metadata = None
    
    def _load_model(self):
        """Load WhisperX model (lazy)."""
        global whisperx
        if whisperx is None:
            try:
                import whisperx as wx
                whisperx = wx
            except ImportError:
                raise ImportError(
                    "whisperx is required. Install with: pip install git+https://github.com/m-bain/whisperx.git"
                )
        
        if self._model is None:
            print(f"Loading WhisperX on {self.device}...")
            self._model = whisperx.load_model(
                self.model_size,
                self.device,
                compute_type=self.compute_type,
                language=self.language,
            )
    
    def _load_align_model(self, language: str):
        """Load alignment model for the given language."""
        if self._align_model is None or self._current_lang != language:
            print(f"Loading alignment model for {language}...")
            self._align_model, self._align_metadata = whisperx.load_align_model(
                language_code=language,
                device=self.device,
            )
            self._current_lang = language
    
    def _cleanup_gpu(self):
        """Clean up GPU memory."""
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
    
    def transcribe(self, audio_path: Path) -> Transcript:
        """
        Transcribe an audio file using WhisperX.
        
        Args:
            audio_path: Path to the audio file.
        
        Returns:
            Transcript object with word-level timestamps.
        """
        audio_path = Path(audio_path)
        
        # Load model
        self._load_model()
        
        # Load audio
        audio = whisperx.load_audio(str(audio_path))
        
        # Transcribe
        result = self._model.transcribe(audio, batch_size=self.batch_size)
        
        # Get language for alignment
        detected_lang = self.language or result.get("language", "en")
        
        # Align for word-level timestamps
        self._load_align_model(detected_lang)
        result = whisperx.align(
            result["segments"],
            self._align_model,
            self._align_metadata,
            audio,
            self.device,
            return_char_alignments=False,
        )
        
        # Convert to Transcript
        transcript = Transcript.from_whisperx(
            result,
            audio_path=str(audio_path),
            model=f"whisperx-{self.model_size}",
        )
        
        # Cleanup
        del audio
        self._cleanup_gpu()
        
        return transcript
    
    def unload(self):
        """Unload models to free memory."""
        self._model = None
        self._align_model = None
        self._align_metadata = None
        self._cleanup_gpu()
