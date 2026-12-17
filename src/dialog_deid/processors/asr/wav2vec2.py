"""
Wav2Vec2 ASR processor using HuggingFace Transformers.
"""

import torch
from pathlib import Path
from typing import Optional, List

from dialog_deid.core.processor import ProcessorRegistry
from dialog_deid.core.types import Transcript, Segment, Word
from dialog_deid.core.config import ASRConfig
from .base import ASRProcessor

try:
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    import librosa
except ImportError:
    Wav2Vec2ForCTC = None
    Wav2Vec2Processor = None


@ProcessorRegistry.register("wav2vec")
class Wav2VecProcessor(ASRProcessor):
    """
    Wav2Vec2 ASR processor using HuggingFace Transformers.
    
    Uses facebook/wav2vec2-large-960h model for transcription.
    Note: This model does not provide word-level timestamps.
    """
    
    def __init__(
        self,
        config: Optional[ASRConfig] = None,
        model_name: str = "facebook/wav2vec2-large-960h",
        device: Optional[str] = None,
    ):
        """
        Initialize Wav2Vec2 processor.
        
        Args:
            config: ASR configuration.
            model_name: HuggingFace model name.
            device: Device to use (cuda/cpu).
        """
        super().__init__(config)
        
        if Wav2Vec2ForCTC is None:
            raise ImportError(
                "transformers and librosa are required. "
                "Install with: pip install transformers librosa"
            )
        
        self.model_name = model_name
        self.device = device or self.config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load model and processor (use safetensors to avoid torch.load security issues)
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name, use_safetensors=True).to(self.device)
        self.model.eval()
        
        # Target sample rate for wav2vec2
        self.sample_rate = 16000
    
    def _load_audio(self, audio_path: Path) -> torch.Tensor:
        """Load and resample audio to 16kHz."""
        audio, sr = librosa.load(str(audio_path), sr=self.sample_rate)
        return audio
    
    def _chunk_audio(self, audio: torch.Tensor, chunk_duration: float = 30.0) -> List[tuple]:
        """
        Split audio into chunks for processing long files.
        
        Args:
            audio: Audio waveform.
            chunk_duration: Duration of each chunk in seconds.
            
        Returns:
            List of (chunk, start_time, end_time) tuples.
        """
        chunk_samples = int(chunk_duration * self.sample_rate)
        total_samples = len(audio)
        chunks = []
        
        for start in range(0, total_samples, chunk_samples):
            end = min(start + chunk_samples, total_samples)
            chunk = audio[start:end]
            start_time = start / self.sample_rate
            end_time = end / self.sample_rate
            chunks.append((chunk, start_time, end_time))
        
        return chunks
    
    def transcribe(self, audio_path: Path) -> Transcript:
        """
        Transcribe an audio file using Wav2Vec2.
        
        Args:
            audio_path: Path to the audio file.
        
        Returns:
            Transcript object with segments.
        """
        audio_path = Path(audio_path)
        
        # Load audio
        audio = self._load_audio(audio_path)
        total_duration = len(audio) / self.sample_rate
        
        # Process in chunks for long audio
        chunks = self._chunk_audio(audio)
        segments = []
        
        with torch.no_grad():
            for chunk, start_time, end_time in chunks:
                # Prepare input
                inputs = self.processor(
                    chunk,
                    sampling_rate=self.sample_rate,
                    return_tensors="pt",
                    padding=True,
                )
                input_values = inputs.input_values.to(self.device)
                
                # Get logits
                logits = self.model(input_values).logits
                
                # Decode
                predicted_ids = torch.argmax(logits, dim=-1)
                transcription = self.processor.batch_decode(predicted_ids)[0]
                
                if transcription.strip():
                    segments.append(Segment(
                        start=start_time,
                        end=end_time,
                        text=transcription.strip(),
                        words=None,  # Wav2Vec2 doesn't provide word timestamps
                    ))
        
        return Transcript(
            segments=segments,
            language="en",
            duration=total_duration,
            model=self.model_name,
            audio_path=str(audio_path),
        )
