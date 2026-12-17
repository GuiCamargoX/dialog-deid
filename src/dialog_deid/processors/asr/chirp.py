"""
Google Chirp ASR processor.
"""

import os
import tempfile
from pathlib import Path
from typing import Optional, Dict, Any

from dialog_deid.core.processor import ProcessorRegistry
from dialog_deid.core.types import Transcript, Segment, Word
from dialog_deid.core.config import ASRConfig
from .base import ASRProcessor

try:
    from google.cloud import speech_v2
    from google.cloud.speech_v2.types import cloud_speech
    from google.api_core import client_options
except ImportError:
    speech_v2 = None


@ProcessorRegistry.register("chirp")
class ChirpProcessor(ASRProcessor):
    """
    Google Chirp ASR processor.
    
    Uses Google Cloud Speech-to-Text V2 API with Chirp model.
    """
    
    def __init__(
        self,
        config: Optional[ASRConfig] = None,
        project_id: Optional[str] = None,
        location: Optional[str] = None,
        model_id: str = "chirp-2",
        language_code: Optional[str] = None,
    ):
        """
        Initialize Chirp processor.
        
        Args:
            config: ASR configuration.
            project_id: Google Cloud project ID.
            location: Google Cloud location (e.g., "us-central1").
            model_id: Model ID ("chirp-2" for Chirp 2, "long" for Long model).
            language_code: Language code (e.g., "en-US").
        """
        super().__init__(config)
        
        if speech_v2 is None:
            raise ImportError(
                "google-cloud-speech is required. "
                "Install with: pip install google-cloud-speech"
            )
        
        self.project_id = project_id or self.config.google_project_id or os.environ.get("GOOGLE_PROJECT_ID")
        self.location = location or self.config.google_location or "us-central1"
        self.model_id = model_id
        self.language_code = language_code or self.config.language or "en-US"
        
        if not self.project_id:
            raise ValueError(
                "Google Cloud project ID is required. "
                "Set GOOGLE_PROJECT_ID environment variable or pass project_id argument."
            )
        
        # Configure regional endpoint
        client_opts = None
        if self.location != "global":
            api_endpoint = f"{self.location}-speech.googleapis.com"
            client_opts = client_options.ClientOptions(api_endpoint=api_endpoint)
        
        self.client = speech_v2.SpeechClient(client_options=client_opts)
        self.recognizer_id = f"chirp-recognizer-{model_id}"
        self.recognizer_name = f"projects/{self.project_id}/locations/{self.location}/recognizers/{self.recognizer_id}"
        
        self._ensure_recognizer()
    
    def _ensure_recognizer(self):
        """Ensure recognizer exists or create it."""
        parent = f"projects/{self.project_id}/locations/{self.location}"
        
        try:
            self.client.get_recognizer(name=self.recognizer_name)
            print("Using existing recognizer")
        except Exception:
            print("Creating new recognizer")
            recognizer = cloud_speech.Recognizer(
                default_recognition_config=cloud_speech.RecognitionConfig(
                    auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
                    language_codes=[self.language_code],
                    model=self.model_id,
                    features=cloud_speech.RecognitionFeatures(
                        enable_word_time_offsets=True,
                        enable_automatic_punctuation=True,
                    ),
                )
            )
            request = cloud_speech.CreateRecognizerRequest(
                parent=parent,
                recognizer_id=self.recognizer_id,
                recognizer=recognizer,
            )
            operation = self.client.create_recognizer(request=request)
            operation.result()
    
    def transcribe(self, audio_path: Path) -> Transcript:
        """
        Transcribe audio using Google Chirp.
        
        Args:
            audio_path: Path to the audio file.
        
        Returns:
            Transcript object with word-level timestamps.
        """
        import librosa
        import soundfile as sf
        
        audio_path = Path(audio_path)
        print("Transcribing with Google Speech-to-Text...")
        
        # Load audio
        y, sr = librosa.load(str(audio_path), sr=None)
        
        # Process in chunks (50s limit for synchronous API)
        chunk_duration = 50.0
        segments = []
        
        for start_sample in range(0, len(y), int(chunk_duration * sr)):
            end_sample = min(start_sample + int(chunk_duration * sr), len(y))
            chunk_y = y[start_sample:end_sample]
            
            if len(chunk_y) == 0:
                continue
            
            chunk_start_time = start_sample / sr
            
            # Save chunk to temp file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                sf.write(tmp.name, chunk_y, sr)
                
                with open(tmp.name, "rb") as f:
                    content = f.read()
            
            request = cloud_speech.RecognizeRequest(
                recognizer=self.recognizer_name,
                content=content,
            )
            
            try:
                response = self.client.recognize(request=request)
            except Exception as e:
                print(f"Error transcribing chunk: {type(e).__name__}")
                continue
            
            for result in response.results:
                if not result.alternatives:
                    continue
                
                alt = result.alternatives[0]
                text = alt.transcript
                
                words = []
                seg_start = chunk_start_time
                seg_end = chunk_start_time
                
                if alt.words:
                    seg_start = chunk_start_time + alt.words[0].start_offset.total_seconds()
                    seg_end = chunk_start_time + alt.words[-1].end_offset.total_seconds()
                    
                    for w in alt.words:
                        words.append(Word(
                            word=w.word,
                            start=chunk_start_time + w.start_offset.total_seconds(),
                            end=chunk_start_time + w.end_offset.total_seconds(),
                            score=1.0,
                        ))
                
                segments.append(Segment(
                    start=seg_start,
                    end=seg_end,
                    text=text,
                    words=words if words else None,
                ))
        
        return Transcript(
            segments=segments,
            language=self.language_code,
            model=f"google-{self.model_id}",
            audio_path=str(audio_path),
        )
