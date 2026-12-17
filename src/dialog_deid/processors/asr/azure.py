"""
Azure Speech ASR processor.
"""

import os
import json
import time
import wave
from pathlib import Path
from typing import Optional, Dict, Any, List

from dialog_deid.core.processor import ProcessorRegistry
from dialog_deid.core.types import Transcript, Segment, Word
from dialog_deid.core.config import ASRConfig
from .base import ASRProcessor

try:
    import azure.cognitiveservices.speech as speechsdk
except ImportError:
    speechsdk = None


@ProcessorRegistry.register("azure")
class AzureProcessor(ASRProcessor):
    """
    Azure Speech-to-Text processor.
    
    Provides transcription with word-level timestamps using Azure Cognitive Services.
    """
    
    def __init__(
        self,
        config: Optional[ASRConfig] = None,
        speech_key: Optional[str] = None,
        service_region: Optional[str] = None,
        language: Optional[str] = None,
    ):
        """
        Initialize Azure processor.
        
        Args:
            config: ASR configuration.
            speech_key: Azure Speech API key (or set AZURE_SPEECH_KEY env var).
            service_region: Azure region (or set AZURE_SPEECH_REGION env var).
            language: Language code (e.g., "en-US").
        """
        super().__init__(config)
        
        if speechsdk is None:
            raise ImportError(
                "azure-cognitiveservices-speech is required. "
                "Install with: pip install azure-cognitiveservices-speech"
            )
        
        self.speech_key = speech_key or self.config.azure_key or os.environ.get("AZURE_SPEECH_KEY")
        self.service_region = service_region or self.config.azure_region or os.environ.get("AZURE_SPEECH_REGION")
        self.language = language or self.config.language or "en-US"
        
        if not self.speech_key:
            raise ValueError(
                "Azure Speech API key is required. "
                "Set AZURE_SPEECH_KEY environment variable or pass speech_key argument."
            )
        if not self.service_region:
            raise ValueError(
                "Azure region is required. "
                "Set AZURE_SPEECH_REGION environment variable or pass service_region argument."
            )
        
        # Configure speech service
        self.speech_config = speechsdk.SpeechConfig(
            subscription=self.speech_key,
            region=self.service_region
        )
        self.speech_config.speech_recognition_language = self.language
        self.speech_config.request_word_level_timestamps()
        self.speech_config.output_format = speechsdk.OutputFormat.Detailed
    
    def _ticks_to_seconds(self, ticks: int) -> float:
        """Convert Azure ticks (100-nanosecond units) to seconds."""
        return ticks / 10_000_000.0
    
    def _parse_detailed_result(self, result_json: str) -> Dict[str, Any]:
        """Parse detailed JSON result from Azure Speech."""
        try:
            return json.loads(result_json)
        except json.JSONDecodeError:
            return {}
    
    def transcribe(self, audio_path: Path) -> Transcript:
        """
        Transcribe an audio file using Azure Speech-to-Text.
        
        Args:
            audio_path: Path to the audio file.
        
        Returns:
            Transcript object with word-level timestamps.
        """
        audio_path = Path(audio_path)
        audio_config = speechsdk.AudioConfig(filename=str(audio_path))
        
        speech_recognizer = speechsdk.SpeechRecognizer(
            speech_config=self.speech_config,
            audio_config=audio_config
        )
        
        all_segments: List[Segment] = []
        done = False
        
        def on_recognized(evt):
            if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
                result_json = evt.result.json
                detailed = self._parse_detailed_result(result_json)
                
                nbest = detailed.get("NBest", [])
                if nbest:
                    best = nbest[0]
                    words_data = best.get("Words", [])
                    
                    words = []
                    for w in words_data:
                        words.append(Word(
                            word=w.get("Word", ""),
                            start=self._ticks_to_seconds(w.get("Offset", 0)),
                            end=self._ticks_to_seconds(w.get("Offset", 0) + w.get("Duration", 0)),
                            score=w.get("Confidence"),
                        ))
                    
                    offset_ticks = detailed.get("Offset", 0)
                    duration_ticks = detailed.get("Duration", 0)
                    
                    segment = Segment(
                        start=self._ticks_to_seconds(offset_ticks),
                        end=self._ticks_to_seconds(offset_ticks + duration_ticks),
                        text=evt.result.text,
                        words=words if words else None,
                    )
                    all_segments.append(segment)
        
        def on_canceled(evt):
            nonlocal done
            if evt.reason == speechsdk.CancellationReason.Error:
                print("Speech recognition canceled by the service.")
            done = True
        
        def on_session_stopped(evt):
            nonlocal done
            done = True
        
        speech_recognizer.recognized.connect(on_recognized)
        speech_recognizer.canceled.connect(on_canceled)
        speech_recognizer.session_stopped.connect(on_session_stopped)
        
        speech_recognizer.start_continuous_recognition()
        
        while not done:
            time.sleep(0.5)
        
        speech_recognizer.stop_continuous_recognition()
        
        return Transcript(
            segments=all_segments,
            language=self.language,
            model="azure-speech",
            audio_path=str(audio_path),
        )
