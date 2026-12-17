"""
AWS Transcribe ASR processor.
"""

import os
import time
import uuid
from pathlib import Path
from typing import Optional, List

from dialog_deid.core.processor import ProcessorRegistry
from dialog_deid.core.types import Transcript, Segment, Word
from dialog_deid.core.config import ASRConfig
from .base import ASRProcessor

try:
    import boto3
except ImportError:
    boto3 = None


@ProcessorRegistry.register("aws")
class AWSTranscribeProcessor(ASRProcessor):
    """
    AWS Transcribe ASR processor.
    
    Provides transcription with word-level timestamps using AWS Transcribe.
    Requires audio to be uploaded to S3 or use streaming transcription.
    """
    
    def __init__(
        self,
        config: Optional[ASRConfig] = None,
        region: Optional[str] = None,
        language: Optional[str] = None,
        s3_bucket: Optional[str] = None,
    ):
        """
        Initialize AWS Transcribe processor.
        
        Args:
            config: ASR configuration.
            region: AWS region (or set AWS_DEFAULT_REGION env var).
            language: Language code (e.g., "en-US").
            s3_bucket: S3 bucket for uploading audio files.
        """
        super().__init__(config)
        
        if boto3 is None:
            raise ImportError(
                "boto3 is required. Install with: pip install boto3"
            )
        
        self.region = region or os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
        self.s3_bucket = s3_bucket or os.environ.get("AWS_TRANSCRIBE_BUCKET")
        
        # Normalize language code (AWS requires full locale like en-US, not just en)
        lang = language or self.config.language or "en-US"
        if lang and len(lang) == 2:
            # Map short codes to full locales
            lang_map = {"en": "en-US", "es": "es-US", "fr": "fr-FR", "de": "de-DE", "pt": "pt-BR"}
            lang = lang_map.get(lang, f"{lang}-{lang.upper()}")
        self.language = lang
        
        # Initialize clients
        self.transcribe_client = boto3.client("transcribe", region_name=self.region)
        self.s3_client = boto3.client("s3", region_name=self.region)
    
    def _upload_to_s3(self, audio_path: Path) -> str:
        """Upload audio file to S3 and return the URI."""
        if not self.s3_bucket:
            raise ValueError(
                "S3 bucket is required for Amazon Transcribe. "
                "Set AWS_TRANSCRIBE_BUCKET environment variable or pass s3_bucket argument."
            )
        
        s3_key = f"transcribe-input/{audio_path.name}"
        self.s3_client.upload_file(str(audio_path), self.s3_bucket, s3_key)
        
        return f"s3://{self.s3_bucket}/{s3_key}"
    
    def _get_media_format(self, audio_path: Path) -> str:
        """Determine media format from file extension."""
        ext = audio_path.suffix.lower()
        format_map = {
            ".mp3": "mp3",
            ".mp4": "mp4",
            ".m4a": "mp4",
            ".wav": "wav",
            ".flac": "flac",
            ".ogg": "ogg",
            ".webm": "webm",
        }
        return format_map.get(ext, "wav")
    
    def _wait_for_job(self, job_name: str, timeout: int = 600) -> dict:
        """Wait for transcription job to complete."""
        start_time = time.time()
        
        while True:
            response = self.transcribe_client.get_transcription_job(
                TranscriptionJobName=job_name
            )
            status = response["TranscriptionJob"]["TranscriptionJobStatus"]
            
            if status == "COMPLETED":
                return response["TranscriptionJob"]
            elif status == "FAILED":
                reason = response["TranscriptionJob"].get("FailureReason", "Unknown")
                raise RuntimeError(f"Transcription job failed: {reason}")
            
            if time.time() - start_time > timeout:
                raise TimeoutError(f"Transcription job timed out after {timeout}s")
            
            time.sleep(5)
    
    def _parse_transcript_result(self, result_uri: str) -> List[Segment]:
        """Download and parse the transcription result."""
        import json
        import urllib.request
        
        with urllib.request.urlopen(result_uri) as response:
            result = json.loads(response.read().decode("utf-8"))
        
        segments = []
        items = result.get("results", {}).get("items", [])
        
        # Group words into segments (by punctuation or time gaps)
        current_words: List[Word] = []
        current_text_parts: List[str] = []
        segment_start: Optional[float] = None
        segment_end: Optional[float] = None
        
        for item in items:
            item_type = item.get("type")
            
            if item_type == "pronunciation":
                word_text = item["alternatives"][0]["content"]
                confidence = float(item["alternatives"][0].get("confidence", 0))
                start = float(item.get("start_time", 0))
                end = float(item.get("end_time", 0))
                
                if segment_start is None:
                    segment_start = start
                segment_end = end
                
                current_words.append(Word(
                    word=word_text,
                    start=start,
                    end=end,
                    score=confidence,
                ))
                current_text_parts.append(word_text)
                
            elif item_type == "punctuation":
                punct = item["alternatives"][0]["content"]
                if current_text_parts:
                    current_text_parts[-1] += punct
                
                # End segment on sentence-ending punctuation
                if punct in ".!?":
                    if current_words:
                        segments.append(Segment(
                            start=segment_start or 0,
                            end=segment_end or 0,
                            text=" ".join(current_text_parts),
                            words=current_words,
                        ))
                        current_words = []
                        current_text_parts = []
                        segment_start = None
                        segment_end = None
        
        # Add remaining words as final segment
        if current_words:
            segments.append(Segment(
                start=segment_start or 0,
                end=segment_end or 0,
                text=" ".join(current_text_parts),
                words=current_words,
            ))
        
        return segments
    
    def transcribe(self, audio_path: Path) -> Transcript:
        """
        Transcribe an audio file using Amazon Transcribe.
        
        Args:
            audio_path: Path to the audio file.
        
        Returns:
            Transcript object with word-level timestamps.
        """
        audio_path = Path(audio_path)
        
        # Upload to S3
        media_uri = self._upload_to_s3(audio_path)
        
        # Create unique job name
        job_name = f"dialog-deid-{uuid.uuid4().hex[:8]}"
        
        # Start transcription job
        self.transcribe_client.start_transcription_job(
            TranscriptionJobName=job_name,
            Media={"MediaFileUri": media_uri},
            MediaFormat=self._get_media_format(audio_path),
            LanguageCode=self.language,
            Settings={
                "ShowSpeakerLabels": False,  # Diarization handled separately
            },
        )
        
        # Wait for completion
        job_result = self._wait_for_job(job_name)
        
        # Parse results
        transcript_uri = job_result["Transcript"]["TranscriptFileUri"]
        segments = self._parse_transcript_result(transcript_uri)
        
        # Cleanup: delete the job (optional)
        try:
            self.transcribe_client.delete_transcription_job(TranscriptionJobName=job_name)
        except Exception:
            pass
        
        return Transcript(
            segments=segments,
            language=self.language,
            model="aws-transcribe",
            audio_path=str(audio_path),
        )
