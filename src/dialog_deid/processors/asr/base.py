"""
Base ASR processor interface.
"""

from abc import abstractmethod
from pathlib import Path
from typing import Optional

from dialog_deid.core.processor import BaseProcessor, ProcessorRegistry
from dialog_deid.core.types import Transcript
from dialog_deid.core.config import ASRConfig


class ASRProcessor(BaseProcessor[Transcript]):
    """
    Abstract base class for ASR processors.
    
    All ASR processors must implement the transcribe() method.
    """
    
    def __init__(self, config: Optional[ASRConfig] = None):
        """
        Initialize ASR processor.
        
        Args:
            config: ASR configuration. Uses defaults if not provided.
        """
        self.config = config or ASRConfig()
    
    @abstractmethod
    def transcribe(self, audio_path: Path) -> Transcript:
        """
        Transcribe an audio file.
        
        Args:
            audio_path: Path to the audio file.
        
        Returns:
            Transcript object with segments.
        """
        pass
    
    def process(self, input_path: Path, **kwargs) -> Transcript:
        """
        Process an audio file (implements BaseProcessor interface).
        
        Args:
            input_path: Path to the audio file.
        
        Returns:
            Transcript object.
        """
        return self.transcribe(Path(input_path))
    
    def get_output_path(self, input_path: Path, output_dir: Path, suffix: str = ".json") -> Path:
        """Get output path preserving session directory structure."""
        input_path = Path(input_path)
        output_dir = Path(output_dir)
        
        # Preserve parent directory (session ID)
        parent_name = input_path.parent.name
        stem = input_path.stem
        
        return output_dir / parent_name / f"{stem}{suffix}"
