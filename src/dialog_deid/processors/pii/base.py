"""
Base PII extractor interface.
"""

from abc import abstractmethod
from typing import List

from dialog_deid.core.processor import BaseProcessor
from dialog_deid.core.types import Entity


class PIIExtractor(BaseProcessor[List[Entity]]):
    """
    Abstract base class for PII extractors.
    
    All PII extractors must implement the extract() method.
    """
    
    def __init__(self, narrow: bool = False):
        """
        Initialize PII extractor.
        
        Args:
            narrow: If True, apply narrow schema filtering (keep only identifying info).
        """
        self.narrow = narrow
    
    @abstractmethod
    def extract(self, text: str) -> List[Entity]:
        """
        Extract PII entities from text.
        
        Args:
            text: Input text to analyze.
        
        Returns:
            List of detected Entity objects.
        """
        pass
    
    def process(self, input_path, **kwargs) -> List[Entity]:
        """
        Process a file (implements BaseProcessor interface).
        
        For PII extractors, this typically means reading text from a file
        and extracting entities. Override in subclasses for specific behavior.
        """
        raise NotImplementedError(
            "PIIExtractor.process() requires implementation. "
            "Use extract() for text-based extraction."
        )
