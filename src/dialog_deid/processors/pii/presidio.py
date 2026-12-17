"""
Presidio-based PII extractor.
"""

from typing import List, Optional

from dialog_deid.core.types import Entity, PIICategory
from .base import PIIExtractor

try:
    from presidio_analyzer import AnalyzerEngine
except ImportError:
    AnalyzerEngine = None


# Mapping from Presidio entity types to our unified categories
PRESIDIO_CATEGORY_MAP = {
    "PERSON": "NAME",
    "EMAIL_ADDRESS": "CONTACT",
    "PHONE_NUMBER": "CONTACT",
    "LOCATION": "LOCATION",
    "DATE_TIME": "DATE",
    "GPE": "LOCATION",
    "NRP": "OTHER",
    "US_SSN": "ID",
    "US_PASSPORT": "ID",
    "US_DRIVER_LICENSE": "ID",
    "CREDIT_CARD": "ID",
    "IBAN_CODE": "ID",
    "IP_ADDRESS": "OTHER",
    "URL": "OTHER",
    "ORGANIZATION": "ORG",
    "AGE": "AGE",
}


class PresidioExtractor(PIIExtractor):
    """
    Presidio-based PII extractor.
    
    Uses Microsoft Presidio for rule-based PII detection.
    """
    
    def __init__(
        self,
        language: str = "en",
        score_threshold: float = 0.5,
        narrow: bool = False,
    ):
        """
        Initialize Presidio extractor.
        
        Args:
            language: Language code.
            score_threshold: Minimum confidence score to include entity.
            narrow: If True, keep only identifying PII.
        """
        super().__init__(narrow=narrow)
        
        if AnalyzerEngine is None:
            raise ImportError(
                "presidio-analyzer is required. "
                "Install with: pip install presidio-analyzer"
            )
        
        self.language = language
        self.score_threshold = score_threshold
        
        # Initialize analyzer
        self._analyzer = AnalyzerEngine()
    
    def _map_category(self, presidio_type: str) -> PIICategory:
        """Map Presidio entity type to our unified category."""
        return PRESIDIO_CATEGORY_MAP.get(presidio_type, "OTHER")
    
    def extract(self, text: str) -> List[Entity]:
        """
        Extract PII entities using Presidio.
        
        Args:
            text: Input text to analyze.
        
        Returns:
            List of detected Entity objects.
        """
        if not text.strip():
            return []
        
        # Propagate detection failures: an error is not a clean segment.
        results = self._analyzer.analyze(
            text=text, language=self.language, score_threshold=self.score_threshold,
        )
        entities = [
            Entity(
                start_char=result.start,
                end_char=result.end,
                span_text=text[result.start:result.end],
                category=self._map_category(result.entity_type),
                source="presidio",
                score=result.score,
            )
            for result in results
        ]
        if self.narrow:
            from .narrow import apply_narrowing
            entities = apply_narrowing(entities, keep_cities=False)
        return entities
