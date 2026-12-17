"""
AWS Comprehend-based PII extractor.
"""

import os
from typing import List, Optional

from dialog_deid.core.types import Entity, PIICategory
from .base import PIIExtractor

try:
    import boto3
except ImportError:
    boto3 = None


# Mapping from AWS Comprehend PII types to our unified categories
AWS_CATEGORY_MAP = {
    "NAME": "NAME",
    "ADDRESS": "LOCATION",
    "AGE": "AGE",
    "DATE_TIME": "DATE",
    "EMAIL": "CONTACT",
    "PHONE": "CONTACT",
    "SSN": "ID",
    "CREDIT_DEBIT_NUMBER": "ID",
    "PASSPORT_NUMBER": "ID",
    "DRIVER_ID": "ID",
    "BANK_ACCOUNT_NUMBER": "ID",
    "IP_ADDRESS": "OTHER",
    "URL": "OTHER",
    "USERNAME": "OTHER",
    "PASSWORD": "OTHER",
    "PIN": "ID",
    "MAC_ADDRESS": "OTHER",
    "AWS_ACCESS_KEY": "ID",
    "AWS_SECRET_KEY": "ID",
    "LICENSE_PLATE": "ID",
    "VEHICLE_IDENTIFICATION_NUMBER": "ID",
}


class AWSExtractor(PIIExtractor):
    """
    AWS Comprehend-based PII extractor.
    
    Uses AWS Comprehend PII detection API.
    """
    
    def __init__(
        self,
        region: Optional[str] = None,
        language: str = "en",
        score_threshold: float = 0.5,
        narrow: bool = False,
    ):
        """
        Initialize AWS Comprehend extractor.
        
        Args:
            region: AWS region (or set AWS_DEFAULT_REGION env var).
            language: Language code.
            score_threshold: Minimum confidence score to include entity.
            narrow: If True, keep only identifying PII.
        """
        super().__init__(narrow=narrow)
        if boto3 is None:
            raise ImportError(
                "boto3 is required. "
                "Install with: pip install boto3"
            )
        
        self.region = region or os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
        self.language = language
        self.score_threshold = score_threshold
        
        # Initialize client
        self._client = boto3.client("comprehend", region_name=self.region)
    
    def _map_category(self, aws_type: str) -> PIICategory:
        """Map AWS entity type to our unified category."""
        return AWS_CATEGORY_MAP.get(aws_type, "OTHER")
    
    def extract(self, text: str) -> List[Entity]:
        """
        Extract PII entities using AWS Comprehend.
        
        Args:
            text: Input text to analyze (max 100KB).
        
        Returns:
            List of detected Entity objects.
        """
        if not text.strip():
            return []
        
        # Truncate if too long (AWS limit is 100KB)
        if len(text.encode("utf-8")) > 100000:
            text = text[:90000]
        
        try:
            response = self._client.detect_pii_entities(
                Text=text,
                LanguageCode=self.language,
            )
            
            entities = []
            for entity in response.get("Entities", []):
                if entity.get("Score", 0) < self.score_threshold:
                    continue
                
                start = entity.get("BeginOffset", 0)
                end = entity.get("EndOffset", 0)
                
                entities.append(Entity(
                    start_char=start,
                    end_char=end,
                    span_text=text[start:end],
                    category=self._map_category(entity.get("Type", "OTHER")),
                    source="aws",
                    score=entity.get("Score"),
                ))
            
            if self.narrow:
                from .narrow import apply_narrowing
                entities = apply_narrowing(entities, keep_cities=False)

            return entities
            
        except Exception as e:
            print(f"AWS Comprehend extraction error: {type(e).__name__}")
            return []
