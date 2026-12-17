"""
Gemini-based PII extractor.
"""

import os
from typing import List, Optional

from pydantic import BaseModel, Field

from dialog_deid.core.types import Entity, PIICategory
from .base import PIIExtractor

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:
    ChatGoogleGenerativeAI = None


class GeminiPIIOutput(BaseModel):
    """Structured output for Gemini PII extraction."""
    entities: List[Entity] = Field(default_factory=list)


GEMINI_PII_PROMPT = """You are a privacy expert. Extract all Personally Identifiable Information (PII) from the text below.

For each PII entity found, provide:
- start_char: Starting character position (0-indexed)
- end_char: Ending character position (exclusive)
- span_text: The exact text of the PII
- category: One of NAME, DATE, CONTACT, LOCATION, ID, ORG, AGE, OTHER

Categories:
- NAME: Person names (first, last, nicknames)
- DATE: Specific dates, birthdays, appointment dates
- CONTACT: Phone numbers, email addresses
- LOCATION: Addresses, cities, specific places
- ID: SSN, medical record numbers, license numbers
- ORG: Organization names (hospitals, employers, schools)
- AGE: Specific ages (e.g., "45 years old")
- OTHER: Other identifying information

Text to analyze:
{text}

Return a JSON object with an "entities" list. If no PII is found, return {{"entities": []}}."""


class GeminiExtractor(PIIExtractor):
    """
    Gemini-based PII extractor with structured output.
    """
    
    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        api_key: Optional[str] = None,
        narrow: bool = False,
    ):
        """
        Initialize Gemini extractor.
        
        Args:
            model: Gemini model name.
            api_key: Google API key (or set GOOGLE_API_KEY env var).
            narrow: If True, keep only identifying PII.
        """
        super().__init__(narrow=narrow)
        if ChatGoogleGenerativeAI is None:
            raise ImportError(
                "langchain-google-genai is required. "
                "Install with: pip install langchain-google-genai"
            )
        
        self.model_name = model
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        
        if not self.api_key:
            raise ValueError(
                "Google API key is required. "
                "Set GOOGLE_API_KEY environment variable or pass api_key argument."
            )
        
        # Initialize LLM with structured output
        self._llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            google_api_key=self.api_key,
        ).with_structured_output(GeminiPIIOutput)
    
    def extract(self, text: str) -> List[Entity]:
        """
        Extract PII entities using Gemini.
        
        Args:
            text: Input text to analyze.
        
        Returns:
            List of detected Entity objects.
        """
        if not text.strip():
            return []
        
        try:
            prompt = GEMINI_PII_PROMPT.format(text=text)
            result = self._llm.invoke(prompt)
            
            # Add source to each entity
            entities = []
            for entity in result.entities:
                entity_dict = entity.model_dump()
                entity_dict["source"] = "gemini"
                entities.append(Entity(**entity_dict))
            
            if self.narrow:
                from .narrow import apply_narrowing
                entities = apply_narrowing(entities, keep_cities=False)

            return entities
            
        except Exception as e:
            print(f"Gemini extraction error: {type(e).__name__}")
            return []
