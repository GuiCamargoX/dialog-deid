"""
Azure AI Foundry LLM-based PII extractor.

Uses Azure AI Foundry with GPT OSS 120B model via LangChain AzureChatOpenAI.
"""

import os
from typing import List, Optional

from pydantic import BaseModel, Field

from dialog_deid.core.types import Entity
from .base import PIIExtractor

try:
    from langchain_openai import AzureChatOpenAI
except ImportError:
    AzureChatOpenAI = None


class AzureFoundryPIIOutput(BaseModel):
    """Structured output for Azure Foundry PII extraction."""
    entities: List[Entity] = Field(default_factory=list)


AZURE_FOUNDRY_PII_PROMPT = """You are a privacy expert. Extract all Personally Identifiable Information (PII) from the text below.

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


class AzureFoundryExtractor(PIIExtractor):
    """
    Azure AI Foundry LLM-based PII extractor with structured output.
    
    Uses Azure AI Foundry to run GPT OSS 120B or other models via LangChain.
    """
    
    def __init__(
        self,
        model: str = "gpt-oss-120b",
        azure_endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        api_version: str = "2024-05-01-preview",
        deployment_name: Optional[str] = None,
        narrow: bool = False,
    ):
        """
        Initialize Azure Foundry extractor.
        
        Args:
            model: Model name to use.
            azure_endpoint: Azure AI Foundry endpoint URL 
                           (or set AZURE_OPENAI_ENDPOINT env var).
            api_key: Azure API key (or set AZURE_OPENAI_API_KEY env var).
            api_version: Azure API version.
            deployment_name: Deployment name (defaults to model name).
            narrow: If True, keep only identifying PII.
        """
        super().__init__(narrow=narrow)
        if AzureChatOpenAI is None:
            raise ImportError(
                "langchain-openai is required. "
                "Install with: pip install langchain-openai"
            )
        
        self.model_name = model
        self.azure_endpoint = (
            azure_endpoint 
            or os.environ.get("AZURE_FOUNDRY_ENDPOINT")
            or os.environ.get("AZURE_OPENAI_ENDPOINT")
        )
        self.api_key = (
            api_key 
            or os.environ.get("AZURE_FOUNDRY_API_KEY")
            or os.environ.get("AZURE_OPENAI_API_KEY")
        )
        self.api_version = api_version
        self.deployment_name = (
            deployment_name 
            or os.environ.get("AZURE_FOUNDRY_DEPLOYMENT_NAME")
            or os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME")
            or model
        )
        
        if not self.azure_endpoint:
            raise ValueError(
                "Azure Foundry endpoint is required. "
                "Set AZURE_OPENAI_ENDPOINT environment variable or pass azure_endpoint argument."
            )
        
        if not self.api_key:
            raise ValueError(
                "Azure Foundry API key is required. "
                "Set AZURE_OPENAI_API_KEY environment variable or pass api_key argument."
            )
        
        # Clean endpoint URL - extract base URL if full path provided
        endpoint = self.azure_endpoint
        if "/models/" in endpoint:
            endpoint = endpoint.split("/models/")[0]
        if endpoint.endswith("/"):
            endpoint = endpoint[:-1]
            
        # Initialize LLM with structured output
        self._llm = AzureChatOpenAI(
            azure_endpoint=endpoint,
            api_key=self.api_key,
            api_version=self.api_version,
            azure_deployment=self.deployment_name,
            model=self.model_name,
        ).with_structured_output(AzureFoundryPIIOutput)
    
    def extract(self, text: str) -> List[Entity]:
        """
        Extract PII entities using Azure Foundry LLM.
        
        Args:
            text: Input text to analyze.
        
        Returns:
            List of detected Entity objects.
        """
        if not text.strip():
            return []
        
        try:
            prompt = AZURE_FOUNDRY_PII_PROMPT.format(text=text)
            result = self._llm.invoke(prompt)
            
            # Add source to each entity
            entities = []
            for entity in result.entities:
                entity_dict = entity.model_dump()
                entity_dict["source"] = "azure_foundry"
                entities.append(Entity(**entity_dict))
            
            if self.narrow:
                from .narrow import apply_narrowing
                entities = apply_narrowing(entities, keep_cities=False)

            return entities
            
        except Exception as e:
            print(f"Azure Foundry extraction error: {type(e).__name__}")
            return []
    
    def batch_extract(self, texts: List[str], max_concurrency: int = 10) -> List[List[Entity]]:
        """
        Extract PII entities from multiple texts in parallel using LangChain batch.
        
        Args:
            texts: List of input texts to analyze.
            max_concurrency: Maximum concurrent API calls (default 10).
        
        Returns:
            List of lists of detected Entity objects (one list per input text).
        """
        if not texts:
            return []
        
        # Build prompts for non-empty texts, track indices
        prompts = []
        non_empty_indices = []
        for idx, text in enumerate(texts):
            if text.strip():
                prompts.append(AZURE_FOUNDRY_PII_PROMPT.format(text=text))
                non_empty_indices.append(idx)
        
        # Initialize results with empty lists
        results: List[List[Entity]] = [[] for _ in texts]
        
        if not prompts:
            return results
        
        try:
            # Use LangChain batch for parallel processing
            batch_results = self._llm.batch(
                prompts, 
                config={"max_concurrency": max_concurrency}
            )
            
            # Map results back to original indices
            for i, result in enumerate(batch_results):
                original_idx = non_empty_indices[i]
                entities = []
                for entity in result.entities:
                    entity_dict = entity.model_dump()
                    entity_dict["source"] = "azure_foundry"
                    entities.append(Entity(**entity_dict))
                results[original_idx] = entities
                
        except Exception as e:
            print(f"Azure Foundry batch extraction error: {type(e).__name__}")
        
        return results
