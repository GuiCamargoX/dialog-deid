"""
Base processor protocol and abstract classes.

Defines the interface that all processors must implement.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, TypeVar, Generic
from pydantic import BaseModel

from .types import ProcessingResult


T = TypeVar('T')


class BaseProcessor(ABC, Generic[T]):
    """
    Abstract base class for all processors.
    
    Processors are responsible for transforming input files into output files.
    Examples: ASR (audio -> transcript), Diarization (audio + transcript -> diarized transcript).
    """
    
    @abstractmethod
    def process(self, input_path: Path, **kwargs) -> T:
        """
        Process a single input file.
        
        Args:
            input_path: Path to the input file.
            **kwargs: Additional processor-specific arguments.
        
        Returns:
            Processor-specific output type.
        """
        pass
    
    def get_output_path(self, input_path: Path, output_dir: Path, suffix: str = ".json") -> Path:
        """
        Compute output path from input path, preserving directory structure.
        
        Args:
            input_path: Path to input file.
            output_dir: Base output directory.
            suffix: Output file suffix.
        
        Returns:
            Computed output path.
        """
        # Try to preserve relative structure if input is nested
        stem = input_path.stem
        
        # Check if parent is a session directory
        parent_name = input_path.parent.name
        if parent_name and parent_name != input_path.parent.parent.name:
            return output_dir / parent_name / f"{stem}{suffix}"
        
        return output_dir / f"{stem}{suffix}"
    
    def should_skip(self, output_path: Path, overwrite: bool = False) -> bool:
        """
        Check if processing should be skipped (output exists and not overwriting).
        
        Args:
            output_path: Path to output file.
            overwrite: Whether to overwrite existing files.
        
        Returns:
            True if processing should be skipped.
        """
        return output_path.exists() and not overwrite


class ProcessorRegistry:
    """
    Registry for processor classes.
    
    Allows dynamic lookup of processors by name.
    """
    
    _registry: Dict[str, type] = {}
    
    @classmethod
    def register(cls, name: str):
        """Decorator to register a processor class."""
        def decorator(processor_cls):
            cls._registry[name.lower()] = processor_cls
            return processor_cls
        return decorator
    
    @classmethod
    def get(cls, name: str) -> Optional[type]:
        """Get a processor class by name."""
        return cls._registry.get(name.lower())
    
    @classmethod
    def list_processors(cls) -> list:
        """List all registered processor names."""
        return list(cls._registry.keys())
