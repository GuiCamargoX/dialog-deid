"""
Batch processing utilities.

Provides a BatchRunner for processing multiple files with progress tracking,
error handling, and skip logic.
"""

from pathlib import Path
from typing import List, Optional, Callable, Any, Dict
from dataclasses import dataclass, field
from tqdm import tqdm

from .processor import BaseProcessor
from .types import ProcessingResult


@dataclass
class BatchResult:
    """Result from batch processing."""
    total: int = 0
    processed: int = 0
    skipped: int = 0
    errors: int = 0
    results: List[ProcessingResult] = field(default_factory=list)
    
    @property
    def success_rate(self) -> float:
        """Percentage of successfully processed files."""
        if self.total == 0:
            return 0.0
        return (self.processed / self.total) * 100


def discover_files(
    input_dir: Path,
    patterns: List[str] = None,
    recursive: bool = True,
) -> List[Path]:
    """
    Discover files matching patterns in a directory.
    
    Args:
        input_dir: Directory to search.
        patterns: Glob patterns to match (default: ["*.wav", "*.json"]).
        recursive: Whether to search recursively.
    
    Returns:
        List of matching file paths.
    """
    input_dir = Path(input_dir)
    
    if not input_dir.exists():
        raise FileNotFoundError("Input directory not found")
    
    if patterns is None:
        patterns = ["*.wav"]
    
    files = []
    for pattern in patterns:
        if recursive:
            files.extend(input_dir.rglob(pattern))
        else:
            files.extend(input_dir.glob(pattern))
    
    return sorted(set(files))


class BatchRunner:
    """
    Generic batch processor with progress tracking and error handling.
    
    Usage:
        processor = WhisperXProcessor(config)
        runner = BatchRunner(processor)
        result = runner.run(input_dir, output_dir)
    """
    
    def __init__(
        self,
        processor: BaseProcessor,
        file_patterns: List[str] = None,
        recursive: bool = True,
        overwrite: bool = False,
        verbose: bool = True,
    ):
        """
        Initialize batch runner.
        
        Args:
            processor: The processor to use for each file.
            file_patterns: Glob patterns to match input files.
            recursive: Whether to search directories recursively.
            overwrite: Whether to overwrite existing output files.
            verbose: Whether to show progress bar.
        """
        self.processor = processor
        self.file_patterns = file_patterns or ["*.wav"]
        self.recursive = recursive
        self.overwrite = overwrite
        self.verbose = verbose
    
    def run(
        self,
        input_dir: Path,
        output_dir: Path,
        output_suffix: str = ".json",
        **process_kwargs,
    ) -> BatchResult:
        """
        Process all matching files in input directory.
        
        Args:
            input_dir: Directory containing input files.
            output_dir: Directory to save output files.
            output_suffix: Suffix for output files.
            **process_kwargs: Additional arguments passed to processor.
        
        Returns:
            BatchResult with processing statistics.
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Discover files
        files = discover_files(input_dir, self.file_patterns, self.recursive)
        
        if self.verbose:
            print(f"Found {len(files)} input files")
        
        result = BatchResult(total=len(files))
        
        # Process files
        iterator = tqdm(files, desc="Processing") if self.verbose else files
        
        for index, input_path in enumerate(iterator, 1):
            output_path = self.processor.get_output_path(input_path, output_dir, output_suffix)
            
            # Skip if exists
            if self.processor.should_skip(output_path, self.overwrite):
                result.skipped += 1
                result.results.append(ProcessingResult(
                    success=True,
                    input_path=str(input_path),
                    output_path=str(output_path),
                    metadata={"skipped": True}
                ))
                continue
            
            try:
                # Ensure output directory exists
                output_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Process
                output = self.processor.process(input_path, **process_kwargs)
                
                # Save if processor returns a saveable object
                if hasattr(output, 'save'):
                    output.save(output_path)
                elif isinstance(output, dict):
                    import json
                    with open(output_path, 'w', encoding='utf-8') as f:
                        json.dump(output, f, indent=2, ensure_ascii=False)
                
                result.processed += 1
                result.results.append(ProcessingResult(
                    success=True,
                    input_path=str(input_path),
                    output_path=str(output_path),
                ))
                
            except Exception as e:
                result.errors += 1
                result.results.append(ProcessingResult(
                    success=False,
                    input_path=str(input_path),
                    error=str(e),
                ))
                
                if self.verbose:
                    print(f"\nError processing file {index}: {type(e).__name__}")
        
        if self.verbose:
            print(f"\nProcessed: {result.processed}, Skipped: {result.skipped}, Errors: {result.errors}")
        
        return result
