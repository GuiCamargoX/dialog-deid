"""
PII extraction and redaction CLI commands.
"""

import click
import json
from pathlib import Path


@click.group()
def pii():
    """PII extraction and redaction commands."""
    pass


@pii.command()
@click.option("--input-dir", "-i", required=True, type=click.Path(exists=True),
              help="Directory containing transcript JSON files")
@click.option("--output-dir", "-o", required=True, type=click.Path(),
              help="Directory to save PII annotations")
@click.option("--method", "-m", required=True,
              type=click.Choice(["gemini", "presidio", "aws", "azure_foundry"]),
              help="PII extraction method to use")
@click.option("--narrow", is_flag=True,
              help="Apply narrow schema (keep only identifying info)")
@click.option("--overwrite", is_flag=True, help="Overwrite existing outputs")
def extract(input_dir, output_dir, method, overwrite, narrow):
    """
    Extract PII entities from transcripts.
    
    Uses a single extraction method (gemini, presidio, aws, or azure_foundry).
    
    \b
    Example:
        dialog-deid pii extract -i data/role_mapped -o data/pii_annotations -m presidio --narrow
    """
    import time
    if method != "presidio":
        from dotenv import load_dotenv

        load_dotenv()
    
    from tqdm import tqdm
    from dialog_deid.core.types import Transcript
    from dialog_deid.core.runner import discover_files
    
    click.echo(f"PII Extraction")
    click.echo(f"  Method: {method}")
    click.echo(f"  Narrow Schema: {narrow}")
    
    # Initialize the selected extractor
    if method == "gemini":
        from dialog_deid.processors.pii.gemini import GeminiExtractor
        extractor = GeminiExtractor(narrow=narrow)
    elif method == "presidio":
        from dialog_deid.processors.pii.presidio import PresidioExtractor
        extractor = PresidioExtractor(narrow=narrow)
    elif method == "aws":
        from dialog_deid.processors.pii.aws import AWSExtractor
        extractor = AWSExtractor(narrow=narrow)
    elif method == "azure_foundry":
        from dialog_deid.processors.pii.azure_foundry import AzureFoundryExtractor
        extractor = AzureFoundryExtractor(narrow=narrow)
    
    # Find transcript files
    transcript_files = discover_files(Path(input_dir), ["*.json"])
    click.echo(f"Found {len(transcript_files)} transcript files")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    processed = 0
    skipped = 0
    errors = 0
    
    for index, transcript_path in enumerate(tqdm(transcript_files, desc="Extracting PII"), 1):
        # Determine output path
        rel_path = transcript_path.relative_to(Path(input_dir))
        out_path = output_path / rel_path.parent / f"{transcript_path.stem}.jsonl"
        
        if out_path.exists() and not overwrite:
            skipped += 1
            continue
        
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Load transcript
            transcript = Transcript.from_json_file(transcript_path)
            
            # Extract PII for each segment
            annotations = []
            for idx, segment in enumerate(transcript.segments):
                start_time = time.time()
                entities = extractor.extract(segment.text)
                elapsed = time.time() - start_time
                
                annotations.append({
                    "session_id": transcript_path.parent.name,
                    "segment_index": idx,
                    "start": segment.start,
                    "end": segment.end,
                    "speaker": segment.speaker or "",
                    "text": segment.text,
                    "entities": [e.model_dump() for e in entities],
                    "time_seconds": elapsed,
                })
            
            # Save annotations
            with open(out_path, "w") as f:
                for ann in annotations:
                    f.write(json.dumps(ann) + "\n")
            
            processed += 1
            
        except Exception as e:
            click.echo(f"\nError processing transcript {index}: {type(e).__name__}")
            errors += 1
    
    click.echo(f"\nComplete! Processed: {processed}, Skipped: {skipped}, Errors: {errors}")


@pii.command()
@click.option("--input-dir", "-i", required=True, type=click.Path(exists=True),
              help="Directory containing PII annotation JSONL files")
@click.option("--output-dir", "-o", required=True, type=click.Path(),
              help="Directory to save redacted transcripts")
@click.option("--overwrite", is_flag=True,
              help="Overwrite existing outputs")
def redact(input_dir, output_dir, overwrite):
    """
    Apply PII redaction to create de-identified transcripts.
    
    Replaces PII spans with category placeholders like [NAME], [DATE], etc.
    
    \b
    Example:
        dialog-deid pii redact -i data/pii_annotations -o data/pii_redacted
    """
    from tqdm import tqdm
    from dialog_deid.core.runner import discover_files
    from dialog_deid.processors.pii.redactor import Redactor
    
    click.echo(f"PII Redaction")
    
    redactor = Redactor()
    
    # Find annotation files
    annotation_files = discover_files(Path(input_dir), ["*.jsonl"])
    click.echo(f"Found {len(annotation_files)} annotation files")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    processed = 0
    skipped = 0
    errors = 0
    
    for index, annotation_path in enumerate(tqdm(annotation_files, desc="Redacting"), 1):
        out_path = redactor.get_output_path(annotation_path, output_path, suffix=".json")
        
        if out_path.exists() and not overwrite:
            skipped += 1
            continue
        
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            
            result = redactor.process_annotations_file(annotation_path)
            result.save(out_path)
            
            processed += 1
            
        except Exception as e:
            click.echo(f"\nError processing annotation {index}: {type(e).__name__}")
            errors += 1
    
    click.echo(f"\nComplete! Processed: {processed}, Skipped: {skipped}, Errors: {errors}")
