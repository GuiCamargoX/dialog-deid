"""
Role mapping CLI commands.
"""

import click
from pathlib import Path


@click.command()
@click.option("--input-dir", "-i", required=True, type=click.Path(exists=True),
              help="Directory containing diarized transcript JSON files")
@click.option("--output-dir", "-o", required=True, type=click.Path(),
              help="Directory to save role-mapped transcripts")
@click.option("--model", "-m", default="google/gemma-3-1b-it",
              help="HuggingFace model for role mapping")
@click.option("--role", "roles", multiple=True, default=("S1", "S2"),
              help="Repeat for each allowed role. Defaults: S1 (interviewer), S2 (interviewee).")
@click.option("--device", "-d", default="cpu",
              type=click.Choice(["cuda", "cpu"]),
              help="Device to use")
@click.option("--overwrite", is_flag=True,
              help="Overwrite existing outputs")
def role_map(input_dir, output_dir, model, roles, device, overwrite):
    """
    Map speaker IDs to dialogue roles using an LLM.
    
    \b
    Example:
        dialog-deid role-map -i data/diarized -o data/role_mapped --role teacher --role student
    """
    from tqdm import tqdm
    from dialog_deid.core.config import RoleMappingConfig
    from dialog_deid.core.runner import discover_files
    from dialog_deid.processors.role_mapping.llm import LLMRoleMapper
    
    click.echo(f"Role Mapping")
    
    try:
        config = RoleMappingConfig(model=model, device=device, roles=roles)
    except ValueError as exc:
        raise click.BadParameter("Supply at least two distinct, non-empty labels.", param_hint="--role") from exc
    
    mapper = LLMRoleMapper(config=config)
    
    # Find transcript files
    transcript_files = discover_files(Path(input_dir), ["*.json"])
    click.echo(f"Found {len(transcript_files)} transcript files")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    processed = 0
    skipped = 0
    errors = 0
    
    for index, transcript_path in enumerate(tqdm(transcript_files, desc="Mapping roles"), 1):
        out_path = mapper.get_output_path(transcript_path, output_path)
        
        if out_path.exists() and not overwrite:
            skipped += 1
            continue
        
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            
            result = mapper.process(transcript_path)
            result.save(out_path)
            
            processed += 1
            
        except Exception as e:
            click.echo(f"\nError processing transcript {index}: {type(e).__name__}")
            errors += 1
    
    click.echo(f"\nComplete! Processed: {processed}, Skipped: {skipped}, Errors: {errors}")
    if errors:
        raise click.ClickException(f"Role mapping failed for {errors} file(s)")
