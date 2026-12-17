"""
Diarization CLI commands.
"""

import click
from pathlib import Path


@click.command()
@click.option("--input-dir", "-i", required=True, type=click.Path(exists=True),
              help="Directory containing audio files")
@click.option("--transcript-dir", "-t", required=True, type=click.Path(exists=True),
              help="Directory containing transcript JSON files")
@click.option("--output-dir", "-o", required=True, type=click.Path(),
              help="Directory to save diarized transcripts")
@click.option("--model", "-m", default="pyannote",
              type=click.Choice(["pyannote", "nemo", "nemo-neural"]),
              help="Diarization model to use")
@click.option("--pipeline-path", type=click.Path(exists=True, dir_okay=False),
              help="Local pyannote pipeline YAML with staged checkpoints")
@click.option("--min-speakers", default=2, type=int,
              help="Minimum number of speakers")
@click.option("--max-speakers", default=2, type=int,
              help="Maximum number of speakers")
@click.option("--device", "-d", default="cuda",
              type=click.Choice(["cuda", "cpu"]),
              help="Device to use")
@click.option("--overwrite", is_flag=True,
              help="Overwrite existing outputs")
def diarize(input_dir, transcript_dir, output_dir, model, pipeline_path, min_speakers, max_speakers, device, overwrite):
    """
    Add speaker diarization to transcripts.
    
    Models:
      - pyannote: PyAnnote speaker-diarization-3.1 (requires HF_TOKEN)
      - nemo: NeMo clustering diarizer (TitaNet + clustering)
      - nemo-neural: NeMo neural diarizer (MSDD, handles overlapping speech)
    
    \b
    Example:
        dialog-deid diarize -i data/audio -t data/transcripts -o data/diarized
        dialog-deid diarize -i data/audio -t data/transcripts -o data/diarized -m nemo
    """
    from tqdm import tqdm
    from dialog_deid.core.config import DiarizationConfig
    from dialog_deid.core.types import Transcript
    from dialog_deid.core.runner import discover_files
    
    click.echo(f"Speaker Diarization")
    
    if pipeline_path and model != "pyannote":
        raise click.UsageError("--pipeline-path requires --model pyannote")
    config = DiarizationConfig(
        pipeline_path=pipeline_path,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        device=device,
    )
    
    # Initialize diarizer based on model choice
    if model == "pyannote":
        from dialog_deid.processors.diarization.pyannote import PyAnnoteDiarizer
        diarizer = PyAnnoteDiarizer(config=config)
    elif model == "nemo":
        from dialog_deid.processors.diarization.nemo import NeMoDiarizer
        diarizer = NeMoDiarizer(config=config, use_neural=False)
    elif model == "nemo-neural":
        from dialog_deid.processors.diarization.nemo import NeMoDiarizer
        diarizer = NeMoDiarizer(config=config, use_neural=True)
    
    # Find audio files
    audio_files = discover_files(Path(input_dir), ["*.wav"])
    click.echo(f"Found {len(audio_files)} audio files")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    processed = 0
    skipped = 0
    errors = 0
    
    for index, audio_path in enumerate(tqdm(audio_files, desc="Diarizing"), 1):
        # Find corresponding transcript
        session_id = audio_path.parent.name
        transcript_path = Path(transcript_dir) / session_id / f"{audio_path.stem}.json"
        
        if not transcript_path.exists():
            # Fallback: check directly in transcript_dir
            transcript_path_flat = Path(transcript_dir) / f"{audio_path.stem}.json"
            if transcript_path_flat.exists():
                transcript_path = transcript_path_flat
        
        if not transcript_path.exists():
            click.echo(f"Warning: No transcript for recording {index}")
            errors += 1
            continue
        
        out_path = output_path / session_id / f"{audio_path.stem}.json"
        
        if out_path.exists() and not overwrite:
            skipped += 1
            continue
        
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            
            transcript = Transcript.from_json_file(transcript_path)
            result = diarizer.process(audio_path, transcript=transcript)
            result.save(out_path)
            
            processed += 1
            
        except Exception as e:
            click.echo(f"\nError processing recording {index}: {type(e).__name__}")
            errors += 1
    
    click.echo(f"\nComplete! Processed: {processed}, Skipped: {skipped}, Errors: {errors}")
    if errors:
        raise click.ClickException(f"Diarization failed for {errors} file(s)")
