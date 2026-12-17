"""
ASR CLI commands.
"""

import click
from pathlib import Path


@click.group()
def asr():
    """ASR (Automatic Speech Recognition) commands."""
    pass


@asr.command()
@click.option("--input-dir", "-i", required=True, type=click.Path(exists=True),
              help="Directory containing audio files")
@click.option("--output-dir", "-o", required=True, type=click.Path(),
              help="Directory to save transcripts")
@click.option("--model-size", "-m", default="large-v2",
              type=click.Choice(["tiny", "base", "small", "medium", "large-v2", "large-v3"]),
              help="Whisper model size")
@click.option("--device", "-d", default="cuda",
              type=click.Choice(["cuda", "cpu"]),
              help="Device to use")
@click.option("--batch-size", "-b", default=16, type=int,
              help="Batch size for transcription")
@click.option("--language", "-l", default="en",
              help="Language code")
@click.option("--overwrite", is_flag=True,
              help="Overwrite existing outputs")
def whisperx(input_dir, output_dir, model_size, device, batch_size, language, overwrite):
    """
    Transcribe audio files using WhisperX.
    
    \b
    Example:
        dialog-deid asr whisperx -i data/audio -o data/transcripts
    """
    from dialog_deid.core.config import ASRConfig
    from dialog_deid.core.runner import BatchRunner
    from dialog_deid.processors.asr.whisperx import WhisperXProcessor
    
    click.echo(f"WhisperX Transcription")
    click.echo(f"  Device: {device}")
    
    config = ASRConfig(
        model_size=model_size,
        device=device,
        batch_size=batch_size,
        language=language,
    )
    
    processor = WhisperXProcessor(config=config)
    runner = BatchRunner(
        processor,
        file_patterns=["*.wav", "*.mp3", "*.flac"],
        overwrite=overwrite,
    )
    
    result = runner.run(
        Path(input_dir),
        Path(output_dir),
    )
    
    click.echo(f"\nComplete! Processed: {result.processed}, Skipped: {result.skipped}, Errors: {result.errors}")


@asr.command()
@click.option("--input-dir", "-i", required=True, type=click.Path(exists=True),
              help="Directory containing audio files")
@click.option("--output-dir", "-o", required=True, type=click.Path(),
              help="Directory to save transcripts")
@click.option("--language", "-l", default="en-US",
              help="Language code (e.g., en-US)")
@click.option("--overwrite", is_flag=True,
              help="Overwrite existing outputs")
def azure(input_dir, output_dir, language, overwrite):
    """
    Transcribe audio files using Azure Speech.
    
    Requires AZURE_SPEECH_KEY and AZURE_SPEECH_REGION environment variables.
    
    \b
    Example:
        dialog-deid asr azure -i data/audio -o data/transcripts
    """
    from dialog_deid.core.runner import BatchRunner
    from dialog_deid.processors.asr.azure import AzureProcessor
    
    click.echo(f"Azure Speech Transcription")
    
    processor = AzureProcessor(language=language)
    runner = BatchRunner(
        processor,
        file_patterns=["*.wav"],
        overwrite=overwrite,
    )
    
    result = runner.run(
        Path(input_dir),
        Path(output_dir),
    )
    
    click.echo(f"\nComplete! Processed: {result.processed}, Skipped: {result.skipped}, Errors: {result.errors}")


@asr.command()
@click.option("--input-dir", "-i", required=True, type=click.Path(exists=True),
              help="Directory containing audio files")
@click.option("--output-dir", "-o", required=True, type=click.Path(),
              help="Directory to save transcripts")
@click.option("--project-id", "-p", required=True,
              help="Google Cloud project ID")
@click.option("--location", default="us-central1",
              help="Google Cloud location")
@click.option("--model", default="chirp-2",
              type=click.Choice(["chirp-2", "long"]),
              help="ASR model")
@click.option("--language", "-l", default="en-US",
              help="Language code")
@click.option("--overwrite", is_flag=True,
              help="Overwrite existing outputs")
def chirp(input_dir, output_dir, project_id, location, model, language, overwrite):
    """
    Transcribe audio files using Google Chirp.
    
    Requires GOOGLE_APPLICATION_CREDENTIALS environment variable.
    
    \b
    Example:
        dialog-deid asr chirp -i data/audio -o data/transcripts -p my-project
    """
    from dialog_deid.core.runner import BatchRunner
    from dialog_deid.processors.asr.chirp import ChirpProcessor
    
    click.echo(f"Google Chirp Transcription")
    
    processor = ChirpProcessor(
        project_id=project_id,
        location=location,
        model_id=model,
        language_code=language,
    )
    runner = BatchRunner(
        processor,
        file_patterns=["*.wav", "*.mp3", "*.flac"],
        overwrite=overwrite,
    )
    
    result = runner.run(
        Path(input_dir),
        Path(output_dir),
    )
    
    click.echo(f"\nComplete! Processed: {result.processed}, Skipped: {result.skipped}, Errors: {result.errors}")


@asr.command()
@click.option("--input-dir", "-i", required=True, type=click.Path(exists=True),
              help="Directory containing audio files")
@click.option("--output-dir", "-o", required=True, type=click.Path(),
              help="Directory to save transcripts")
@click.option("--s3-bucket", "-b", default=None,
              help="S3 bucket for audio uploads (or set AWS_TRANSCRIBE_BUCKET)")
@click.option("--region", "-r", default=None,
              help="AWS region (or set AWS_DEFAULT_REGION)")
@click.option("--language", "-l", default="en-US",
              help="Language code (e.g., en-US)")
@click.option("--overwrite", is_flag=True,
              help="Overwrite existing outputs")
def aws(input_dir, output_dir, s3_bucket, region, language, overwrite):
    """
    Transcribe audio files using AWS Transcribe.
    
    Requires AWS credentials and S3 bucket for audio uploads.
    Set AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION,
    and AWS_TRANSCRIBE_BUCKET environment variables.
    
    \\b
    Example:
        dialog-deid asr aws -i data/audio -o data/transcripts
    """
    from dotenv import load_dotenv
    load_dotenv()
    
    from dialog_deid.core.runner import BatchRunner
    from dialog_deid.processors.asr.aws import AWSTranscribeProcessor
    
    click.echo(f"AWS Transcribe")
    
    processor = AWSTranscribeProcessor(
        region=region,
        language=language,
        s3_bucket=s3_bucket,
    )
    runner = BatchRunner(
        processor,
        file_patterns=["*.wav", "*.mp3", "*.flac", "*.m4a"],
        overwrite=overwrite,
    )
    
    result = runner.run(
        Path(input_dir),
        Path(output_dir),
    )
    
    click.echo(f"\nComplete! Processed: {result.processed}, Skipped: {result.skipped}, Errors: {result.errors}")


@asr.command()
@click.option("--input-dir", "-i", required=True, type=click.Path(exists=True),
              help="Directory containing audio files")
@click.option("--output-dir", "-o", required=True, type=click.Path(),
              help="Directory to save transcripts")
@click.option("--model", "-m", default="facebook/wav2vec2-large-960h",
              help="HuggingFace model name")
@click.option("--device", "-d", default="cuda",
              type=click.Choice(["cuda", "cpu"]),
              help="Device to use")
@click.option("--overwrite", is_flag=True,
              help="Overwrite existing outputs")
def wav2vec(input_dir, output_dir, model, device, overwrite):
    """
    Transcribe audio files using Wav2Vec2.
    
    Uses HuggingFace wav2vec2-large-960h model.
    
    \\b
    Example:
        dialog-deid asr wav2vec -i data/audio -o data/transcripts
    """
    from dialog_deid.core.runner import BatchRunner
    from dialog_deid.processors.asr.wav2vec2 import Wav2VecProcessor
    
    click.echo(f"Wav2Vec2 Transcription")
    click.echo(f"  Device: {device}")
    
    processor = Wav2VecProcessor(
        model_name=model,
        device=device,
    )
    runner = BatchRunner(
        processor,
        file_patterns=["*.wav", "*.mp3", "*.flac"],
        overwrite=overwrite,
    )
    
    result = runner.run(
        Path(input_dir),
        Path(output_dir),
    )
    
    click.echo(f"\nComplete! Processed: {result.processed}, Skipped: {result.skipped}, Errors: {result.errors}")


@asr.command()
@click.option("--input-dir", "-i", required=True, type=click.Path(exists=True),
              help="Directory containing audio files")
@click.option("--output-dir", "-o", required=True, type=click.Path(),
              help="Directory to save transcripts")
@click.option("--model-size", "-m",
              help="Faster Whisper model size (default: large-v2)")
@click.option("--model-dir", type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Offline CTranslate2 model with word timestamps and no VAD.")
@click.option("--device", "-d", default="cuda",
              type=click.Choice(["cuda", "cpu"]),
              help="Device to use")
@click.option("--compute-type", "-c",
              help="Default: int8 on CPU, int8_float16 for local CUDA, otherwise float16.")
@click.option("--language", "-l", default=None,
              help="Language code")
@click.option("--overwrite", is_flag=True,
              help="Overwrite existing outputs")
def faster_whisper(input_dir, output_dir, model_size, model_dir, device, compute_type, language, overwrite):
    """
    Transcribe audio files using Faster Whisper.
    
    \b
    Example:
        dialog-deid asr faster-whisper -i data/audio -o data/transcripts
    """
    from dialog_deid.core.runner import BatchRunner
    from dialog_deid.processors.asr.faster_whisper import FasterWhisperProcessor
    
    if model_dir and model_size:
        raise click.UsageError("Choose either --model-size or --model-dir")
    if model_dir and not (model_dir / "model.bin").is_file():
        raise click.UsageError("--model-dir must contain model.bin")
    if compute_type is None:
        compute_type = "int8" if device == "cpu" else ("int8_float16" if model_dir else "float16")
    click.echo("Faster Whisper Transcription (unredacted)")
    click.echo(f"  Device: {device}")
    click.echo(f"  Compute: {compute_type}")
    
    processor = FasterWhisperProcessor(
        model_dir=model_dir,
        model_size=model_size,
        device=device,
        compute_type=compute_type,
        language=language,
    )
    runner = BatchRunner(
        processor,
        file_patterns=["*.wav", "*.mp3", "*.flac"],
        overwrite=overwrite,
    )
    
    result = runner.run(
        Path(input_dir),
        Path(output_dir),
    )
    
    click.echo(f"\nComplete! Processed: {result.processed}, Skipped: {result.skipped}, Errors: {result.errors}")
    if result.errors or not result.total:
        raise click.ClickException(f"{result.errors} errors across {result.total} inputs")
