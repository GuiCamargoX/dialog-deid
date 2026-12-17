"""English WhisperX transcription in the isolated ASR environment."""

from pathlib import Path

from dialog_deid.core.types import Transcript


def transcribe(stage: dict, audio: str) -> Transcript:
    """Return segment timestamps without downloading a separate alignment model."""
    model_path = Path(stage["model"])
    if not model_path.is_dir():
        raise FileNotFoundError(f"Expected a local WhisperX model directory: {model_path}")
    # Faster Whisper can otherwise fall back to a remote tokenizer.
    if not (model_path / "tokenizer.json").is_file():
        raise FileNotFoundError(f"Missing local tokenizer: {model_path / 'tokenizer.json'}")

    import whisperx
    from faster_whisper.audio import decode_audio

    model = whisperx.load_model(
        str(model_path),
        device=stage["device"],
        compute_type=stage["compute_type"],
        language="en",
        local_files_only=True,
        vad_method="pyannote",  # VAD weights ship with WhisperX.
    )
    # PyAV decodes to mono float32 without requiring a system ffmpeg command.
    result = model.transcribe(decode_audio(audio, sampling_rate=16000), batch_size=stage["batch_size"])
    return Transcript.from_whisperx(result, model="whisperx")
