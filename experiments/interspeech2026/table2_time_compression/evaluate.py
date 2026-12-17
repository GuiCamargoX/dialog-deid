"""
Time compression experiments for ASR speed-accuracy analysis.

This script tests ASR models at various audio speeds to evaluate
the trade-off between real-time factor (RTF) and transcription accuracy.
"""

import argparse
import gc
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from dotenv import load_dotenv
from tqdm import tqdm
import jiwer

load_dotenv()


# =============================================================================
# Time Compression Utilities
# =============================================================================

def compress_audio(input_path: str, speed_factor: float, output_path: str) -> None:
    """
    Speed up audio by a given factor using librosa.

    Args:
        input_path: Path to input audio file.
        speed_factor: Speed multiplier (e.g., 1.5 = 50% faster).
        output_path: Path to save compressed audio.
    """
    import librosa
    y, sr = librosa.load(input_path, sr=16000)
    y_fast = librosa.effects.time_stretch(y, rate=speed_factor)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, y_fast, sr)


def trim_audio(input_path: str, output_path: str, max_duration: float = 55.0) -> None:
    """
    Trim audio to a maximum duration.

    Args:
        input_path: Path to input audio file.
        output_path: Path to save trimmed audio.
        max_duration: Maximum duration in seconds (default 55s for Google Long compatibility).
    """
    import librosa
    y, sr = librosa.load(input_path, sr=16000, duration=max_duration)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, y, sr)


def rescale_timestamps(segments: list, speed_factor: float) -> list:
    """Rescale segment timestamps back to original time."""
    rescaled = []
    for seg in segments:
        rescaled.append({
            **seg,
            "start": seg["start"] * speed_factor,
            "end": seg["end"] * speed_factor,
        })
    return rescaled


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute WER between reference and hypothesis text."""
    if not reference or not hypothesis:
        return 0.0
    return jiwer.wer(reference.lower(), hypothesis.lower())


# =============================================================================
# ASR Model Wrappers
# =============================================================================

class WhisperXModel:
    """WhisperX wrapper with consistent interface."""

    def __init__(self, model_size: str, device: str, compute_type: str, batch_size: int):
        import whisperx
        self.whisperx = whisperx
        self.device = device
        self.batch_size = batch_size
        print(f"Loading WhisperX on {device}...")
        self.model = whisperx.load_model(model_size, device, compute_type=compute_type)

    def transcribe(self, audio_path):
        audio = self.whisperx.load_audio(str(audio_path))
        result = self.model.transcribe(audio, batch_size=self.batch_size)

        del audio
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

        return result


class GoogleChirpModel:
    """Google Chirp/Long model wrapper."""

    def __init__(self, project_id: str, location: str, model_id: str = "chirp-2",
                 language_code: str = "en-US"):
        from google.cloud import speech_v2
        from google.cloud.speech_v2.types import cloud_speech
        from google.api_core import client_options

        self.project_id = project_id
        self.location = location
        self.model_id = model_id
        self.language_code = language_code

        # Configure regional endpoint
        api_endpoint = f"{location}-speech.googleapis.com"
        client_opts = client_options.ClientOptions(api_endpoint=api_endpoint)
        self.client = speech_v2.SpeechClient(client_options=client_opts)

        self.recognizer_id = f"tc-{model_id}"
        self.recognizer_name = f"projects/{project_id}/locations/{location}/recognizers/{self.recognizer_id}"
        self._ensure_recognizer()

    def _ensure_recognizer(self):
        from google.cloud.speech_v2.types import cloud_speech
        try:
            self.client.get_recognizer(name=self.recognizer_name)
        except Exception:
            recognizer = cloud_speech.Recognizer(
                default_recognition_config=cloud_speech.RecognitionConfig(
                    auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
                    language_codes=[self.language_code],
                    model=self.model_id,
                    features=cloud_speech.RecognitionFeatures(enable_word_time_offsets=True),
                )
            )
            parent = f"projects/{self.project_id}/locations/{self.location}"
            request = cloud_speech.CreateRecognizerRequest(
                parent=parent, recognizer_id=self.recognizer_id, recognizer=recognizer
            )
            op = self.client.create_recognizer(request=request)
            op.result()

    def transcribe(self, audio_path):
        from google.cloud.speech_v2.types import cloud_speech

        with open(audio_path, "rb") as f:
            content = f.read()

        request = cloud_speech.RecognizeRequest(recognizer=self.recognizer_name, content=content)
        response = self.client.recognize(request=request)

        segments = []
        for result in response.results:
            if result.alternatives:
                alt = result.alternatives[0]
                seg_start = alt.words[0].start_offset.total_seconds() if alt.words else 0
                seg_end = alt.words[-1].end_offset.total_seconds() if alt.words else 0
                segments.append({"text": alt.transcript, "start": seg_start, "end": seg_end})

        return {"segments": segments}


class AzureSpeechModel:
    """Azure Speech wrapper."""

    def __init__(self, speech_key: str, service_region: str, language: str = "en-US"):
        import azure.cognitiveservices.speech as speechsdk
        self.speechsdk = speechsdk
        self.speech_config = speechsdk.SpeechConfig(subscription=speech_key, region=service_region)
        self.speech_config.speech_recognition_language = language
        self.speech_config.request_word_level_timestamps()

    def transcribe(self, audio_path):
        audio_config = self.speechsdk.AudioConfig(filename=str(audio_path))
        recognizer = self.speechsdk.SpeechRecognizer(speech_config=self.speech_config, audio_config=audio_config)

        segments = []
        done = False

        def on_recognized(evt):
            if evt.result.reason == self.speechsdk.ResultReason.RecognizedSpeech:
                segments.append({"text": evt.result.text, "start": 0, "end": 0})

        def on_stopped(evt):
            nonlocal done
            done = True

        recognizer.recognized.connect(on_recognized)
        recognizer.session_stopped.connect(on_stopped)
        recognizer.canceled.connect(on_stopped)

        recognizer.start_continuous_recognition()
        while not done:
            time.sleep(0.5)
        recognizer.stop_continuous_recognition()

        return {"segments": segments}

class AmazonTranscribeModel:
    """Amazon Transcribe wrapper for time compression experiments."""

    def __init__(self, s3_bucket: str, region: str = "us-east-1", language: str = "en-US"):
        import boto3
        self.s3_bucket = s3_bucket
        self.region = region
        self.language = language
        self.transcribe_client = boto3.client("transcribe", region_name=region)
        self.s3_client = boto3.client("s3", region_name=region)

    def _upload_to_s3(self, audio_path) -> str:
        """Upload audio file to S3 and return the URI."""
        import uuid
        s3_key = f"transcribe-tc/{uuid.uuid4().hex[:8]}_{Path(audio_path).name}"
        self.s3_client.upload_file(str(audio_path), self.s3_bucket, s3_key)
        return f"s3://{self.s3_bucket}/{s3_key}"

    def _wait_for_job(self, job_name: str, timeout: int = 600) -> dict:
        """Wait for transcription job to complete."""
        start_time = time.time()
        while True:
            response = self.transcribe_client.get_transcription_job(
                TranscriptionJobName=job_name
            )
            status = response["TranscriptionJob"]["TranscriptionJobStatus"]
            if status == "COMPLETED":
                return response["TranscriptionJob"]
            elif status == "FAILED":
                raise RuntimeError(f"Transcription job failed: {response}")
            if time.time() - start_time > timeout:
                raise TimeoutError(f"Transcription job timed out after {timeout}s")
            time.sleep(0.5)

    def transcribe(self, audio_path) -> dict:
        """Transcribe audio using Amazon Transcribe."""
        import json
        import urllib.request
        import uuid

        # Upload to S3
        media_uri = self._upload_to_s3(audio_path)

        # Start transcription job
        job_name = f"tc-exp-{uuid.uuid4().hex[:8]}"
        self.transcribe_client.start_transcription_job(
            TranscriptionJobName=job_name,
            Media={"MediaFileUri": media_uri},
            MediaFormat="wav",
            LanguageCode=self.language,
        )

        # Wait for completion
        job_result = self._wait_for_job(job_name)

        # Parse results
        transcript_uri = job_result["Transcript"]["TranscriptFileUri"]
        with urllib.request.urlopen(transcript_uri) as response:
            result = json.loads(response.read().decode("utf-8"))

        # Convert to segments format
        segments = []
        items = result.get("results", {}).get("items", [])
        current_text = []
        seg_start = None
        seg_end = None

        for item in items:
            if item.get("type") == "pronunciation":
                word = item["alternatives"][0]["content"]
                start = float(item.get("start_time", 0))
                end = float(item.get("end_time", 0))
                if seg_start is None:
                    seg_start = start
                seg_end = end
                current_text.append(word)
            elif item.get("type") == "punctuation":
                punct = item["alternatives"][0]["content"]
                if current_text:
                    current_text[-1] += punct
                if punct in ".!?" and current_text:
                    segments.append({"text": " ".join(current_text), "start": seg_start or 0, "end": seg_end or 0})
                    current_text = []
                    seg_start = None
                    seg_end = None

        if current_text:
            segments.append({"text": " ".join(current_text), "start": seg_start or 0, "end": seg_end or 0})

        # Cleanup
        try:
            self.transcribe_client.delete_transcription_job(TranscriptionJobName=job_name)
        except Exception:
            pass

        return {"segments": segments}


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Time compression ASR experiments")
    parser.add_argument("--output-dir", type=str, default="data/interspeech2026/table2")
    parser.add_argument("--input-dir", type=str, default="data/audio_trim")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--compute-type", type=str, default="int8")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--model-size", type=str, default="large-v2", help="Whisper model size")

    # Google Cloud Args
    parser.add_argument("--google-project-id", type=str, default=os.environ.get("GOOGLE_PROJECT_ID"))
    parser.add_argument("--google-long-location", type=str, default="australia-southeast1")

    # Azure Args
    parser.add_argument("--azure-key", type=str, default=os.environ.get("AZURE_SPEECH_KEY"))
    parser.add_argument("--azure-region", type=str, default=os.environ.get("AZURE_SPEECH_REGION", "australiaeast"))
    parser.add_argument("--azure-language", type=str, default="en-AU")

    # AWS Args
    parser.add_argument("--aws-bucket", type=str, default=os.environ.get("AWS_TRANSCRIBE_BUCKET"))
    parser.add_argument("--aws-region", type=str, default=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"))
    parser.add_argument("--aws-language", type=str, default="en-US")

    # Model selection
    parser.add_argument("--models", type=str, default="whisperx",
                        help="Comma-separated: whisperx,long,azure,aws")

    # Speed factors
    parser.add_argument("--speeds", type=str, default="1.0,1.50",
                        help="Comma-separated speed factors")

    # Sampling
    parser.add_argument("--max-files", type=int, default=None,
                        help="Max number of audio files to process (for quick testing)")
    parser.add_argument("--max-duration", type=float, default=55.0,
                        help="Max audio duration in seconds (default 55s for Google Long compatibility)")

    args = parser.parse_args()

    print("Running Time Compression Experiment...")
    torch.manual_seed(42)
    np.random.seed(42)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find audio files
    data_dir = Path(args.input_dir)
    audio_files = sorted(data_dir.rglob("*.wav"))
    if not audio_files:
        parser.error("No WAV files found. Check --input-dir.")

    # Apply sample limit
    if args.max_files:
        audio_files = audio_files[:args.max_files]

    if len({path.stem for path in audio_files}) != len(audio_files):
        parser.error("Use unique WAV filenames to avoid overwriting audio.")
    import librosa
    print(f"Processing {len(audio_files)} audio files")

    # Trim audio files if needed (for Google Long's 60s limit)
    if args.max_duration:
        trimmed_dir = output_dir / "audio_trimmed"
        trimmed_dir.mkdir(parents=True, exist_ok=True)
        trimmed_files = []
        for af in audio_files:
            trimmed_path = trimmed_dir / f"{af.stem}_trimmed.wav"
            trim_audio(str(af), str(trimmed_path), args.max_duration)
            trimmed_files.append(trimmed_path)
        audio_files = trimmed_files
        print(f"Audio files trimmed to {args.max_duration}s")

    # Parse settings
    selected_models = [m.strip().lower() for m in args.models.split(",")]
    speeds = [float(s) for s in args.speeds.split(",")]

    # Initialize models
    models = {}

    if "whisperx" in selected_models:
        models["WhisperX"] = WhisperXModel(
            model_size=args.model_size,
            device=args.device,
            compute_type=args.compute_type,
            batch_size=args.batch_size
        )

    if "long" in selected_models and args.google_project_id:
        models["Long"] = GoogleChirpModel(
            project_id=args.google_project_id,
            location=args.google_long_location,
            model_id="long",
            language_code="en-AU"
        )

    if "azure" in selected_models and args.azure_key:
        models["Azure"] = AzureSpeechModel(
            speech_key=args.azure_key,
            service_region=args.azure_region,
            language=args.azure_language
        )

    if "aws" in selected_models and args.aws_bucket:
        models["Amazon Transcribe"] = AmazonTranscribeModel(
            s3_bucket=args.aws_bucket,
            region=args.aws_region,
            language=args.aws_language
        )

    if len(models) != len(selected_models):
        parser.error("Check --models and credentials for all requested backends.")

    print(f"Models: {list(models.keys())}")
    print(f"Speeds: {speeds}")

    results = []


    for audio_path in tqdm(audio_files, desc="Processing"):
        file_id = audio_path.stem

        for model_name, model in models.items():
            # Baseline (1.0x)
            base_path = output_dir / "audio" / f"{file_id}_1.0x.wav"
            compress_audio(str(audio_path), 1.0, str(base_path))

            try:
                y, sr = librosa.load(str(base_path), sr=16000)
                base_duration = librosa.get_duration(y=y, sr=sr)

                start = time.time()
                base_result = model.transcribe(base_path)
                base_time = time.time() - start
                base_rtf = base_time / base_duration if base_duration > 0 else 0

                base_text = " ".join([s["text"].strip() for s in base_result["segments"]])

                results.append({
                    "file_id": file_id, "model": model_name, "speed": 1.0,
                    "wer_drift": 0.0, "wer_drift_pct": 0.0, "rtf": base_rtf,
                    "audio_duration": base_duration, "process_time": base_time
                })

                # Compressed speeds
                for speed in speeds:
                    if speed == 1.0:
                        continue

                    comp_path = output_dir / "audio" / f"{file_id}_{speed}x.wav"
                    compress_audio(str(audio_path), speed, str(comp_path))

                    y, sr = librosa.load(str(comp_path), sr=16000)
                    duration = librosa.get_duration(y=y, sr=sr)

                    start = time.time()
                    result = model.transcribe(comp_path)
                    proc_time = time.time() - start
                    rtf = proc_time / base_duration if base_duration > 0 else 0

                    rescaled = rescale_timestamps(result["segments"], speed)
                    hyp_text = " ".join([s["text"].strip() for s in rescaled])

                    wer = compute_wer(base_text, hyp_text)

                    results.append({
                        "file_id": file_id, "model": model_name, "speed": speed,
                        "wer_drift": wer, "wer_drift_pct": wer * 100, "rtf": rtf,
                        "audio_duration": duration, "process_time": proc_time
                    })

            except Exception as e:
                raise RuntimeError(f"Transcription failed for {model_name}") from e

    # Save results
    df = pd.DataFrame(results)
    df.to_csv(output_dir / "results.csv", index=False)
    print("Saved results.csv in the output directory.")

    print(df.groupby(["model", "speed"])[["rtf", "wer_drift_pct"]].mean())
    print("Done.")


if __name__ == "__main__":
    main()
