"""Turn a recording into timestamped text. This prints unredacted speech."""
from _common import DATA, recordings
from dialog_deid.processors import FasterWhisperProcessor


def main():
    audio_files = recordings()
    asr = FasterWhisperProcessor(model_dir=DATA / "large-v3", device="cpu", compute_type="int8")
    for audio in audio_files:
        transcript = asr.transcribe(audio)
        for segment in transcript.segments:
            print(f"{segment.start:6.1f}s  {segment.text.strip()}")


if __name__ == "__main__":
    main()
