"""Use a separate locked Python environment for each offline stage."""
from _common import recordings
from dialog_deid import Pipeline


if __name__ == "__main__":
    pipeline = Pipeline.from_config("offline")
    for audio in recordings():
        result = pipeline.run(audio)
        print(f"Redacted {len(result.transcript.segments)} segments.")
        print(f"Computed features for {len(result.features)} speakers.")
