"""From speech to a redacted transcript and per-speaker features."""
import json

from _common import DATA, diarization_config, recordings
from dialog_deid.processors import (
    FasterWhisperProcessor, PyAnnoteDiarizer, PresidioExtractor, Redactor, StanzaFeatureExtractor,
)


def main():
    audio_files = recordings()
    output = DATA / "output"
    output.mkdir(exist_ok=True)

    # Load each model once, even when processing several recordings.
    asr = FasterWhisperProcessor(model_dir=DATA / "large-v3", device="cpu", compute_type="int8")
    diarizer = PyAnnoteDiarizer(diarization_config())
    detector = PresidioExtractor()
    redactor = Redactor()
    stanza = StanzaFeatureExtractor(DATA / "stanza")

    for index, audio in enumerate(audio_files, 1):
        print(f"Processing recording {index} of {len(audio_files)}...")
        transcript = asr.transcribe(audio)
        dialogue = diarizer.process(audio, transcript=transcript)
        redacted = redactor.redact(dialogue, detector)
        features = stanza.extract(redacted)

        # Keep the raw transcript in memory. Save only the redacted text and counts.
        redacted.save(output / f"{audio.stem}.redacted.json")
        summary = output / f"{audio.stem}.features.json"
        summary.write_text(json.dumps(features, indent=2) + "\n", encoding="utf-8")
        print(f"Saved transcript and features for {len(features)} speaker(s) in data/ami-example/output/")


if __name__ == "__main__":
    main()
