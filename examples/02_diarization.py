"""Show when each speaker talks, without transcribing their words."""
from _common import diarization_config, recordings
from dialog_deid.processors import PyAnnoteDiarizer


def main():
    audio_files = recordings()
    diarizer = PyAnnoteDiarizer(diarization_config())
    for index, audio in enumerate(audio_files, 1):
        print(f"Recording {index}")
        for turn in diarizer.diarize(audio):
            print(f"{turn.start:6.1f}s – {turn.end:6.1f}s  {turn.speaker}")


if __name__ == "__main__":
    main()
