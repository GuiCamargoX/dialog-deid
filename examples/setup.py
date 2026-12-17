"""Download the public audio and models needed for the examples."""
import argparse
import subprocess

from _common import DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["transcription", "diarization", "features"],
                        help="Prepare just one example instead of the whole pipeline.")
    parser.add_argument("--isolated", action="store_true",
                        help="Use the installed Stanza worker for its model download.")
    args = parser.parse_args()
    only = args.only

    def ready(folder, files):
        return all((DATA / folder / name).is_file() for name in files)

    if only in (None, "diarization") and not ready(
        "pyannote", ["config.yaml", "embedding.bin", "segmentation.bin"]
    ):
        from scripts import prepare_diarization

        print("Preparing speaker diarization models...")
        prepare_diarization.prepare()

    if only != "features" and not ready("clips", ["EN2002b.wav", "TS3003a.wav", "ES2004c.wav"]):
        from scripts import prepare_ami

        print("Preparing AMI meeting clips...")
        prepare_ami.prepare()

    whisper_files = ["config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"]
    if only in (None, "transcription") and not ready("large-v3", whisper_files):
        from huggingface_hub import snapshot_download

        print("Preparing Whisper Large-v3...")
        snapshot_download(
            "Systran/faster-whisper-large-v3",
            revision="edaa852ec7e145841d8ffdb056a99866b5f0a478",
            local_dir=DATA / "large-v3",
            allow_patterns=whisper_files,
        )

    if only in (None, "features"):
        if args.isolated:
            from dialog_deid.core.executor import environment

            subprocess.run([environment("stanza") / "bin/python", __file__, "--only", "features"],
                           check=True)
            if only is None:
                print("Next: python examples/06_isolated.py")
            return
        import stanza
        from dialog_deid.processors.features.stanza import PACKAGES

        files = [f"en/{key}/{value}.pt" for key, value in PACKAGES.items()]
        if not ready("stanza", [*files, "resources.json", "en/pretrain/conll17.pt"]):
            print("Preparing English language models...")
            stanza.download("en", model_dir=str(DATA / "stanza"), processors=PACKAGES.copy(), package=None)

    print("Setup complete.")
    if only is None:
        print("Next: python examples/05_full_pipeline.py")


if __name__ == "__main__":
    main()
