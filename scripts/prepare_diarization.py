"""Stage a portable pyannote 3.1 configuration and its two checkpoints."""
import hashlib
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import yaml
from dotenv import dotenv_values
from huggingface_hub import hf_hub_download


DEST = Path("data/ami-example/pyannote")
WEIGHTS = {
    "segmentation": (
        "pyannote/segmentation-3.0",
        "e66f3d3b9eb0873085418a7b813d3b369bf160bb",
        "da85c29829d4002daedd676e012936488234d9255e65e86dfab9bec6b1729298",
    ),
    "embedding": (
        "pyannote/wespeaker-voxceleb-resnet34-LM",
        "837717ddb9ff5507820346191109dc79c958d614",
        "366edf44f4c80889a3eb7a9d7bdf02c4aede3127f7dd15e274dcdb826b143c56",
    ),
}


def prepare():
    token = os.getenv("HF_TOKEN") or dotenv_values(".env").get("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN or supply it in the repository .env for staging.")
    DEST.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as cache:
        config = hf_hub_download(
            "pyannote/speaker-diarization-3.1", "config.yaml",
            revision="84fd25912480287da0247647c3d2b4853cb3ee5d", token=token, cache_dir=cache,
        )
        pipeline = yaml.safe_load(Path(config).read_text())
        for key, (repo, revision, expected) in WEIGHTS.items():
            checkpoint = hf_hub_download(
                repo, "pytorch_model.bin", revision=revision, token=token, cache_dir=cache,
            )
            with open(checkpoint, "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch for {repo}")
            path = DEST / f"{key}.bin"
            copyfile(checkpoint, path)
            pipeline["pipeline"]["params"][key] = str(path)
    (DEST / "config.yaml").write_text(yaml.safe_dump(pipeline))
    print(f"Staged pyannote 3.1 in {DEST}")


if __name__ == "__main__":
    prepare()
