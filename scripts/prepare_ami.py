"""Prepare a fixed AMI excerpt; run on a connected machine before offline testing."""
import argparse
import hashlib
import io
from pathlib import Path
from urllib.request import urlretrieve

import pyarrow.parquet as pq
import soundfile as sf

DATA = Path("data/ami-example")
REVISION = "8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0"
URL = f"https://huggingface.co/datasets/diarizers-community/ami/resolve/{REVISION}/ihm/test-00000-of-00003.parquet"
SHA256 = "d0d57a08d591f0eb22a039e9c7da87715735b6fe13ff87f79268a5d9bd960b1a"
SESSION = "EN2002b"
START, END = 300, 900


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, help="Use an existing AMI shard without network access")
    args = parser.parse_args()
    prepare(args.shard)


def prepare(local_shard=None):
    """Extract the example clips and the benchmark recording from one AMI shard."""
    DATA.mkdir(parents=True, exist_ok=True)
    shard = local_shard or DATA / "ihm-test-0.parquet"
    if not local_shard and not shard.exists():
        partial = shard.with_suffix(".part")
        urlretrieve(URL, partial)
        partial.replace(shard)
    with shard.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise SystemExit(f"Incorrect AMI shard checksum. Check or re-download {shard}.")
    batches = pq.ParquetFile(shard).iter_batches(batch_size=1)
    row = next(batches).to_pylist()[0]
    if row["audio"]["path"] != f"{SESSION}.Mix-Headset.wav":
        raise ValueError("Unexpected AMI recording")
    with sf.SoundFile(io.BytesIO(row["audio"]["bytes"])) as audio:
        if audio.samplerate != 16000 or audio.channels != 1 or len(audio) < END * 16000:
            raise ValueError("Expected at least 15 minutes of 16 kHz mono audio")
        audio.seek(START * 16000)
        samples = audio.read((END - START) * 16000, dtype="int16")
    dest = DATA / "audio" / SESSION / f"{SESSION}.wav"
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dest, samples, 16000, subtype="PCM_16")
    ref = DATA / "reference" / SESSION / "gold.rttm"
    ref.parent.mkdir(parents=True, exist_ok=True)
    with ref.open("w") as out:
        for start, end, name in zip(row["timestamps_start"], row["timestamps_end"],
                                    row["speakers"], strict=True):
            left, right = max(START, start), min(END, end)
            if right > left:
                out.write(f"SPEAKER {SESSION} 1 {left-START:.3f} {right-left:.3f} "
                          f"<NA> <NA> {name} <NA> <NA>\n")
    print(f"Prepared {dest} and {ref}")

    # Short clips from three meetings for the end-to-end processor example.
    clips = DATA / "clips"
    clips.mkdir(exist_ok=True)
    for meeting, offset in [(SESSION, 300), ("TS3003a", 300), ("ES2004c", 540)]:
        if meeting != SESSION:
            row = next(batches).to_pylist()[0]
        if row["audio"]["path"] != f"{meeting}.Mix-Headset.wav":
            raise ValueError(f"Expected meeting {meeting}")
        with sf.SoundFile(io.BytesIO(row["audio"]["bytes"])) as audio:
            audio.seek(offset * audio.samplerate)
            samples = audio.read(45 * audio.samplerate, dtype="int16")
            sf.write(clips / f"{meeting}.wav", samples, audio.samplerate)
    print(f"Prepared three 45-second examples in {clips}")


if __name__ == "__main__":
    main()
