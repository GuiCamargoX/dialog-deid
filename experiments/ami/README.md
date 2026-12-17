# AMI GPU benchmarks

For the introductory CPU pipeline, see [examples](../../examples/README.md).

Run from the repository root on Linux with Python 3.11, an NVIDIA GPU and a
CUDA 12-compatible driver. Transcription needs no credentials. The optional
diarisation stage needs gated model access once, during preparation.

## 1. Prepare on a connected machine

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/ami/requirements.txt
python -m pip install -e .
python scripts/prepare_ami.py

model=data/ami-example/large-v3
mkdir -p "$model"
revision=edaa852ec7e145841d8ffdb056a99866b5f0a478
for file in config.json model.bin preprocessor_config.json tokenizer.json vocabulary.json; do
  curl -fL --retry 3 "https://huggingface.co/Systran/faster-whisper-large-v3/resolve/$revision/$file" \
    -o "$model/$file" || break
done
```

The preparation script downloads one ~295 MB test shard, verifies its SHA-256,
and extracts minutes 05:00–15:00 of **EN2002b** (four speakers, mixed headsets).
It saves a mono 16 kHz WAV and clips the speaker reference to the same time
window, rebasing timestamps to zero. To reuse a downloaded shard, pass
`--shard data/ami-example/ihm-test-0.parquet`. Large-v3 adds ~3.09 GB.

For an offline machine, provision the same Python environment in advance
and transfer `data/ami-example/{audio,reference,large-v3}`. The original
Parquet shard is not needed for inference.

## 2. Run locally

With the environment activated, expose the CUDA libraries installed by pip:

```bash
nvlibs=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia")')
export LD_LIBRARY_PATH="$nvlibs/cublas/lib:$nvlibs/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python experiments/ami/benchmark.py --model-dir data/ami-example/large-v3
```

The benchmark uses physical GPU 0, one worker, `int8_float16`, beam size 5
and native word timestamps. It launches a fresh CLI process, samples NVML
roughly every 20 ms, prints JSON metrics and deletes the temporary transcript.
Wall time includes model loading and JSON writing. Real-time factor is elapsed
seconds divided by 600; lower is faster. Device peak includes other workloads.
The final timestamp check detects gross truncation, not transcription errors.

To keep the **unredacted** transcript for inspection instead:

```bash
python -m dialog_deid.cli.main asr faster-whisper \
  --model-dir data/ami-example/large-v3 \
  -i data/ami-example/audio -o data/ami-example/raw
```

Open `data/ami-example/raw/EN2002b/EN2002b.json`. Existing outputs are skipped
unless `--overwrite` is specified. Keep raw text and word timestamps restricted.

## 3. Optional: stage and benchmark pyannote 3.1

On the connected machine, accept the conditions for
[speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
and [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0).
Supply a read token as `HF_TOKEN` in the environment or root `.env`.
Use a fresh terminal so the ASR-specific `LD_LIBRARY_PATH` is not inherited.
Keep the two Python environments separate to avoid CUDA library conflicts.

```bash
python3.11 -m venv .venv/diarization
source .venv/diarization/bin/activate
python -m pip install -r experiments/ami/requirements-diarization.txt
python -m pip install -e .
python scripts/prepare_diarization.py
```

The script checks both SHA-256 hashes and writes two checkpoints plus a
local YAML file under `data/ami-example/pyannote/` (~32.55 MB). Transfer that
directory alongside `audio/` and `reference/` to the provisioned environment.
Run from the repository root; paths inside the YAML are relative to it.
No `.env` or token is needed for inference.

```bash
python experiments/ami/benchmark.py --diarize
```

The benchmark runs pyannote directly on audio with four known speakers.
It times the worker separately from scoring and reports diarisation error
rate (DER) on raw turns over 0–600 s using `gold.rttm`, a 0.25 s collar and
overlapping speech included. Both benchmarks use Hugging Face offline mode
and temporary empty model caches.

To label the transcript saved in step 2, use the same staged models:

```bash
HF_HUB_OFFLINE=1 python -m dialog_deid.cli.main diarize \
  -i data/ami-example/audio -t data/ami-example/raw \
  -o data/ami-example/diarized --min-speakers 4 --max-speakers 4 \
  --pipeline-path data/ami-example/pyannote/config.yaml
```

The CLI assigns a single speaker to each ASR segment. These labels are
not raw speaker turns or clinical roles. The text is still **unredacted**.

## Comparing runs

To compare FP16 against INT8/FP16, append `--compute-type float16` to
the transcription benchmark. Compare wall time, real-time factor and peak
memory for the same audio window. For diarisation, compare missed speech,
false alarms and speaker confusion using the same collar and overlap policy.

**Source:** McCowan et al. (2005), *The AMI Meeting Corpus*, via
[diarizers-community/ami](https://huggingface.co/datasets/diarizers-community/ami/tree/8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0),
IHM test split, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The example downloads the source separately; generated data stays under gitignored `data/`.
