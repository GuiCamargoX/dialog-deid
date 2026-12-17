# From a recording to a redacted transcript

Try a 45-second English meeting clip on your CPU. Both full pipelines transcribe
speech, label speakers, mask detected personal information and compute language
features. You can start with either one without running examples 01–04.

| What you want to do | Start here |
|---|---|
| Run the full pipeline with automatic environment selection **(recommended)** | [06 · Isolated pipeline](#isolated-pipeline) |
| Reuse loaded models and save redacted transcripts and features | [05 · Direct pipeline](#direct-pipeline) |
| Learn transcription, diarization, redaction or feature extraction separately | [01–04 · Individual processors](#individual-processors) |

See [execution modes](../README.md#execution-modes) for memory, performance
and dependency trade-offs. Run commands from the repository root.

## Try redaction only

This path skips the audio models, Hugging Face account and GPU packages.

```bash
python -m pip install -r examples/requirements-pii.txt
python examples/03_deidentification.py
```

Expected output: `My name is [NAME]. I like reading.`

## Model access

For either full pipeline, sign in to Hugging Face and accept
the terms for [speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
and [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0).
Create a [read token](https://huggingface.co/settings/tokens). In the folder
containing the project's main `README.md`, add this line to a file named `.env`:

```text
HF_TOKEN=your_read_token_here
```

Replace the placeholder with your token. Only the initial model download needs it.

Choose one setup below. Allow several GB for downloads. Both examples reuse
the same model files under `data/ami-example/`.

## Isolated pipeline

**Recommended for the full offline pipeline.** On Linux x86-64 with Python
3.11, arrange [model access](#model-access), then activate only the environment
that runs [example 06](06_isolated.py):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[isolated,staging]'
dialog-deid install --pipeline offline
python examples/setup.py --isolated
python examples/06_isolated.py
```

After setup, `python examples/06_isolated.py` is the only command needed
in this environment. For each recording, `Pipeline` calls Faster-Whisper,
pyannote, Presidio and Stanza in order. Each worker loads its model, returns
its result and exits before the next worker starts.

Installation and model preparation need network access on first use. The
installer uses one `uv.lock` per backend under [`environments/`](../environments/).
`dialog-deid install --offline --pipeline offline` requires a populated uv
cache and a locally available Python 3.11. The `staging` extra is only for
preparing the examples. The execution host needs util-linux `unshare` and
permission to create user and network namespaces. Processing fails closed
if network isolation is unavailable.

The [offline recipe](../pipelines/offline.yaml) runs on CPU,
assumes two speakers, and uses local model paths relative to the current
working directory. Keep the same working directory for setup and processing.
Environments go in `data/environments/` unless `DIALOG_DEID_ENVS` is set.
Workers run sequentially, exchanging JSON through pipes. The example prints
counts and saves no transcripts. Automatic redaction can miss identifiers.
Before redaction, free-form speaker names become recording-local labels
such as `SPEAKER_00`. Use anonymous speaker IDs or assign roles after
redaction when selecting speakers.

To customise, copy the YAML to `data/custom.yaml` and load it with
`Pipeline.from_config("data/custom.yaml")`. Set `speakers: [SPEAKER_00]`
on **Stanza** to select a speaker after all speakers are redacted. The
returned transcript still contains every speaker. On a suitable NVIDIA host
you can opt into `device: cuda` for Whisper and pyannote and set Whisper's
`compute_type: int8_float16`. All environments share the host driver.

For text alone, install just `dialog-deid install presidio` and use:

```python
from dialog_deid.core.types import Segment, Transcript
from dialog_deid import Pipeline

text = Transcript(segments=[Segment(start=0, end=2, text="My name is Jane Smith.")])
result = Pipeline(["presidio"]).run(transcript=text)
print(result.transcript.full_text)
```

`Pipeline(["faster-whisper", "pyannote", "presidio", "stanza"])` uses the
default settings. A pipeline starting with pyannote needs both audio and
`transcript=`. The `transcription` recipe returns **raw, sensitive text**;
check `result.redacted` before using a transcript. Stanza requires Presidio
in the same pipeline. The existing direct processors remain available.

### Choosing backends

Load [default.yaml](../pipelines/default.yaml) with `Pipeline.from_config("default")`
or specify a custom file. The installer accepts the same names and paths.
For example, to use WhisperX in place of Faster-Whisper and assign roles
after redaction, save this as `data/custom.yaml`:

```yaml
stages:
  - processor: whisperx
    model: data/ami-example/large-v3
  - processor: pyannote
    speakers: 2
  - processor: presidio
  - processor: role-mapping
    model: data/models/role-mapping
    roles: [interviewer, respondent]
  - processor: stanza
    speakers: [respondent]
```

Run `dialog-deid install --pipeline data/custom.yaml` to install those
dependencies. Supply a compatible local language model and tokenizer in
`data/models/role-mapping/` separately. The example setup prepares only
the four default stages. Choose one ASR backend per pipeline. Role mapping
receives redacted text from all speakers; Stanza can then select a role.

## Direct pipeline

Choose [example 05](05_full_pipeline.py) to work with the processors directly.
It loads all four models once in a shared environment and reuses them for
each recording. After [model access](#model-access), open a fresh terminal
at the repository root and run:

```bash
python3.11 -m venv data/environments/direct
source data/environments/direct/bin/activate
python -m pip install -r examples/requirements.txt
python examples/setup.py
python examples/05_full_pipeline.py
```

Open `data/ami-example/output/`:

| File | What you'll see |
|---|---|
| `EN2002b.redacted.json` | Speech segments with times, speaker labels and replacements such as `[NAME]` |
| `EN2002b.features.json` | Word count, distinct lemmas, part-of-speech counts and mean dependency distance |

Speaker labels refer to voices within one recording. Review the redacted
transcript before sharing it because automatic detection can miss identifiers.

## Use your own audio

Pass an English WAV file to the example you installed. Example 06 assumes
two speakers; example 05 looks for one to four.

```bash
python examples/06_isolated.py "my interview.wav"
```

Or, in the direct environment:

```bash
python examples/05_full_pipeline.py "my interview.wav"
```

To process all three public samples with the same loaded models, use the
direct example. Files with the same base name reuse the same output paths.

```bash
python examples/05_full_pipeline.py data/ami-example/clips/*.wav
```

## Individual processors

Each script runs independently after [direct setup](#direct-pipeline).
For example, run
`python examples/02_diarization.py` to see who spoke when.

| Script | Input | What it prints |
|---|---|---|
| [01_transcription.py](01_transcription.py) | Public clip or your WAV | Timestamped **unredacted** speech |
| [02_diarization.py](02_diarization.py) | Public clip or your WAV | Time ranges and speaker labels |
| [03_deidentification.py](03_deidentification.py) | Made-up sentence | Text with detected names masked |
| [04_feature_extraction.py](04_feature_extraction.py) | Two lines of redacted dialogue | Stanza features by speaker |

To download only the assets for one step, run `python examples/setup.py --only transcription`,
`--only diarization` or `--only features` after installing the requirements.
Only diarization needs the token. For performance measurements see the
[separate GPU benchmarks](../experiments/ami/README.md).

Clips: McCowan et al. (2005), *The AMI Meeting Corpus*, via
[diarizers-community/ami](https://huggingface.co/datasets/diarizers-community/ami)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We extract 45 seconds
from EN2002b and TS3003a at 05:00, and ES2004c at 09:00.
