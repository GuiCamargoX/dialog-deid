# DIALOG-DeID: A Privacy-Preserving, Role-Aware ASR and De-Identification Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Interspeech 2026](https://img.shields.io/badge/Interspeech-2026-005a9c.svg)](https://www.isca-archive.org/interspeech_2026/oliveira26_interspeech.html)
[![DOI: 10.21437/Interspeech.2026-1489](https://img.shields.io/badge/DOI-10.21437%2FInterspeech.2026--1489-blue.svg)](https://doi.org/10.21437/Interspeech.2026-1489)

**DIALOG-DeID** turns recorded conversations into speaker-labeled, redacted transcripts. Use it for interviews, meetings, lessons or support calls. Its modular processors support automatic speech recognition (ASR), speaker diarization, optional role mapping, PII redaction and per-speaker linguistic feature extraction.

**New here?** [Redact a sentence](examples/README.md#try-redaction-only) or run the [recommended isolated pipeline](examples/README.md#isolated-pipeline) on a 45-second public meeting clip. Both run on CPU.

---

## 1. Key Features

- **Speech recognition**: Run Faster-Whisper directly through CTranslate2 on CPU or GPU, or use WhisperX, Google Chirp, Azure Speech, AWS Transcribe or Wav2Vec2.
- **Speaker Diarization**: PyAnnote-powered speaker segmentation with configurable speaker bounds
- **Role mapping**: Assign configurable dialogue roles such as teacher/student or agent/customer using a language model.
- **PII detection and redaction**: Choose a detector such as Presidio, Gemini or AWS Comprehend and replace detected spans with category markers.
- **Stanza linguistic features**: Compute word counts, unique lemmas, part-of-speech counts and mean dependency distance for each speaker.
- **Evaluation**: Measure word error rate (WER), speaker- and role-attributed WER, cue preservation (QTP-F1), diarization error rate (DER) and PII detection F1.
- **Modular stages**: Run individual CLI commands or connect processors in Python using a shared `Transcript` object.

---

## Execution modes

**Choose isolated execution for a complete offline pipeline.** Run
[`06_isolated.py`](examples/06_isolated.py) from one Python environment.
`Pipeline` automatically starts each stage with its own Python interpreter.
You never need to activate the backend environments yourself.

**Choose direct execution to work with individual processors** in a notebook,
debug a stage, or reuse loaded models across recordings. In
[`05_full_pipeline.py`](examples/05_full_pipeline.py), all four processors run
in the same Python process. Running this script does **not** switch environments.

```mermaid
flowchart LR
    A["06 · Pipeline API"] --> B["Executor: one worker per stage"]
    B --> C["Shared processor implementations"]
    D["05 · Direct Python calls"] --> C
    C --> E["Transcript and per-speaker features"]
```

| Decision | Isolated · 06 | Direct · 05 |
|---|---|---|
| Dependencies | Each backend has its own [`uv.lock`](environments/); upgrade independently | All libraries must work together in one environment |
| Repeated recordings | Starts workers and reloads models for each recording | Loads models once and reuses them across the batch |
| Memory and disk | Worker memory is released on exit; separate installs can use more disk | Models may stay in memory together; packages can be shared |
| Network | Workers run without network access; requires Linux x86-64 and `unshare` permissions | The caller manages network access |
| Privacy checks | `Pipeline` requires successful redaction before role mapping or Stanza | Your code controls stage order and what gets saved |
| Example output | Prints counts; the API returns results in memory | Saves redacted text and feature JSON files |

The [offline recipe](pipelines/offline.yaml) starts four workers per recording:
Faster-Whisper, pyannote, Presidio and Stanza. For 100 recordings, that means
400 worker starts. If model loading dominates runtime and the dependencies
fit together, the direct example can be faster. Both modes share the host GPU
driver when configured for CUDA.

## 2. Pipeline Overview

```mermaid
flowchart TD
    A[Audio] --> B["ASR: Faster-Whisper / CTranslate2"]
    A --> C["Speaker diarization: pyannote"]
    B -->|Timed transcript| C
    C -->|Speaker labels| E["PII detection: Presidio"]
    E --> F[Redaction]
    F -->|Redacted transcript| G["Linguistic features: Stanza"]
    F -. Optional .-> D[Role mapping]
    D -->|Redacted text with roles| G
    G --> H[Per-speaker features]
    F -. Redacted transcript .-> I[Your downstream analysis]
```

The solid path follows both full-pipeline examples. Diarization uses
both the recording and the timed transcript. Keep the speaker IDs for meeting
analysis, or [add role mapping after redaction](examples/README.md#choosing-backends)
to group speech by role.
If you already have a redacted transcript with speaker labels,
pass it directly to `StanzaFeatureExtractor.extract()`.

### File-based CLI workflow

The individual CLI commands below can save intermediate files and assign
roles before redaction. The isolated pipeline passes JSON through memory
instead and performs optional role mapping only on redacted text.

| Stage | Description | Output |
|-------|-------------|--------|
| **ASR** | Transcribe audio into timed segments, optionally with word timestamps | `data/transcript_whisperx/` or `data/transcript_faster_whisper/` |
| **Diarization** | Segment speakers from audio | `data/diar_whisperx/` |
| **Role Mapping** | Optionally assign dialogue roles to speakers | `data/role_mapped/` |
| **PII Detection** | Multi-source entity extraction | `data/pii_annotations/` |
| **PII Redaction** | Apply redaction to transcripts | `data/pii_redacted/` |
| **Linguistic Features** | Analyze redacted segments with Stanza and group results by speaker | `data/ami-example/output/<meeting>.features.json` |

---

## 3. Repository Structure

```
dialog-deid/
├── src/
│   └── dialog_deid/
│       ├── __init__.py           # Public Python API
│       ├── core/                 # Pipeline, worker executor, recipes and data types
│       ├── processors/
│       │   ├── asr/              # Transcription backends
│       │   ├── diarization/      # Speaker attribution
│       │   ├── role_mapping/     # Configurable dialogue roles
│       │   ├── pii/              # PII detection and redaction
│       │   └── features/         # Linguistic feature extraction
│       ├── cli/                  # dialog-deid commands
│       ├── evaluation/           # ASR, speaker, role and PII metrics
│       └── utils/                # Resource lookup
│
├── environments/                 # Each backend has a pyproject.toml and uv.lock
│   ├── faster-whisper/
│   ├── whisperx/
│   ├── pyannote/
│   ├── presidio/
│   ├── stanza/
│   └── role-mapping/
│
├── pipelines/
│   ├── default.yaml              # Four stages using CPU defaults
│   ├── offline.yaml              # Explicit settings for local models
│   └── transcription.yaml        # Raw transcription only
│
├── examples/                     # Direct processor and isolated pipeline examples
│
├── scripts/                      # General utility scripts
│   └── prepare_data.py           # Data preprocessing
│
├── docs/                         # Documentation
│   ├── psychs-bench.md           # PSYCHS-Bench usage guide (restricted clinical benchmark)
│   └── ami.md                    # AMI usage guide (open dataset, paper protocol)
│
├── experiments/                  # Research and performance benchmarks
│   ├── ami/                      # GPU benchmarks on public audio
│   └── interspeech2026/          # Paper Tables 1–5 and clinical utility
│       ├── README.md             # Inputs, commands and published comparisons
│       └── run.py                # Select an experiment by table number
│
├── tests/                        # Pipeline, processor and evaluation tests
├── pyproject.toml                # Package metadata, dependencies and CLI entry point
│
└── data/                         # Data directory (gitignored)
```

---

## Citation

If you use DIALOG-DeID, its evaluation metrics, or other code from this repository in your research, please cite our Interspeech 2026 paper:

**[DIALOG DeID: Role and Privacy Aware Transcription for Clinical Interviews Beyond WER](https://www.isca-archive.org/interspeech_2026/oliveira26_interspeech.html)**

Guilherme C. Oliveira et al. *Proceedings of Interspeech 2026*, pp. 2002–2006.
DOI: [10.21437/Interspeech.2026-1489](https://doi.org/10.21437/Interspeech.2026-1489)

```bibtex
@inproceedings{oliveira26_interspeech,
  title     = {{DIALOG DeID: Role and Privacy Aware Transcription for Clinical Interviews Beyond WER}},
  author    = {Guilherme C. Oliveira and Dominic Dwyer and Stephanie Fong and Leandro A. Passos and Dan Mo and Benjamin Dixon and Phillip Wolff and Scott W. Woods and Martha Shenton and Barnaby Nelson and Zongyuan Ge},
  year      = {2026},
  booktitle = {{Interspeech 2026}},
  pages     = {2002--2006},
  doi       = {10.21437/Interspeech.2026-1489},
  issn      = {2958-1796}
}
```

---

## Reproducing the published results

For setup, required inputs and reproduction limits by table, start with
[`experiments/interspeech2026/README.md`](experiments/interspeech2026/README.md).
The [clinical utility experiment](experiments/interspeech2026/clinical_utility/README.md)
uses ridge regression on de-identified transcripts to predict PSYCHS scores.
It is a downstream study specific to the paper and runs separately from the pipeline.

Related documentation:

- [`docs/psychs-bench.md`](docs/psychs-bench.md) — file formats, pipeline commands
  and paper metrics for authorized users of the restricted clinical benchmark.
- [`docs/ami.md`](docs/ami.md) — the open AMI Meeting Corpus: paper protocol
  (5:00–15:00 windows, IHM/SDM) and evaluation commands.

---

## 4. Installation

For development, run `python -m pip install -e .` from the repository root.
This makes changes under `src/dialog_deid/` available without reinstalling.
Existing scripts should import `dialog_deid.core.types`, `dialog_deid.processors`
and `dialog_deid.evaluation` instead of the old top-level modules.

### Isolated offline pipeline (Linux x86-64)

Use Python 3.11 and run from the repository root. The core install needs no
PyTorch, pandas or audio libraries. Each selected backend gets its own
locked environment. See [model access and setup](examples/README.md#model-access)
before downloading models.

```bash
python -m pip install '.[isolated,staging]'
dialog-deid install --pipeline offline
python examples/setup.py --isolated
python examples/06_isolated.py
```

```python
from dialog_deid import Pipeline

pipeline = Pipeline.from_config("pipelines/offline.yaml")
result = pipeline.run("data/ami-example/clips/EN2002b.wav")
print(result.features)
```

The following sections describe the direct, shared-environment APIs.
For NeMo diarization, install the separate `nemo` extra with
`python -m pip install '.[nemo]'`.

### 4.1. Prerequisites

- Python 3.10+
- CUDA 11.8+ (for GPU acceleration)
- FFmpeg (for audio processing)

### 4.2. Setup

```bash
# From the repository root, create a conda environment
conda create -n dialog python=3.10
conda activate dialog

# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
pip install -r requirements.txt
python -m pip install -e .
```

### 4.3. Environment Variables

Create a `.env` file with your API keys:

```env
# Hugging Face (for diarization models)
HF_TOKEN=your_huggingface_token

# Google Cloud (for Chirp ASR)
GOOGLE_APPLICATION_CREDENTIALS=data/credentials/service-account.json
GOOGLE_PROJECT_ID=your-project-id

# Azure Speech (optional)
AZURE_SPEECH_KEY=your_azure_key
AZURE_SPEECH_REGION=eastus

# AWS Comprehend (for PII detection)
AWS_ACCESS_KEY_ID=your_aws_key
AWS_SECRET_ACCESS_KEY=your_aws_secret
AWS_DEFAULT_REGION=us-east-1

# Google AI (for Gemini PII extraction)
GOOGLE_API_KEY=your_gemini_api_key
```

---

## 5. Input data

Use your own recordings under `data/audio/<session_id>/` or try the
[public AMI meeting clips](examples/README.md). Reference transcripts and
gold labels are only needed to evaluate accuracy.

---

## 6. Usage

### 6.1. CLI Commands

For Faster-Whisper, `--model-dir` selects a prepared CTranslate2 model and
enables word timestamps. Alternatively, use `--model-size large-v2` for the
research settings with voice activity detection and segment timestamps.

```bash
# Faster-Whisper Large-v3 on CPU, using the prepared AMI clips
python -m dialog_deid.cli.main asr faster-whisper \
    --input-dir data/ami-example/clips \
    --output-dir data/transcript_faster_whisper \
    --model-dir data/ami-example/large-v3 \
    --device cpu --compute-type int8

# ASR with WhisperX
python -m dialog_deid.cli.main asr whisperx \
    --input-dir data/audio \
    --output-dir data/transcript_whisperx \
    --model-size large-v2

# ASR with Azure Speech
python -m dialog_deid.cli.main asr azure \
    --input-dir data/audio \
    --output-dir data/transcript_azure

# ASR with Google Chirp
python -m dialog_deid.cli.main asr chirp \
    --input-dir data/audio \
    --output-dir data/transcript_chirp \
    --project-id my-gcp-project

# Speaker Diarization
python -m dialog_deid.cli.main diarize \
    --input-dir data/audio \
    --transcript-dir data/transcript_whisperx \
    --output-dir data/diar_whisperx

# Role Mapping
python -m dialog_deid.cli.main role-map \
    --input-dir data/diar_whisperx \
    --output-dir data/role_mapped

# PII Extraction (choose: gemini, presidio, or aws)
python -m dialog_deid.cli.main pii extract \
    --input-dir data/role_mapped \
    --output-dir data/pii_annotations \
    -m presidio

# PII Redaction
python -m dialog_deid.cli.main pii redact \
    --input-dir data/pii_annotations \
    --output-dir data/pii_redacted
```

### 6.2. Choose roles for your conversation

By default, `role-map` uses `S1` for the interviewer and `S2` for the
interviewee. Repeat `--role` to supply your own labels:

```bash
python -m dialog_deid.cli.main role-map -i data/diar_whisperx -o data/lesson_roles \
    --role teacher --role student
```

Or configure the mapper in Python:

```python
from dialog_deid.processors import LLMRoleMapper

mapper = LLMRoleMapper(roles=["agent", "customer"])
roles = mapper.map_roles(dialogue)  # A diarized Transcript
mapped = mapper.apply_mapping(dialogue, roles)
```

Role mapping replaces speaker labels with roles and saves the original
speaker-to-role assignments in `role_mapping`. Speakers sharing a role will
be grouped together. To keep individual speakers, skip `role-map` and pass
`data/diar_whisperx` directly to `pii extract`.

---

## 7. End-to-End Python Examples

Both examples accept a WAV path or use the same public AMI clip by default.
Run the setup for your [execution mode](#execution-modes) first.

### Isolated: let the pipeline call each backend

After [isolated setup](examples/README.md#isolated-pipeline), run
`python examples/06_isolated.py` or access both outputs in Python:

```python
from dialog_deid import Pipeline

pipeline = Pipeline.from_config("offline")
result = pipeline.run("data/ami-example/clips/EN2002b.wav")
redacted = result.transcript
features = result.features
```

### Direct: call each processor yourself

After [direct setup](examples/README.md#direct-pipeline), run:

```bash
python examples/05_full_pipeline.py
```

The [complete script](examples/05_full_pipeline.py) initializes the processors
once, then makes these calls for each recording:

```python
transcript = asr.transcribe(audio)
dialogue = diarizer.process(audio, transcript=transcript)
redacted = redactor.redact(dialogue, detector)
features = stanza.extract(redacted)
```

The script saves a redacted transcript and a feature summary in `data/ami-example/output/`.
Each speaker has `word_count`, `unique_lemmas`, `pos_counts` and
`mean_dependency_distance`. Stanza removes redaction markers before parsing
each segment separately, so dependencies never cross speaker boundaries.
Speaker IDs are local to each meeting.

---

## 8. Expected Directory Layout for the File-Based CLI

The individual CLI commands use the following layout. Examples 05 and 06
do not create these intermediate directories.

```
data/
├── audio/                               # [INPUT] Recordings
│   └── <session_id>/*.wav
│
├── transcript_whisperx/                 # [asr whisperx] WhisperX outputs
│   └── <session_id>/
│       └── *.json
│
├── diar_whisperx/                       # [diarize] Diarized transcripts
│   └── <session_id>/
│       └── *.json
│
├── role_mapped/                         # [role-map] Optional role-labeled transcripts
│   └── <session_id>/
│       └── *.json
│
├── pii_annotations/                     # [pii extract] PII entity annotations
│   └── <session_id>/
│       └── *.jsonl
│
└── pii_redacted/                        # [pii redact] Redacted transcripts
    └── <session_id>/
        └── *.json
```

---

## 9. Evaluation

### 9.1. Diarization Metrics: DER / sWER / QTP-F1 (paper recipe)

The evaluation recipe from the paper — DER, aggregate WER (computed after
removing filled pauses), speaker-attributed sWER (permutation-invariant
Hungarian stream alignment), and QTP-F1 (preservation of negation,
modality/uncertainty, and temporal cues per speaker stream) — runs with a
single command on any pair of transcript directories:

```bash
python -m dialog_deid.evaluation.diarization_metrics \
    --ref-dir data/references \
    --hyp-dir data/diar_whisperx \
    --output results/diarization_metrics_whisperx.json
```

The terminal uses numbered session labels. The local JSON report retains the
original session keys and includes corpus means with bootstrap 95% intervals.
Example with synthetic scores:

```
Session                   DER      WER     sWER   QTP-F1
---------------------------------------------------------
SESSION_001            10.00%    8.00%   12.00%    0.900
SESSION_002            15.00%   12.00%   18.00%    0.800
```

sWER and per-stream QTP-F1 need speaker labels on both reference and hypothesis
segments (i.e. run diarization first); sessions without them report WER only,
and DER is skipped if pyannote is not installed (`--skip-der` to silence). The
underlying functions (`compute_wer`, `compute_swer`, `compute_qtp`) are
importable from `dialog_deid.evaluation.eval_metrics` for programmatic use.

### 9.2. ASR Quality (WER only)

```bash
python -m dialog_deid.evaluation.asr_metrics \
    --hyp-dir data/transcript_whisperx \
    --ref-dir data/references
```

### 9.3. Role Mapping (Accuracy)

```bash
python -m dialog_deid.evaluation.role_metrics \
    --pred-dir data/role_mapped \
    --gold-labels data/labels/role_labels.json
```

### 9.4. PII Detection (F1)

```bash
python -m dialog_deid.evaluation.pii_metrics \
    --pred-dir data/pii_annotations \
    --gold-labels data/labels/pii_gold.jsonl
```

---

## 10. Results

Published results (Interspeech 2026 paper) are documented table-by-table in
[`experiments/interspeech2026/README.md`](experiments/interspeech2026/README.md).

---

## 11. Privacy & Ethics

- Keep recordings, transcripts, labels and per-session results under `data/`.
- Before sharing a release, run `python scripts/check_privacy.py` from the
  repository root. It checks tracked and non-ignored files for common privacy
  risks. Use `--staged` to check the full Git index before committing.
- Review generated outputs separately. Local reports can contain session IDs,
  and the transcription-only example prints unredacted speech.
- Review redacted text before sharing. Automatic detection can miss identifying details.
- Follow the consent, data-use and ethics requirements for your recordings.

---

## 12. Contributing

We welcome contributions:

**Core Pipeline**
Add new models, fine-tune existing ones, or extend prompts and LLMs.
- 🔧 New ASR, diarization, or PII detection backends
- Configurable dialogue roles and linguistic features
- 🌐 Multilingual and language identification support

**Quality & Docs**
- 🐛 Bug reports and fixes
- 📚 Documentation improvements
- 📊 New evaluation metrics and dataset samples

For major changes, please open an issue first to discuss design alignment.

---

## 13. License

This project is licensed under the [MIT License](https://opensource.org/licenses/MIT).

---

## 14. Acknowledgments

- [WhisperX](https://github.com/m-bain/whisperx) for ASR with word-level alignment
- [PyAnnote](https://github.com/pyannote/pyannote-audio) for speaker diarization
- [Microsoft Presidio](https://github.com/microsoft/presidio) for PII detection
- [Hugging Face Transformers](https://github.com/huggingface/transformers) for speech and language models
