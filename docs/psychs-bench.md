# PSYCHS-Bench: usage guide

PSYCHS-Bench is the clinical evaluation benchmark used in the DIALOG-DeID paper:
**25 English-language semi-structured psychiatric interview sessions** (10-minute
excerpts) from the AMP SCZ program, assessed with the PSYCHS questionnaire.
Gold transcripts were produced by human transcribers (TranscribeMe). **11 of the 25
sessions** additionally carry clinician-rated PSYCHS composite positive-symptom scores
(`in_basetable=TRUE` in the metadata) and are used for the clinical-utility evaluation.

> ⚠️ **Access is controlled.** The underlying data comes from AMP SCZ and is governed
> by the NIMH Data Archive; audio contains biometric identifiers and transcripts may
> contain PHI. Use only under your IRB approval and data-use agreements. Never commit
> any of it — `data/` is gitignored for this reason.

## 1. Data availability

> **Restricted dataset:** PSYCHS-Bench contains sensitive clinical interview data and is not distributed with this repository. The evaluation scripts assume authorized access to locally available data.

## 2. Directory layout and file formats

```
data/psychs-bench/
├── audio/
│   └── <session_id>/*.wav        # 16 kHz mono WAV, one 10-min excerpt per session
├── transcripts/
│   └── <session_id>/
│       ├── gold.json             # gold transcript (segments)
│       └── gold.rttm             # gold diarization (standard RTTM)
├── labels/
│   ├── role_labels.json          # speaker → role ground truth
│   ├── pii_gold.jsonl            # gold PII spans (full HIPAA-like schema)
│   └── pii_gold.narrow.jsonl     # gold PII spans after the "identifying-only" policy
└── metadata.csv                  # session metadata + clinical scores
```

### `transcripts/<session_id>/gold.json`

A JSON **list** of segments:

```json
[
  {"speaker": "S1", "start": 0.42, "end": 4.91, "text": "..."},
  {"speaker": "S2", "start": 5.10, "end": 7.33, "text": "..."}
]
```

`speaker` uses anonymous IDs (`S1`, `S2`); roles are resolved via `role_labels.json`.
`gold.rttm` carries the same turns in RTTM format for DER scoring with
`pyannote.metrics`.

### `labels/role_labels.json`

Maps each session's speaker IDs to roles. The examples use synthetic values:

```json
{"SESSION_001": {"S1": "interviewer", "S2": "interviewee"}}
```

### `labels/pii_gold.jsonl` (and `.narrow.jsonl`)

One JSON object per transcript segment:

```json
{"session_id": "SESSION_001", "segment_index": 0, "start": 0.0, "end": 2.0,
 "speaker": "S1", "text": "Hello, I am Jane.",
 "entities": [{"start_char": 12, "end_char": 16, "span_text": "Jane", "category": "NAME"}]}
```

Categories: `NAME`, `DATE`, `LOCATION`, `AGE`, `ID`, `ORG`, `OTHER` (HIPAA-like label
space). `pii_gold.narrow.jsonl` is the result of applying the paper's
"identifying-only" narrowing policy
(`experiments/interspeech2026/table5_deidentification/prepare_gold.py`) — vague dates and broad
locations are dropped. **Table 5 of the paper is scored against the narrow file.**

### `metadata.csv`

| Column | Description |
|--------|-------------|
| `participant_id` | Session/participant identifier (matches folder names) |
| `chr_group` | Clinical high-risk group |
| `r_pos` | Clinician-rated PSYCHS composite positive-symptom severity |
| `type` | Interview type |
| `audio_path` | Relative path to the session audio |
| `in_basetable` | `TRUE` for the 11 sessions with clinical scores (clinical-utility subset) |
| `p1severity` … `p5frequency` | Per-item PSYCHS severity/frequency ratings |

## 3. Running the pipeline on PSYCHS-Bench

Each stage reads the previous stage's output directory (see root README §6 for all
options). A fully **open-source** run needs only an HF token (WhisperX + pyannote +
Presidio); cloud backends need the corresponding credentials in `.env`.

```bash
# 1. ASR (open-source backend)
python -m dialog_deid.cli.main asr whisperx \
    --input-dir data/psychs-bench/audio \
    --output-dir data/transcript_whisperx --model-size large-v2

# 2. Diarization (pyannote 3.1, fixed in all paper experiments)
python -m dialog_deid.cli.main diarize \
    --input-dir data/psychs-bench/audio \
    --transcript-dir data/transcript_whisperx \
    --output-dir data/diar_whisperx

# 3. Role mapping (open-weight LLM, default google/gemma-3-1b-it)
python -m dialog_deid.cli.main role-map \
    --input-dir data/diar_whisperx --output-dir data/role_mapped

# 4. PII extraction + redaction (open-source backend)
python -m dialog_deid.cli.main pii extract \
    --input-dir data/role_mapped --output-dir data/pii_annotations_presidio -m presidio
python -m dialog_deid.cli.main pii redact \
    --input-dir data/pii_annotations_presidio --output-dir data/pii_redacted
```

## 4. Evaluating on PSYCHS-Bench (paper metrics)

```bash
# DER / WER / sWER / QTP-F1 on any ref/hyp transcript pair (general-purpose
# runner, per-session table + bootstrap 95% CIs)
python -m dialog_deid.evaluation.diarization_metrics \
    --ref-dir data/psychs-bench/transcripts \
    --hyp-dir data/diar_whisperx

# WER / sWER / QTP-F1 per backend (paper Table 1, PSYCHS block)
python experiments/interspeech2026/run.py table1 --dataset psychs --asr whisperx

# Correlations after scoring the available backends
python experiments/interspeech2026/run.py table3

# PII de-identification F1 under the identifying-only policy (paper Table 5)
python experiments/interspeech2026/run.py table5 --pred-dir data/pii_annotations_presidio

# 50-snippet meaning-flip audit (paper Table 4)
python experiments/interspeech2026/run.py table4

```

The [clinical utility experiment](../experiments/interspeech2026/clinical_utility/README.md)
uses the 11 scored sessions and requires de-identified, role-labelled transcripts.

See [`experiments/interspeech2026/README.md`](../experiments/interspeech2026/README.md)
for the published comparisons and reproduction limits.

## 5. Privacy reminders

- Keep audio and transcripts inside `data/` (gitignored); check `git status` before
  pushing anything.
- Sending transcript text to cloud APIs (AWS, Azure, Google, Gemini) transmits PHI to
  those providers — confirm this is covered by your agreements before using cloud
  backends on real sessions. The open-source path (WhisperX + pyannote + Presidio +
  local LLMs) runs entirely on your machine.
