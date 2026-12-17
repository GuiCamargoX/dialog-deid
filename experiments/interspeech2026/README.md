# Reproduce the Interspeech 2026 experiments

Oliveira et al. **[DIALOG DeID: Role and Privacy Aware Transcription for Clinical Interviews Beyond WER](https://www.isca-archive.org/interspeech_2026/oliveira26_interspeech.pdf)**, pp. 2002–2006. [BibTeX](../../README.md#citation)

**Start with Table 1 on public AMI audio.** You can test transcription without
clinical data, cloud credentials or a GPU. To learn the pipeline on a shorter
45-second clip, use the [beginner examples](../../examples/README.md).

## First run

Run from the repository root. List the experiments with Python alone:

```bash
python experiments/interspeech2026/run.py --help
```

For audio, use a separate Python 3.11 environment with FFmpeg installed.
The first run downloads WhisperX models and streams public meeting data.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/interspeech2026/requirements-audio.txt
python experiments/interspeech2026/run.py table1 --dataset ami \
    --condition ihm --n-meetings 1 --skip-diarization
```

Look for **WER** (word error rate) in the terminal. This checks one 10-minute
window on CPU. [Enable speaker scoring](table1_asr_performance/README.md)
for the full comparison. For **prepared transcripts only**, install
`python -m pip install -r experiments/interspeech2026/requirements.txt` instead.

## Choose a result

Each guide lists inputs, commands, outputs and numbers from page 2005.
Run any experiment independently except Table 3, which needs session scores.

| Paper | Question | What you need |
|---|---|---|
| [Table 1](table1_asr_performance/README.md) | Were the words, speakers and cues preserved? | Public AMI or restricted PSYCHS transcripts |
| [Table 2](table2_time_compression/README.md) | How much does the transcript change at 1.5× speed? | WAV files |
| [Table 3](table3_metric_correlation/README.md) | Do the three metrics move together? | Table 1 PSYCHS scores |
| [Table 4](table4_meaning_preservation/README.md) | How often are cues or negations dropped? | PSYCHS reference, Amazon and WhisperX text |
| [Table 5](table5_deidentification/README.md) | How well are names, dates and locations detected? | Gold and predicted PII spans |
| [Section 5](clinical_utility/README.md) | Can text features predict symptom scores? | 11 scored, de-identified sessions |

Add `--help` to a command for options. The scripts inside each folder can
also run directly. Outputs default to ignored `data/` directories.

## What can be reproduced?

The guides use the **published paper** as the comparison target. They describe
reconstructed steps explicitly. The final AMI logs and exact 57-session/system
selection are unavailable. Cloud model versions and timing can change.
[PSYCHS-Bench](../../docs/psychs-bench.md) requires controlled access; its
recordings, transcripts, labels and per-session predictions are not inputs
distributed with these instructions. Use local scoring for restricted data.

The optional cloud backends transmit audio. For **public audio**, install
the SDK for the selected backend (`boto3`, `azure-cognitiveservices-speech`
or `google-cloud-speech`) and [configure credentials](../../README.md#4-installation).
