# AMI Meeting Corpus: usage guide

The [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) is the **open**
dataset used in the paper. Because the clinical benchmark is access-controlled, AMI
serves as a public, overlap-rich attribution stress test: multi-party meetings with
fragmented turns and overlapping speech (Table 1, AMI-IHM and AMI-SDM blocks).

No manual download is needed — the evaluation script streams the
[Hugging Face AMI (Kaldi) release](https://huggingface.co/datasets/edinburghcstr/ami)
(`edinburghcstr/ami`, test split), which provides transcripts, timestamps, and
reference `speaker_id` per segment.

## 1. Conditions

| Config | Microphone | Used for |
|--------|------------|----------|
| `ihm` | Individual headset mic (close-talking) | Main AMI evaluation — 16 test meetings |
| `sdm` | Single distant mic (far-field) | Degradation comparison — 5-meeting anchor subset, paired with the same IHM meetings |

## 2. Paper protocol

For each meeting, only the **5:00–15:00 window** (300–900 s) is evaluated:

1. All reference segments overlapping the window are collected per meeting.
2. A **timeline-preserving mixture waveform** is reconstructed by placing each
   segment's audio at its true offset and mixing overlaps (so the ASR input has
   realistic overlapping speech).
3. The mixture is transcribed by the chosen ASR backend, diarized with
   **pyannote/speaker-diarization-3.1** (fixed across all experiments; needs `HF_TOKEN`),
   and scored.

Reconstructed mixtures are cached as
`<MEETING_ID>_<ihm|sdm>_300_900.wav` in `--output-dir`
(kept under `data/ami_audio_windows/` in this repo, gitignored).

Metrics per meeting: **WER** (pooled transcript), **sWER** (speaker-attributed WER
after Hungarian time-overlap mapping between diarized and reference speakers), and
**QTP-F1_spk** (cue preservation per speaker stream). Text normalization removes
bracketed annotations and filled pauses before WER, matching the paper.

## 3. Running the evaluation

```bash
# Quick WER test: one meeting without diarization
python experiments/interspeech2026/run.py table1 --dataset ami \
    --asr whisperx --condition ihm --n-meetings 1 --skip-diarization

# Full protocol: 16 IHM meetings and 5 paired SDM meetings
python experiments/interspeech2026/run.py table1 --dataset ami --asr whisperx --condition both

# Cloud backends (need credentials in .env)
python experiments/interspeech2026/run.py table1 --dataset ami --asr aws
python experiments/interspeech2026/run.py table1 --dataset ami --asr azure
python experiments/interspeech2026/run.py table1 --dataset ami --asr long
```

Useful flags: `--n-meetings N` (subset), `--model` (e.g. `large-v2`), `--device cpu`,
`--skip-diarization` (WER only).

## 4. Outputs

Per-meeting results and the final summary (mean ± bootstrap 95% CI for WER, sWER,
QTP-F1_spk) are **printed to stdout** — redirect to a file to keep them, e.g.:

```bash
python experiments/interspeech2026/run.py table1 --dataset ami --asr aws --condition ihm \
    --output-dir data/ami_audio_windows | tee data/ami_aws_ihm.log
```

(The final paper runs were not archived this way — see the provenance notes in
[`experiments/interspeech2026/README.md`](../experiments/interspeech2026/README.md).)

## 5. Cost note

Cloud backends are billed per audio minute: the full IHM protocol is 16 meetings ×
10 min = 160 min per backend (plus 50 min for SDM). That is why the paper evaluates
SDM on a 5-meeting anchor subset.

## License

AMI is distributed under **CC BY 4.0** — free to use with attribution.
