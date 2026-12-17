# Table 1 · Transcription and attribution

[Setup](../README.md#first-run) · [AMI protocol](../../../docs/ami.md) · [PSYCHS data](../../../docs/psychs-bench.md)

**AMI.** Accept the terms for [pyannote 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
and [segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0).
Set `HF_TOKEN` in `.env`. Start with one meeting, then run both conditions:

```bash
python experiments/interspeech2026/run.py table1 --dataset ami --asr whisperx --condition ihm --n-meetings 1
python experiments/interspeech2026/run.py table1 --dataset ami --asr whisperx --condition both
```

The full run mixes the 05:00–15:00 windows of 16 headset meetings (IHM)
and 5 paired distant-microphone meetings (SDM) in `data/ami_audio_windows/`.
The terminal shows per-meeting scores and bootstrap 95% intervals.
Backend names: `whisperx`, `aws`, `azure`, `long` (Google STT).

**PSYCHS.** Prepare one reference `data/psychs-bench/transcripts/<session>/gold.json`
and one pyannote-attributed `data/diar_<asr>/<session>/*.json` per session.
Use a list of segments or `{"segments": [...]}` with `start`, `end`, `text`
and `role` or `speaker`. For the paper's role comparison use two role streams;
anonymous speaker labels are equivalent only for a one-to-one speaker/role mapping.

```bash
python experiments/interspeech2026/run.py table1 --dataset psychs --asr whisperx
```

Repeat for each prepared backend. `--hyp-dir` overrides the prediction folder.
Only matched sessions are scored. Each run replaces `data/interspeech2026/table1/<asr>.csv`
with one row per match for [Table 3](../table3_metric_correlation/README.md).

**Published WhisperX comparison** (means):

| Dataset | Word error | Attributed word error | Cue F1 |
|---|---:|---:|---:|
| PSYCHS | 17.4% | 36.9% | 0.86 |
| IHM | 25.8% | 46.0% | 0.76 |
| SDM | 38.9% | 52.6% | 0.73 |

This reconstruction uses Hungarian time-overlap matching, removes filled
pauses for WER and uses the cue list in footnote 5 for both datasets. Earlier
scripts used different cue lists. The original full AMI logs were not retained.
