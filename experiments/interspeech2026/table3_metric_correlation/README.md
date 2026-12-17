# Table 3 · Metric correlations

Run [Table 1 on PSYCHS](../table1_asr_performance/README.md) for each
available backend, then:

```bash
python experiments/interspeech2026/run.py table3
```

This reconstructed analysis pools every row in `data/interspeech2026/table1/*.csv`
(`wer,swer,qtp_role`, one file per system). Use `--input-dir` for a different
set. Check the printed sample count: the paper used **57 session × system pairs**.
The original pair list is unavailable; the script does not truncate to 57.

| Published pair | Spearman ρ | Pearson r |
|---|---:|---:|
| WER / sWER | +0.55 | +0.48 |
| WER / role cue F1 | −0.24 | −0.19 |
| sWER / role cue F1 | +0.08 | +0.12 |

These are descriptive correlations because sessions repeat across systems.
