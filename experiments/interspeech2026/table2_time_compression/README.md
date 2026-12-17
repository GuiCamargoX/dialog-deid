# Table 2 · Time compression

Use the [audio environment](../README.md#first-run). Put WAV files with unique
names in `data/audio_trim/`. For a public test, point `--input-dir` at the
clips prepared by the [examples](../../../examples/README.md).

```bash
python experiments/interspeech2026/run.py table2 --models whisperx --input-dir data/audio_trim
```

The default uses up to 55 seconds per file and compares 1.5× audio with
the **same backend's 1× transcript**, not human labels. RTF is processing
time divided by original duration. Find audio and `results.csv` under
`data/interspeech2026/table2/`. Use separate `--output-dir` paths for separate runs.
For public audio, `--models whisperx,aws,azure,long` runs the four configured backends.

| Published backend | RTF | Relative WER (%) |
|---|---:|---:|
| WhisperX | 0.06 | 20.00 |
| Amazon | 0.18 | 12.29 |
| Azure | 0.29 | 29.31 |
| Google Long | 0.39 | 26.32 |

The paper does not identify the exact audio fixture. A new run
tests the method; hardware, audio and backend versions affect the numbers.
