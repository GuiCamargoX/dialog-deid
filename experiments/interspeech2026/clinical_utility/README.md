# Section 5 · Clinical utility

The paper reports this analysis in the results text. Use
`data/psychs-bench/metadata.csv` with `participant_id`, `type`, `r_pos` and
`in_basetable`. Prepare **de-identified, role-labelled** transcripts under
`data/pii_redacted/<participant_id>/` with the interview type in the JSON
filename. [Preparation steps](../../../docs/psychs-bench.md).

```bash
python experiments/interspeech2026/run.py clinical
```

Use `--metadata` and `--transcripts` to override paths. The ridge model
predicts one held-out session at a time from word and lexical cue counts.
Compare the bootstrap means in `data/interspeech2026/clinical_utility_loso.json`
with the published 11-session result: **RMSE 3.84, CCC 0.44, Spearman ρ 0.53**.
This feasibility analysis requires already-redacted inputs.
