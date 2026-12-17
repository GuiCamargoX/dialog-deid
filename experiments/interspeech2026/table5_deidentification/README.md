# Table 5 · De-identification

Provide [gold annotations](../../../docs/psychs-bench.md) in
`data/psychs-bench/labels/pii_gold.jsonl` and model predictions in
`data/pii_annotations_presidio/<session>/*.jsonl`. Include a row for every
scored segment, even if `entities` is empty. Match by `session_id` and
`segment_index`. Missing predictions count as empty predictions, so their
gold entities are false negatives. Duplicate segment keys are rejected.

```bash
python experiments/interspeech2026/run.py table5
```

Use `--gold` or `--pred-dir` to change inputs. The command narrows dates
and locations in both sets to identifying mentions, runs the
[span scorer](../../../src/dialog_deid/evaluation/pii_metrics.py), prints precision, recall
and F1, then removes temporary files. Compare matched segment counts before
comparing backends.

| Published F1 | Presidio | AWS-PII | gpt-oss-120b |
|---|---:|---:|---:|
| Names | 88.0% | 85.9% | 69.6% |
| Dates | 96.6% | 83.3% | 52.6% |
| Locations | 80.0% | 66.7% | 28.6% |
