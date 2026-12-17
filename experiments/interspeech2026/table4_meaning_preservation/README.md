# Table 4 · Meaning preservation

Use [restricted PSYCHS data](../../../docs/psychs-bench.md). For each session
provide `data/psychs-bench/transcripts/<session>/gold.json` (segment list)
and one timestamped JSON prediction under each of
`data/transcript_aws/<session>/` and `data/transcript_whisperx/<session>/`.

```bash
python experiments/interspeech2026/run.py table4
```

The audit checks cues within ±1.5 seconds and selects up to one risky
snippet and one control per session. A hard flip drops *not*, *never*,
*don't* or *didn't*. Read aggregate counts in the terminal. The review
file `data/interspeech2026/meaning_flip_audit_50.csv` contains sensitive
text and session identifiers; keep it local.

**Published:** 50 snippets from 25 sessions. Amazon dropped cues in 10 and
had 1 hard flip; WhisperX dropped cues in 12 and had 2 hard flips.
