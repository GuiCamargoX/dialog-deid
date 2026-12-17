"""Tests for the paper evaluation recipe: WER (paper protocol), sWER, QTP-F1."""

import json
import unittest
from pathlib import Path

from dialog_deid.evaluation.eval_metrics import compute_wer, compute_swer
from dialog_deid.evaluation.diarization_metrics import (
    discover_sessions,
    evaluate_session_dirs,
    bootstrap_ci,
)


class TestPaperWER(unittest.TestCase):

    def test_filled_pauses_removed_by_default(self):
        """Paper protocol: 'um'/'uh' must not count as errors."""
        res = compute_wer("um hello uh world", "hello world")
        self.assertEqual(res["wer"], 0.0)

    def test_filled_pauses_kept_when_disabled(self):
        res = compute_wer("um hello uh world", "hello world", remove_fillers=False)
        self.assertGreater(res["wer"], 0.0)

    def test_bracketed_annotations_removed(self):
        res = compute_wer("[laughter] hello world [inaudible]", "hello world")
        self.assertEqual(res["wer"], 0.0)

    def test_plain_wer_unchanged(self):
        res = compute_wer("the cat sat", "the dog sat")
        self.assertAlmostEqual(res["wer"], 1 / 3)


class TestSWER(unittest.TestCase):

    def _ref(self):
        return [
            {"speaker": "A", "start": 0.0, "end": 2.0, "text": "good morning everyone"},
            {"speaker": "B", "start": 2.0, "end": 4.0, "text": "thank you doctor"},
        ]

    def test_permutation_invariance(self):
        """Arbitrary hypothesis speaker labels must not matter (Hungarian on time overlap)."""
        hyp = [
            {"speaker": "SPK_7", "start": 0.0, "end": 2.0, "text": "good morning everyone"},
            {"speaker": "SPK_3", "start": 2.0, "end": 4.0, "text": "thank you doctor"},
        ]
        res = compute_swer(self._ref(), hyp)
        self.assertEqual(res["swer"], 0.0)

    def test_misattribution_penalized(self):
        """Same pooled words, wrong attribution: WER stays 0 but sWER > 0."""
        hyp = [
            {"speaker": "X", "start": 0.0, "end": 2.0, "text": "good morning everyone"},
            {"speaker": "X", "start": 2.0, "end": 4.0, "text": "thank you doctor"},
        ]
        pooled_wer = compute_wer(
            "good morning everyone thank you doctor",
            "good morning everyone thank you doctor",
        )["wer"]
        res = compute_swer(self._ref(), hyp)
        self.assertEqual(pooled_wer, 0.0)
        self.assertGreater(res["swer"], 0.0)


class TestSessionEvaluation(unittest.TestCase):

    def test_cue_drop_lowers_qtp_but_not_only_wer(self):
        """Dropping 'not' is one word of WER but a full negation-cue loss."""
        ref = [{"speaker": "A", "start": 0.0, "end": 3.0, "text": "i did not sleep well"}]
        hyp = [{"speaker": "A", "start": 0.0, "end": 3.0, "text": "i did sleep well"}]
        res = evaluate_session_dirs(ref, hyp)
        self.assertAlmostEqual(res["wer"], 1 / 5)
        self.assertEqual(res["qtp_f1_overall"], 0.0)
        self.assertEqual(res["qtp_f1_stream"], 0.0)

    def test_no_speakers_reports_wer_only(self):
        ref = [{"text": "hello world"}]
        hyp = [{"text": "hello world"}]
        res = evaluate_session_dirs(ref, hyp)
        self.assertEqual(res["wer"], 0.0)
        self.assertIsNone(res["swer"])
        self.assertIsNone(res["qtp_f1_stream"])


class TestDiscovery(unittest.TestCase):

    def test_both_layouts(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ref_dir, hyp_dir = tmp / "ref", tmp / "hyp"
            # ref: session-dir layout with gold.json
            (ref_dir / "S1").mkdir(parents=True)
            (ref_dir / "S1" / "gold.json").write_text(json.dumps([{"text": "hi"}]))
            # hyp: flat file layout
            hyp_dir.mkdir()
            (hyp_dir / "S1.json").write_text(json.dumps([{"text": "hi"}]))

            sessions = discover_sessions(ref_dir, hyp_dir)
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0][0], "S1")

    def test_unmatched_sessions_skipped(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ref_dir, hyp_dir = tmp / "ref", tmp / "hyp"
            (ref_dir / "S1").mkdir(parents=True)
            (ref_dir / "S1" / "gold.json").write_text(json.dumps([{"text": "hi"}]))
            hyp_dir.mkdir()
            self.assertEqual(discover_sessions(ref_dir, hyp_dir), [])


class TestBootstrap(unittest.TestCase):

    def test_mean_and_ci_bracket(self):
        mean, lo, hi = bootstrap_ci([0.1, 0.2, 0.3], seed=0)
        self.assertAlmostEqual(mean, 0.2)
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)

    def test_none_values_ignored(self):
        mean, _, _ = bootstrap_ci([0.5, None, 0.5])
        self.assertEqual(mean, 0.5)


if __name__ == "__main__":
    unittest.main()
