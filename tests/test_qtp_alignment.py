
import unittest

from dialog_deid.evaluation.eval_metrics import (
    extract_cue_set,
    compute_qtp_set,
    compute_qtp,
    normalize_text
)
# Note: After modification, we expect these to be extract_cue_set and compute_qtp_set
# For now, I'll write the test towards the NEW API I intend to create,
# so this script will fail until I update the code.

class TestQTPAlignment(unittest.TestCase):

    def test_normalization(self):
        """Test text normalization matches expectations."""
        text = "I don't think so... maybe?"
        # expected: "i don't think so maybe" (punctuation removed except apostrophe)
        norm = normalize_text(text)
        self.assertEqual(norm, "i don't think so maybe")

    def test_cue_extraction_set_behavior(self):
        """Test that extraction returns a SET of unique cue types, not occurrences."""
        # Using the NEW function name I plan to implement: extract_cue_set
        # If I can't import it yet, I will fail.
        from dialog_deid.evaluation.eval_metrics import extract_cue_set

        text = "no no no maybe maybe"
        cues = extract_cue_set(text)

        # Should contain "no" (NEGATION) and "maybe" (MODALITY)
        # The values should be the dictionary keys or canonical forms
        # Let's assume it returns a set of canonical strings
        self.assertIsInstance(cues, set)
        self.assertIn("no", cues)
        self.assertIn("maybe", cues)
        self.assertEqual(len(cues), 2) # Unique types only

    def test_multiword_extraction(self):
        from dialog_deid.evaluation.eval_metrics import extract_cue_set
        text = "i think that last week was good"
        cues = extract_cue_set(text)
        self.assertIn("i think", cues)
        self.assertIn("last week", cues)

    def test_qtp_logic_empty_empty(self):
        """Ref empty, Hyp empty -> 1.0"""
        from dialog_deid.evaluation.eval_metrics import compute_qtp_set
        ref = set()
        hyp = set()
        score = compute_qtp_set(ref, hyp)
        self.assertEqual(score, 1.0)

    def test_qtp_logic_empty_ref(self):
        """Ref empty, Hyp non-empty -> 0.0"""
        from dialog_deid.evaluation.eval_metrics import compute_qtp_set
        ref = set()
        hyp = {"no"}
        score = compute_qtp_set(ref, hyp)
        self.assertEqual(score, 0.0)

    def test_qtp_logic_empty_hyp(self):
        """Ref non-empty, Hyp empty -> 0.0"""
        from dialog_deid.evaluation.eval_metrics import compute_qtp_set
        ref = {"no"}
        hyp = set()
        score = compute_qtp_set(ref, hyp)
        self.assertEqual(score, 0.0)

    def test_qtp_logic_partial_match(self):
        """Standard F1 calculation"""
        from dialog_deid.evaluation.eval_metrics import compute_qtp_set
        ref = {"no", "maybe", "last week"}
        hyp = {"no", "maybe"}

        # TP = 2 ("no", "maybe")
        # FP = 0
        # FN = 1 ("last week")
        # Prec = 2/2 = 1.0
        # Rec = 2/3 = 0.666...
        # F1 = 2 * 1 * 0.666 / 1.666 = 0.8

        score = compute_qtp_set(ref, hyp)
        self.assertAlmostEqual(score, 0.8)

if __name__ == '__main__':
    unittest.main()
