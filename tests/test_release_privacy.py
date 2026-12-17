"""Synthetic checks for redacted outputs and release scanning."""
import json
import subprocess
import sys
from pathlib import Path
from shutil import copyfile

import pytest

from dialog_deid.processors.pii.redactor import Redactor
from dialog_deid.core.types import Segment, Transcript
from dialog_deid.processors.features.stanza import StanzaFeatureExtractor


@pytest.mark.parametrize("annotations", [[], [{}], [{"text": "different", "entities": []}]])
def test_redaction_rejects_missing_or_mismatched_detection(annotations):
    with pytest.raises(ValueError):
        Redactor().redact_segments([{"text": "Jane"}], annotations)


def test_only_redacted_tokens_still_produce_anonymous_speaker_counts():
    dialogue = Transcript(segments=[
        Segment(start=0, end=1, speaker="Jane Smith", text="[NAME]"),
        Segment(start=1, end=2, speaker="SPEAKER_00", text="[LOCATION]"),
        Segment(start=2, end=3, speaker="Jane Smith", text="[NAME]"),
    ])
    clean = dialogue.for_redaction()
    assert [s.speaker for s in clean.segments] == ["SPEAKER_01", "SPEAKER_00", "SPEAKER_01"]
    # A completely masked dialogue should not need to invoke a language model.
    features = StanzaFeatureExtractor.__new__(StanzaFeatureExtractor).extract(clean)
    assert len(features) == 2
    assert all(f["word_count"] == 0 and f["mean_dependency_distance"] is None
               for f in features.values())


@pytest.mark.parametrize("nested", [False, True])
def test_redacted_file_omits_source_and_original_words(tmp_path, nested):
    source = tmp_path / "private-input.json"
    annotations = tmp_path / "annotations.jsonl"
    line = {"text": "Hi Jane", "start": 0, "end": 1}
    source.write_text(json.dumps([dict(line, words=[{"word": "Jane"}])]))
    spans = {"entities": [{"start_char": 3, "end_char": 7, "span_text": "Jane", "category": "NAME"}]}
    if nested:
        spans = {"annotations": {"gold": spans}}
    annotations.write_text(json.dumps({**line, **spans, "segment_index": 0}))
    redactor = Redactor()
    for transcript in (redactor.process(source, annotations), redactor.process_annotations_file(annotations)):
        assert transcript.segments[0].text == "Hi [NAME]"
        serialized = json.dumps(transcript.to_dict())
        assert source.name not in serialized
        assert "Jane" not in serialized


def test_release_scan_checks_index_without_echoing_matches(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    script = tmp_path / "scripts/check_privacy.py"
    script.parent.mkdir()
    copyfile(Path(__file__).resolve().parents[1] / "scripts/check_privacy.py", script)
    sample = tmp_path / "example.md"
    values = ["/" + "home/user/private", "ZZ" + "12345", "hf_" + "x" * 25,
              "https://" + "drive.google.com/file/d/example"]
    sample.write_text("\n".join(values))
    subprocess.run(["git", "add", "example.md"], cwd=tmp_path, check=True)
    sample.write_text("SESSION_001 and public meeting EN2002b")
    subprocess.run([sys.executable, script], cwd=tmp_path, check=True)
    result = subprocess.run([sys.executable, script, "--staged"], cwd=tmp_path,
                            text=True, capture_output=True)
    assert result.returncode == 1
    assert "4 findings" in result.stdout
    assert all(value not in result.stdout + result.stderr for value in values)
