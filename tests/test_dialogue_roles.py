"""Exercise role mapping and scoring without downloading a language model."""
import csv
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from dialog_deid.cli.main import cli
from dialog_deid.core.config import RoleMappingConfig
from dialog_deid.core.types import Segment, Transcript
from dialog_deid.evaluation.cli_eval_metrics import run_evaluation, save_csv_summary
from dialog_deid.evaluation.eval_metrics import compute_qtp
from dialog_deid.evaluation.role_metrics import evaluate_role_mapping
from dialog_deid.processors import LLMRoleMapper
from dialog_deid.processors.role_mapping.llm import SpeakerRoleMapping


def dialogue():
    return Transcript(segments=[
        Segment(speaker="A", text="What should I read?", start=0, end=1),
        Segment(speaker="B", text="Read chapter two.", start=1, end=2),
    ])


def test_cli_custom_roles_round_trip_and_score(tmp_path, monkeypatch):
    source = tmp_path / "input"
    target = tmp_path / "mapped"
    dialogue().save(source / "lesson" / "clip.json")
    chain = Mock()
    expected = {"A": "student", "B": "teacher"}
    chain.invoke.return_value = SpeakerRoleMapping(mapping=[
        {"speaker_id": speaker, "role": role} for speaker, role in expected.items()
    ])
    monkeypatch.setattr(LLMRoleMapper, "_load_llm", lambda self: setattr(self, "_chain", chain))
    result = CliRunner().invoke(cli, [
        "role-map", "-i", str(source), "-o", str(target), "--role", "teacher", "--role", "student",
    ])
    assert result.exit_code == 0, result.output
    transcript = Transcript.from_json_file(target / "lesson" / "clip.json")
    assert [seg.speaker for seg in transcript.segments] == ["student", "teacher"]
    assert transcript.role_mapping == expected
    assert evaluate_role_mapping(target, {"lesson": expected})["accuracy"] == 1
    assert chain.invoke.call_args.args[0]["guidance"] == ""


def test_mapper_rejects_unknown_labels_and_missing_speakers():
    assert RoleMappingConfig().roles == ["S1", "S2"]
    with pytest.raises(ValueError):
        LLMRoleMapper(roles=["agent", " Agent "])
    mapper = LLMRoleMapper(roles=["agent", "customer"])
    mapper._llm = mapper._chain = Mock()
    for roles in [{"A": "agent"}, {"A": "agent", "B": "invented"}]:
        mapper._chain.invoke.return_value = SpeakerRoleMapping(mapping=[
            {"speaker_id": key, "role": value} for key, value in roles.items()
        ])
        with pytest.raises(ValueError):
            mapper.map_roles(dialogue())


def test_role_metrics_weight_streams_equally_and_export_csv(tmp_path):
    segments = [
        {"role": "teacher", "ref_text": "not", "hyp_text": "yes"},
        {"role": "student", "ref_text": "maybe next time", "hyp_text": "maybe next time"},
        {"role": "assistant", "ref_text": "today", "hyp_text": "today"},
    ]
    result = run_evaluation([{"segments": segments}], verbose=False)
    assert result["aggregate"]["rwer"]["mean"] == pytest.approx(1 / 3)
    assert compute_qtp(segments, mode="per_role")["avg_f1"] == pytest.approx(2 / 3)
    save_csv_summary(result, tmp_path / "report.json")
    with (tmp_path / "report.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert float(row["teacher_wer"]) == 1
    assert float(row["student_wer"]) == 0
    assert float(row["assistant_wer"]) == 0
