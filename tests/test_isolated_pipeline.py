"""Exercise the orchestration boundary without loading model libraries."""
import json
import subprocess
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from dialog_deid.cli.main import cli
from dialog_deid.core.types import Segment, Transcript
from dialog_deid import Pipeline, StageError


@pytest.fixture
def workers(tmp_path, monkeypatch):
    monkeypatch.setenv("DIALOG_DEID_ENVS", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "synthetic")
    for name in ("whisperx", "presidio", "role-mapping", "stanza"):
        python = tmp_path / name / "bin/python"
        python.parent.mkdir(parents=True)
        python.touch()
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    return run


def dialogue():
    return Transcript(segments=[
        Segment(start=0, end=1, speaker="A", text="Jane"),
        Segment(start=1, end=2, speaker="B", text="Hello"),
    ], session_id="private")


def response(name, result):
    return subprocess.CompletedProcess([], 0, stdout=json.dumps({"processor": name, "result": result}))


@pytest.mark.parametrize("stages", [
    [], ["stanza"], ["stanza", "presidio"], ["presidio", "pyannote", "stanza"],
    ["presidio", "presidio"], [{"processor": "presidio", "required": False}],
    [{"processor": "stanza", "device": "cuda"}],
    ["faster-whisper", "whisperx"], ["role-mapping"], ["role-mapping", "presidio"],
    ["presidio", {"processor": "role-mapping", "roles": ["A", "a"]}],
])
def test_invalid_recipe_fails_before_processing(stages):
    with pytest.raises(ValueError):
        Pipeline(stages)


def test_redact_everyone_before_selecting_speaker(workers):
    clean = dialogue().to_dict()["segments"]
    clean[0]["text"] = "[NAME]"
    workers.side_effect = [
        response("presidio", {"segments": clean}),
        response("stanza", {"A": {"word_count": 0}}),
    ]
    pipeline = Pipeline(["presidio", {"processor": "stanza", "speakers": ["A"]}])
    result = pipeline.run(transcript=dialogue())
    assert result.redacted and len(result.transcript.segments) == 2
    assert result.features["A"]["word_count"] == 0
    first, second = workers.call_args_list
    assert len(json.loads(first.kwargs["input"])["transcript"]["segments"]) == 2
    assert b"private" not in first.kwargs["input"]
    assert json.loads(second.kwargs["input"])["transcript"] == {"segments": clean[:1]}
    for call in workers.call_args_list:
        assert call.args[0][:2] == ["unshare", "-Urn"]
        assert "HF_TOKEN" not in call.kwargs["env"]
        assert call.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert call.kwargs["stderr"] == subprocess.DEVNULL


def test_presidio_input_strips_names_word_tokens_and_source_metadata(workers):
    segment = Segment(start=0, end=1, text="Hello", speaker="Jane Smith", words=[{"word": "raw"}])
    source = Transcript(segments=[segment], audio_path="source.wav", session_id="private")
    expected = {"segments": [{"start": 0, "end": 1, "text": "Hello", "speaker": "SPEAKER_00"}]}
    workers.return_value = response("presidio", expected)
    result = Pipeline(["presidio"]).run(transcript=source)
    assert json.loads(workers.call_args.kwargs["input"])["transcript"] == expected
    assert result.transcript.to_dict() == expected
    assert source.segments[0].speaker == "Jane Smith"


@pytest.mark.parametrize("failure", [
    subprocess.CalledProcessError(1, [], stderr=b"Jane"),
    subprocess.TimeoutExpired([], 1, output=b"Jane"),
    subprocess.CompletedProcess([], 0, stdout=b"Jane"),
    response("presidio", {"segments": []}),
    response("presidio", dialogue().to_dict()),
    response("pyannote", dialogue().to_dict()),
])
def test_redaction_failure_never_reaches_stanza_or_logs(workers, failure, capsys):
    workers.side_effect = [failure]
    with pytest.raises(StageError) as error:
        Pipeline(["presidio", "stanza"]).run(transcript=dialogue())
    assert workers.call_count == 1
    assert "Jane" not in str(error.value) + "".join(capsys.readouterr())


def test_install_transcription_alone_from_cache(workers):
    out = CliRunner().invoke(cli, ["install", "--pipeline", "transcription", "--offline"])
    assert out.exit_code == 0, out.output
    workers.assert_called_once()
    command = workers.call_args.args[0]
    assert "--offline" in command and "--locked" in command
    assert workers.call_args.kwargs["env"]["UV_PROJECT_ENVIRONMENT"].endswith("/faster-whisper")


def test_role_selection_only_sees_redacted_dialogue(workers):
    clean = dialogue().to_dict()["segments"]
    clean[0]["text"] = "[NAME]"
    mapped = [dict(s, speaker=role) for s, role in zip(clean, ["host", "guest"])]
    workers.side_effect = [
        response("presidio", {"segments": clean}),
        response("role-mapping", {"segments": mapped}),
        response("stanza", {"guest": {"word_count": 1}}),
    ]
    result = Pipeline([
        "presidio", {"processor": "role-mapping", "roles": ["host", "guest"]},
        {"processor": "stanza", "speakers": ["guest"]},
    ]).run(transcript=dialogue())
    assert result.redacted and result.features["guest"]["word_count"] == 1
    _, roles, features = workers.call_args_list
    assert json.loads(roles.kwargs["input"])["transcript"] == {"segments": clean}
    assert json.loads(features.kwargs["input"])["transcript"] == {"segments": mapped[1:]}


def test_role_worker_cannot_replace_redacted_text(workers):
    raw = dialogue().to_dict()["segments"]
    clean = [dict(raw[0], text="[NAME]"), raw[1]]
    workers.side_effect = [
        response("presidio", {"segments": clean}),
        response("role-mapping", {"segments": raw}),
    ]
    with pytest.raises(StageError):
        Pipeline(["presidio", {"processor": "role-mapping", "roles": ["A", "B"]},
                  "stanza"]).run(transcript=dialogue())
    assert workers.call_count == 2


def test_whisperx_receives_audio_only_in_asr_worker(workers, tmp_path):
    audio = tmp_path / "input.wav"
    audio.touch()
    workers.side_effect = [
        response("whisperx", dialogue().to_dict()),
        response("presidio", {"segments": dialogue().to_dict()["segments"]}),
    ]
    Pipeline(["whisperx", "presidio"]).run(audio)
    asr, pii = workers.call_args_list
    assert json.loads(asr.kwargs["input"])["audio"] == str(audio)
    assert json.loads(pii.kwargs["input"])["audio"] is None
