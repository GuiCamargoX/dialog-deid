"""Protect both the research and local CLI recipes without loading model weights."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from dialog_deid.cli.main import cli
from dialog_deid.processors.asr import faster_whisper


@pytest.mark.parametrize("local", [False, True])
def test_faster_whisper_modes(tmp_path, monkeypatch, local):
    audio = tmp_path / "session"
    audio.mkdir()
    (audio / "clip.wav").touch()
    out = tmp_path / "output"
    engine = Mock()
    engine.WhisperModel.return_value.transcribe.return_value = (
        [], SimpleNamespace(language="en", duration=1.0)
    )
    monkeypatch.setattr(faster_whisper, "faster_whisper", engine)
    args = ["asr", "faster-whisper", "-i", str(audio), "-o", str(out)]
    if local:
        model = tmp_path / "large-v3"
        model.mkdir()
        (model / "model.bin").touch()
        (model / "tokenizer.json").touch()
        args.extend(["--model-dir", str(model)])
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert str(tmp_path) not in result.output
    assert "clip.wav" not in result.output
    load = engine.WhisperModel.call_args
    assert load.kwargs["local_files_only"] is local
    options = engine.WhisperModel.return_value.transcribe.call_args.kwargs
    assert options["word_timestamps"] is local
    transcript = json.loads((out / "session/clip.json").read_text())
    if local:
        assert load.args == (str(model),)
        assert load.kwargs["compute_type"] == "int8_float16"
        assert not options.get("vad_filter")
        assert transcript["model"] == "faster-whisper-large-v3"
        assert "audio_path" not in transcript
    else:
        assert load.args == ("Systran/faster-whisper-large-v2",)
        assert options["vad_filter"] and options["temperature"] == 0.0
        assert transcript["audio_path"] == str(audio / "clip.wav")


def test_local_model_requires_local_tokenizer(tmp_path):
    (tmp_path / "model.bin").touch()
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        faster_whisper.FasterWhisperProcessor(model_dir=tmp_path)
