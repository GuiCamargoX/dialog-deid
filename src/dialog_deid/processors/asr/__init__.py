# ASR processors
from .base import ASRProcessor
from .azure import AzureProcessor
from .chirp import ChirpProcessor
from .aws import AWSTranscribeProcessor
from .faster_whisper import FasterWhisperProcessor

__all__ = ["ASRProcessor", "WhisperXProcessor", "AzureProcessor", "ChirpProcessor", "AWSTranscribeProcessor", "Wav2VecProcessor", "FasterWhisperProcessor"]


def __getattr__(name):
    # The standalone CTranslate2 environment does not require PyTorch.
    if name == "WhisperXProcessor":
        from .whisperx import WhisperXProcessor
        return WhisperXProcessor
    if name == "Wav2VecProcessor":
        from .wav2vec2 import Wav2VecProcessor
        return Wav2VecProcessor
    raise AttributeError(name)

