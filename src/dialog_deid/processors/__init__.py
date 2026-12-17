# Processors package
from importlib import import_module


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    if name == "PyAnnoteDiarizer":
        module = "diarization"
    elif name == "StanzaFeatureExtractor":
        module = "features"
    elif name == "LLMRoleMapper":
        module = "role_mapping"
    elif name.endswith("Processor"):
        module = "asr"
    else:
        module = "pii"
    return getattr(import_module(f".{module}", __name__), name)

__all__ = [
    "FasterWhisperProcessor",
    "WhisperXProcessor",
    "AzureProcessor", 
    "ChirpProcessor",
    "PyAnnoteDiarizer",
    "StanzaFeatureExtractor",
    "LLMRoleMapper",
    "GeminiExtractor",
    "PresidioExtractor",
    "AWSExtractor",
    "Redactor",
]
