# Diarization processors
from .pyannote import PyAnnoteDiarizer

# Lazy import NeMo (heavy dependency)
def __getattr__(name):
    if name == "NeMoDiarizer":
        from .nemo import NeMoDiarizer
        return NeMoDiarizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["PyAnnoteDiarizer", "NeMoDiarizer"]
