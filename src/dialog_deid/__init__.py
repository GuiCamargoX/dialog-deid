"""Lightweight public API. Model libraries are imported only in their workers."""

__all__ = ["Pipeline", "PipelineResult", "StageError"]


def __getattr__(name):
    # Standalone evaluation and individual processors need no pipeline dependencies.
    if name in ("Pipeline", "PipelineResult"):
        from .core import pipeline

        return getattr(pipeline, name)
    if name == "StageError":
        from .core.executor import StageError

        return StageError
    raise AttributeError(name)
