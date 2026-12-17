"""Locate the same recipes and backend manifests in a checkout or a wheel."""
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
RESOURCE_ROOT = PACKAGE if (PACKAGE / "pipelines").is_dir() else PACKAGE.parents[1]
