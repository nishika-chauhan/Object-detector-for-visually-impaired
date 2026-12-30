"""YAML configuration loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary, validating that the root is a mapping."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {cfg_path}, got {type(data).__name__}")
    return data


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load runtime config from `path` (or `configs/default.yaml`)."""
    return load_yaml(path if path is not None else DEFAULT_CONFIG_PATH)
