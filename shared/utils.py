"""Configuration loading and file output."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def load_config(path: Path) -> dict[str, Any]:
    """Read a YAML configuration file.

    Args:
        path: File to read.

    Returns:
        The top-level mapping.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the file is not valid YAML or not a mapping.
    """
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path} is not valid YAML: {error}") from error
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return config


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV file with the same encoding and line endings on every platform.

    Args:
        df: Table to write; the index is dropped.
        path: Target file.
    """
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
