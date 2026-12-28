"""Seed handling and checksums."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def make_streams(seed: int, names: Sequence[str]) -> dict[str, np.random.Generator]:
    """Create one independent random stream per named stage.

    Changing how one stage draws numbers leaves the draws of the others intact.
    Streams depend on position, so new names belong at the end.

    Args:
        seed: Seed of the whole dataset.
        names: Stage names.

    Returns:
        Random generator per stage name.
    """
    children = np.random.SeedSequence(seed).spawn(len(names))
    return {name: np.random.default_rng(child) for name, child in zip(names, children, strict=True)}


def sha256(path: Path) -> str:
    """Return the SHA-256 checksum of a file as a hexadecimal string."""
    return hashlib.sha256(path.read_bytes()).hexdigest()
