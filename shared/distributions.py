"""Sampling and transformation helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.special import expit


def sample_rows(rng: np.random.Generator, probabilities: np.ndarray) -> np.ndarray:
    """Draw one category per row.

    Args:
        rng: Random stream.
        probabilities: Non-negative weights, one row per draw and one column per
            category. Rows need not sum to 1.

    Returns:
        Category index per row.
    """
    cumulative = np.cumsum(probabilities, axis=1)
    draws = rng.random(len(probabilities))[:, None] * cumulative[:, -1:]
    return (draws > cumulative).sum(axis=1)


def bounded(x: np.ndarray, low: float, high: float) -> np.ndarray:
    """Map unbounded values smoothly into ``(low, high)`` without pile-up at the edges.

    Args:
        x: Values on a logit scale; 0 maps to the midpoint.
        low: Lower limit.
        high: Upper limit.

    Returns:
        Transformed values.
    """
    return low + (high - low) * expit(x)


def likert(x: np.ndarray, cutpoints: Sequence[float]) -> np.ndarray:
    """Turn a continuous latent value into ordinal levels.

    Args:
        x: Latent values.
        cutpoints: Increasing thresholds between adjacent levels.

    Returns:
        Levels from 1 to ``len(cutpoints) + 1``.
    """
    return np.digitize(x, cutpoints) + 1


def heap(x: np.ndarray, step: float) -> np.ndarray:
    """Round to a multiple of ``step``, as people do when reporting amounts.

    Args:
        x: Exact values.
        step: Rounding unit.

    Returns:
        Rounded values.
    """
    return np.round(x / step) * step


def correlated_normals(n: int, correlation: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw standard normals with a given correlation matrix.

    Args:
        n: Number of rows.
        correlation: Positive definite correlation matrix.
        rng: Random stream.

    Returns:
        Array with ``n`` rows and one column per variable.
    """
    chol = np.linalg.cholesky(correlation)
    # einsum rather than BLAS matmul keeps results stable across BLAS builds.
    return np.einsum("ij,kj->ik", rng.standard_normal((n, len(chol))), chol)
