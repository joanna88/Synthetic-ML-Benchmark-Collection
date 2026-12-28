"""Train/test splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd


def stratified_split(
    df: pd.DataFrame, target: str, test_fraction: float, n_strata: int, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split stratified on equal-sized bins of a numeric target, then shuffle both parts.

    Args:
        df: Table to split; the target must have no missing values.
        target: Numeric column used for stratification.
        test_fraction: Share of rows in the test part.
        n_strata: Number of target bins.
        rng: Random stream.

    Returns:
        The train and test parts, each with a fresh index.
    """
    order = np.argsort(df[target].to_numpy(), kind="stable")
    n_test = round(len(df) * test_fraction)
    # Cumulative rounding makes the per-stratum quotas add up to exactly n_test.
    edges = np.linspace(0, len(df), n_strata + 1).round().astype(int)
    quotas = np.diff((edges * n_test / len(df)).round().astype(int))
    is_test = np.zeros(len(df), dtype=bool)
    for low, high, quota in zip(edges[:-1], edges[1:], quotas, strict=True):
        is_test[rng.choice(order[low:high], size=quota, replace=False)] = True
    train = df.iloc[rng.permutation(np.flatnonzero(~is_test))].reset_index(drop=True)
    test = df.iloc[rng.permutation(np.flatnonzero(is_test))].reset_index(drop=True)
    return train, test
