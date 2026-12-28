"""Missing-value injection."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def mask_values(
    df: pd.DataFrame, rates: Mapping[str, np.ndarray | float], rng: np.random.Generator
) -> pd.DataFrame:
    """Blank out cells at random, column by column.

    Args:
        df: Table to copy and mask.
        rates: Missing probability per column: a scalar for missingness completely at
            random, or one value per row for missingness that depends on data.
        rng: Random stream.

    Returns:
        A masked copy of ``df``.
    """
    out = df.copy()
    for column, rate in rates.items():
        out.loc[rng.random(len(df)) < rate, column] = np.nan
    return out
