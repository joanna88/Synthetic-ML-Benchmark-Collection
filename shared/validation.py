"""Dataset-independent validation checks. Each raises ``ValueError`` on failure."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd
from scipy.stats import ks_2samp


def require(condition: bool, message: str) -> None:
    """Raise ``ValueError`` with ``message`` unless ``condition`` holds."""
    if not condition:
        raise ValueError(f"Validation failed: {message}")


def check_schema(
    df: pd.DataFrame,
    columns: Sequence[str],
    id_column: str,
    complete_columns: Sequence[str],
    ranges: Mapping[str, tuple[float, float]],
    categories: Mapping[str, Sequence[str]],
) -> None:
    """Check columns, ids, required values, numeric types, ranges and categories.

    Args:
        df: Table to check.
        columns: Expected columns in order.
        id_column: Column that must be unique.
        complete_columns: Columns that must have no missing values.
        ranges: Inclusive limits per numeric column.
        categories: Allowed values per categorical column.

    Raises:
        ValueError: If a check fails.
    """
    require(list(df.columns) == list(columns), "unexpected columns or column order")
    require(df[id_column].is_unique, "duplicate ids")
    incomplete = [column for column in complete_columns if df[column].isna().any()]
    require(not incomplete, f"missing values in {incomplete}")
    for column, (low, high) in ranges.items():
        require(pd.api.types.is_numeric_dtype(df[column]), f"{column} is not numeric")
        require(df[column].dropna().between(low, high).all(), f"{column} outside [{low}, {high}]")
    for column, allowed in categories.items():
        unknown = sorted(set(df[column].dropna()) - set(allowed))
        require(not unknown, f"unknown categories in {column}: {unknown}")


def check_duplicates(df: pd.DataFrame, id_column: str) -> None:
    """Require records to differ in more than their id.

    Args:
        df: Table to check.
        id_column: Column to ignore in the comparison.

    Raises:
        ValueError: If two records are identical apart from the id.
    """
    count = int(df.drop(columns=id_column).duplicated().sum())
    require(count == 0, f"{count} duplicate records")


def check_variation(df: pd.DataFrame, max_share: float = 0.95) -> None:
    """Reject constant and near-constant columns.

    Args:
        df: Table to check.
        max_share: Largest accepted share of the most common value.

    Raises:
        ValueError: If one value dominates a column.
    """
    for column in df.columns:
        shares = df[column].value_counts(normalize=True)
        require(not shares.empty and shares.iloc[0] <= max_share, f"{column} is nearly constant")


def check_missing_shares(
    df: pd.DataFrame, expected: Mapping[str, float], tolerance: float = 0.02
) -> None:
    """Compare the share of missing values with the configured share.

    Args:
        df: Table to check.
        expected: Expected share per column.
        tolerance: Largest accepted absolute difference.

    Raises:
        ValueError: If a column deviates by more than the tolerance.
    """
    for column, share in expected.items():
        actual = df[column].isna().mean()
        require(
            abs(actual - share) <= tolerance,
            f"{column} has {actual:.1%} missing values, expected {share:.1%}",
        )


def check_split(
    train: pd.DataFrame, test: pd.DataFrame, id_column: str, target: str, n_rows: int, n_test: int
) -> None:
    """Check schema, sizes, overlap and target distributions of a split.

    Args:
        train: Training part.
        test: Test part.
        id_column: Identifier column.
        target: Numeric target column.
        n_rows: Expected total number of rows.
        n_test: Expected number of test rows.

    Raises:
        ValueError: If a check fails.
    """
    require(list(train.columns) == list(test.columns), "train and test have different columns")
    require(train.dtypes.equals(test.dtypes), "train and test have different types")
    require(len(train) + len(test) == n_rows, "rows lost in the split")
    require(len(test) == n_test, "wrong test size")
    require(set(train[id_column]).isdisjoint(test[id_column]), "same id in both files")
    require(ks_2samp(train[target], test[target]).pvalue > 0.05, "target differs between files")
