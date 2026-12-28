"""Configuration and data validation specific to EDU-001."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from shared.validation import (
    check_duplicates,
    check_missing_shares,
    check_schema,
    check_variation,
    require,
)

from .schema import (
    CATEGORIES,
    COLUMNS,
    COMPLETE_COLUMNS,
    ID_COLUMN,
    NO_AI_TOOL,
    NO_AI_USE,
    RANGES,
    TARGET,
)

MIN_STUDENTS = 100


def _check_same_keys(value: Any, reference: Any, path: str = "") -> None:
    """Require nested mappings to have the same keys and numeric leaves."""
    if not isinstance(reference, dict):
        is_number = isinstance(value, int | float) and not isinstance(value, bool)
        require(is_number and math.isfinite(value), f"config entry '{path}' must be a number")
        return
    require(isinstance(value, dict), f"config entry '{path}' must be a mapping")
    different = sorted(map(str, value.keys() ^ reference.keys()))
    require(not different, f"unknown or missing config keys in '{path or 'root'}': {different}")
    for key, item in reference.items():
        _check_same_keys(value[key], item, f"{path}.{key}".lstrip("."))


def validate_config(config: dict[str, Any], reference: dict[str, Any]) -> None:
    """Check a configuration before any data is generated.

    Args:
        config: Configuration to check.
        reference: Default configuration, which defines the allowed keys.

    Raises:
        ValueError: If a key is unknown or missing, or a value is invalid.
    """
    _check_same_keys(config, reference)
    n, seed, split, missing = (config[k] for k in ("n_students", "seed", "split", "missing"))
    require(isinstance(seed, int) and seed >= 0, "seed must be a non-negative integer")
    require(
        isinstance(n, int) and n >= MIN_STUDENTS,
        f"n_students must be an integer of at least {MIN_STUDENTS}",
    )
    require(0 < split["test_fraction"] < 1, "split.test_fraction must be between 0 and 1")
    require(
        isinstance(split["n_strata"], int) and 1 <= split["n_strata"] <= n,
        "split.n_strata must be an integer between 1 and n_students",
    )
    require(missing["scale"] >= 0, "missing.scale must not be negative")
    rates = list(missing["random"].values())
    for group in ("first_year", "low_engagement", "high_value"):
        for entry in missing[group].values():
            rates += [value for key, value in entry.items() if key != "threshold"]
    require(all(0 <= rate <= 1 for rate in rates), "missing rates must be between 0 and 1")


def validate_table(df: pd.DataFrame) -> None:
    """Check schema, duplicates and logical constraints at any sample size.

    Args:
        df: Generated table, including missing values.

    Raises:
        ValueError: If a check fails.
    """
    check_schema(df, COLUMNS, ID_COLUMN, COMPLETE_COLUMNS, RANGES, CATEGORIES)
    check_duplicates(df, ID_COLUMN)

    both = df[["independent_study_hours", "weekly_study_hours"]].dropna()
    require(
        (both["independent_study_hours"] <= both["weekly_study_hours"]).all(),
        "independent study exceeds total study",
    )
    require((df["age"] >= 16 + df["study_year"]).all(), "age too low for study year")

    non_user = df["ai_usage_frequency"] == "never"
    for column, value in {
        "ai_usage_purpose": NO_AI_USE,
        "ai_use_case": NO_AI_USE,
        "ai_tool_preference": NO_AI_TOOL,
    }.items():
        require(((df[column] == value) == non_user).all(), f"{column} contradicts frequency")
    minutes = df["daily_ai_usage_minutes"]
    require((minutes[non_user].dropna() == 0).all(), "non-user with usage minutes")
    require((minutes[~non_user].dropna() > 0).all(), "user with zero minutes")
    require((df.loc[non_user, "ai_dependency_score"].dropna() == 0).all(), "dependent non-user")
    require(
        df.loc[non_user, "ai_output_verification_rate"].isna().all(),
        "non-user with a verification rate",
    )


def validate_distributions(df: pd.DataFrame, expected_missing: dict[str, float]) -> None:
    """Check statistical properties, which are only stable in large samples.

    The limits hold for the default AI effects and with all of them switched off.

    Args:
        df: Generated table, including missing values.
        expected_missing: Configured missing share per column.

    Raises:
        ValueError: If a check fails.
    """
    check_variation(df)
    check_missing_shares(df, expected_missing)

    gpa = df[TARGET]
    require(2.4 <= gpa.mean() <= 3.2, "target mean implausible")
    require(0.4 <= gpa.std() <= 0.8, "target spread implausible")
    require((gpa >= 3.99).mean() < 0.01, "target piles up at the ceiling")
    require(df["study_field"].value_counts(normalize=True).min() > 0.01, "a field is nearly empty")

    # Strong relations must exist, but no single feature may give the target away.
    correlation = df[list(RANGES)].astype(float).corr(method="spearman")[TARGET].drop(TARGET)
    require(correlation.abs().max() < 0.85, "a feature nearly determines the target")
    for column, sign in {
        "prior_gpa": 1,
        "exam_score": 1,
        "motivation_score": 1,
        "weekly_study_hours": 1,
        "procrastination_score": -1,
    }.items():
        require(sign * correlation[column] > 0.10, f"{column} lost its relation to the target")
