"""Orchestration: stages -> table -> missing values -> validation -> split.

Leakage is avoided by construction:

* Rows are generated from fixed constants. No sample statistic (mean, rank,
  quantile) enters a feature, so no row carries information about another.
* No feature is computed from ``final_gpa``. Scores and target share causes, but
  the target also receives a shock that appears in no feature.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from shared.missing_data import mask_values
from shared.reproducibility import make_streams
from shared.splitting import stratified_split
from shared.utils import load_config
from shared.validation import check_split

from .academic_performance import add_knowledge, add_scores, add_target
from .ai_usage import add_ai_usage
from .checks import validate_config, validate_distributions, validate_table
from .demographics import add_background, generate_traits
from .schema import COLUMNS, ID_COLUMN, INTEGER_COLUMNS, RANGES, TARGET, Population
from .study_habits import add_engagement, add_study_habits
from .wellbeing import add_perceptions, add_wellbeing

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
# Position determines the random stream, so new stages go at the end.
STAGES = [
    "traits",
    "background",
    "habits",
    "ai",
    "engagement",
    "wellbeing",
    "knowledge",
    "scores",
    "perceptions",
    "target",
    "missing",
    "split",
]
# Below this size, sampling noise can break the statistical checks.
MIN_ROWS_FOR_DISTRIBUTION_CHECKS = 5_000


def simulate_population(
    n: int, effects: dict[str, float], streams: dict[str, np.random.Generator]
) -> Population:
    """Run all stages in causal order.

    Args:
        n: Number of students.
        effects: Mechanism strengths (``ai_effects`` in the configuration).
        streams: One random stream per entry of ``STAGES``.

    Returns:
        Published columns before rounding, plus unpublished internals.
    """
    pop = generate_traits(n, streams["traits"])
    add_background(pop, streams["background"])
    add_study_habits(pop, streams["habits"])
    add_ai_usage(pop, streams["ai"])
    add_engagement(pop, streams["engagement"])
    add_wellbeing(pop, streams["wellbeing"])
    add_knowledge(pop, streams["knowledge"], effects)
    add_scores(pop, streams["scores"], effects)
    add_perceptions(pop, streams["perceptions"])
    add_target(pop, streams["target"])
    return pop


def build_table(pop: Population) -> pd.DataFrame:
    """Select the published columns and round them.

    Args:
        pop: Fully simulated population.

    Returns:
        Table without missing values, except for undefined verification rates.
    """
    n = len(pop[TARGET])
    # Rows are exchangeable, so a sequential id carries no information.
    ids = np.array([f"EDU001-{i:06d}" for i in range(1, n + 1)], dtype=object)
    df = pd.DataFrame({ID_COLUMN: ids} | {c: pop[c] for c in COLUMNS if c != ID_COLUMN})
    two_decimals = ["prior_gpa", TARGET]
    one_decimal = [c for c in RANGES if c not in two_decimals + INTEGER_COLUMNS]
    df[two_decimals] = df[two_decimals].round(2)
    df[one_decimal] = df[one_decimal].round(1)
    return df


def missing_rates(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Turn the ``missing`` configuration into per-row probabilities.

    The target is not used.

    Args:
        df: Table before missing values are added.
        cfg: The ``missing`` section of the configuration.

    Returns:
        Missing probability per affected column and row.
    """
    low_engagement = expit((50 - df["learning_engagement"].to_numpy()) / 12)
    first_year = (df["study_year"] == 1).to_numpy()
    rates = {column: np.full(len(df), rate) for column, rate in cfg["random"].items()}
    for column, p in cfg["first_year"].items():
        rates[column] = np.where(first_year, p["first_year"], p["base"])
    for column, p in cfg["low_engagement"].items():
        rates[column] = p["base"] + p["extra"] * low_engagement
    for column, p in cfg["high_value"].items():
        rates[column] = np.where(df[column] >= p["threshold"], p["high"], p["base"])
    return {column: np.clip(rate * cfg["scale"], 0, 1) for column, rate in rates.items()}


def expected_missing_shares(df: pd.DataFrame, rates: dict[str, np.ndarray]) -> dict[str, float]:
    """Combine undefined values with configured rates into one share per column.

    Args:
        df: Table before missing values are added.
        rates: Result of ``missing_rates``.

    Returns:
        Expected share of blank cells for every column.
    """
    return {
        column: float(np.where(df[column].isna(), 1.0, rates.get(column, 0.0)).mean())
        for column in df.columns
    }


def generate(config: dict[str, Any] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate, validate and split the dataset.

    The same configuration always gives the same result.

    Args:
        config: Full configuration; the default configuration when omitted.

    Returns:
        The train and test tables.

    Raises:
        ValueError: If the configuration or the generated data fails validation.
    """
    default = load_config(DEFAULT_CONFIG)
    cfg = default if config is None else config
    validate_config(cfg, default)
    n, split = cfg["n_students"], cfg["split"]
    streams = make_streams(cfg["seed"], STAGES)

    complete = build_table(simulate_population(n, cfg["ai_effects"], streams))
    rates = missing_rates(complete, cfg["missing"])
    df = mask_values(complete, rates, streams["missing"])
    # Nullable integers keep "3" from being written as "3.0" next to blanks.
    df[INTEGER_COLUMNS] = df[INTEGER_COLUMNS].astype("Int64")

    validate_table(df)
    if n >= MIN_ROWS_FOR_DISTRIBUTION_CHECKS:
        validate_distributions(df, expected_missing_shares(complete, rates))

    train, test = stratified_split(
        df, TARGET, split["test_fraction"], split["n_strata"], streams["split"]
    )
    check_split(train, test, ID_COLUMN, TARGET, n, round(n * split["test_fraction"]))
    return train, test
