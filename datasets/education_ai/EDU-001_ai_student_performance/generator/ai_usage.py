"""AI adoption, usage strategy, intensity, verification and dependency."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, softmax

from shared.distributions import bounded, heap, sample_rows

from .schema import (
    FIELDS,
    FREQUENCY_LEVELS,
    NO_AI_TOOL,
    NO_AI_USE,
    PURPOSES,
    TOOLS,
    USE_CASES,
    Population,
    field_values,
)

# Relative popularity of use cases by discipline.
USE_CASE_BY_FIELD = {
    #                   concept essay coding problem research exam
    "computer_science": [2.0, 0.5, 5.0, 2.0, 0.8, 1.0],
    "engineering": [2.2, 0.7, 2.5, 3.5, 0.8, 1.3],
    "business": [1.8, 3.0, 0.4, 1.5, 2.2, 1.4],
    "health_sciences": [2.8, 1.4, 0.1, 1.0, 2.0, 3.0],
    "natural_sciences": [2.5, 1.0, 1.3, 2.8, 1.5, 1.6],
    "social_sciences": [1.8, 3.0, 0.4, 0.6, 3.0, 1.3],
    "humanities": [1.5, 4.0, 0.1, 0.3, 3.0, 1.0],
    "arts_design": [2.0, 2.5, 0.6, 0.8, 1.8, 0.7],
}

# Multipliers on the row above for the dominant purpose.
USE_CASE_BY_PURPOSE = {
    "learning_support": [2.6, 0.5, 0.9, 0.9, 0.8, 2.2],
    "answer_generation": [0.3, 2.2, 1.4, 2.4, 0.6, 0.3],
    "productivity": [0.6, 1.3, 1.4, 0.8, 2.0, 0.6],
    "exploration": [1.5, 0.7, 1.1, 0.8, 1.6, 0.6],
}

# Relative popularity of tools by use case.
TOOL_BY_USE_CASE = {
    #                     chatbot coding writing search math
    "concept_explanation": [6.0, 0.4, 0.3, 2.0, 0.6],
    "essay_writing": [4.5, 0.1, 4.5, 0.8, 0.1],
    "coding_help": [3.5, 6.0, 0.1, 0.4, 0.1],
    "problem_solving": [4.5, 0.6, 0.2, 0.6, 3.5],
    "research_summary": [4.0, 0.1, 1.0, 5.0, 0.1],
    "exam_preparation": [6.5, 0.3, 0.5, 1.5, 1.0],
}


def add_ai_usage(pop: Population, rng: np.random.Generator) -> None:
    """Add adoption, strategy, intensity, verification and dependency.

    A student has a *mix* of strategies (weights summing to 1). Only the largest
    is reported in ``ai_usage_purpose``, so the label is informative but coarse.

    Args:
        pop: Population built so far; new columns are added in place.
        rng: Random stream of this stage.
    """
    n = len(pop["z_ability"])
    ability, consc, curio = pop["z_ability"], pop["z_conscientiousness"], pop["z_curiosity"]
    anx, tech = pop["z_anxiety"], pop["z_tech_affinity"]
    motivation, procrastination = pop["z_motivation"], pop["z_procrastination"]

    adoption = (
        1.75
        + 0.75 * tech
        + 0.15 * curio
        + field_values(pop, "adoption")
        - 0.035 * np.clip(pop["age"] - 22, 0, 25)
    )
    uses_ai = rng.random(n) < expit(adoption)
    pop["uses_ai"] = uses_ai

    # One column per entry of PURPOSES, in the same order.
    utility = np.column_stack(
        [
            0.55 + 0.45 * curio + 0.40 * motivation + 0.15 * ability,
            0.30 + 0.60 * procrastination - 0.40 * motivation + 0.20 * anx - 0.15 * pop["z_prior"],
            0.20 + 0.30 * consc + 0.30 * tech + 0.10 * pop["z_experience"],
            -0.65 + 0.45 * curio + 0.35 * tech,
        ]
    )
    mix = softmax((utility + rng.gumbel(0, 0.75, utility.shape)) / 0.55, axis=1)
    mix *= uses_ai[:, None]
    learning, answers, productivity, exploration = mix.T
    pop["mix"] = dict(zip(PURPOSES, mix.T, strict=True))
    dominant = mix.argmax(axis=1)
    purpose = np.array(PURPOSES, dtype=object)[dominant]
    pop["ai_usage_purpose"] = np.where(uses_ai, purpose, NO_AI_USE)

    log_minutes = (
        3.45
        + 0.35 * tech
        + 0.45 * answers
        + 0.15 * learning
        - 0.10 * productivity
        + 0.12 * procrastination
        + 0.20 * field_values(pop, "adoption")
        + rng.normal(0, 0.62, n)
    )
    minutes = np.clip(np.exp(log_minutes), 3, 300) * uses_ai
    pop["true_minutes"] = minutes
    reported = np.clip(heap(minutes * np.exp(rng.normal(0, 0.18, n)), 5), 5, 300)
    pop["daily_ai_usage_minutes"] = np.where(uses_ai, reported, 0)

    habit = np.log(np.maximum(minutes, 1)) + rng.normal(0, 0.35, n)
    level = 1 + np.digitize(habit, [2.5, 3.2, 3.95])
    pop["ai_usage_frequency"] = np.array(FREQUENCY_LEVELS, dtype=object)[
        np.where(uses_ai, level, 0)
    ]

    verification = (
        -0.10
        + 1.00 * learning
        - 1.50 * answers
        + 0.35 * exploration
        + 0.30 * consc
        + 0.25 * ability
        + 0.20 * pop["z_experience"]
        + rng.normal(0, 0.60, n)
    )
    pop["true_verification"] = expit(verification)
    pop["ai_output_verification_rate"] = np.where(
        uses_ai, bounded(verification + rng.normal(0, 0.65, n), 0, 100), np.nan
    )

    dependency = (
        -1.75
        + 1.15 * np.log1p(minutes / 30)
        + 1.25 * answers
        - 0.45 * learning
        - 0.90 * (pop["true_verification"] - 0.5)
        + 0.25 * anx
        - 0.20 * pop["z_prior"]
        + rng.normal(0, 0.45, n)
    )
    pop["true_dependency"] = expit(dependency) * uses_ai
    pop["ai_dependency_score"] = np.where(
        uses_ai, bounded(dependency + rng.normal(0, 0.50, n), 0, 100), 0.0
    )

    # Use case depends on field and purpose; tool depends on use case.
    by_field = np.array([USE_CASE_BY_FIELD[f] for f in FIELDS.index])[pop["field_idx"]]
    by_purpose = np.array([USE_CASE_BY_PURPOSE[p] for p in PURPOSES])[dominant]
    use_idx = sample_rows(rng, by_field * by_purpose)
    pop["ai_use_case"] = np.where(uses_ai, np.array(USE_CASES, dtype=object)[use_idx], NO_AI_USE)
    tool_idx = sample_rows(rng, np.array([TOOL_BY_USE_CASE[u] for u in USE_CASES])[use_idx])
    pop["ai_tool_preference"] = np.where(
        uses_ai, np.array(TOOLS, dtype=object)[tool_idx], NO_AI_TOOL
    )
