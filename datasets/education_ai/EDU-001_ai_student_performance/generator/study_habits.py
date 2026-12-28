"""Motivation, study time, consistency, attendance and engagement."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from shared.distributions import bounded, heap

from .schema import Population, field_values


def add_study_habits(pop: Population, rng: np.random.Generator) -> None:
    """Add motivation, procrastination, study hours, consistency and attendance.

    Args:
        pop: Population built so far; new columns are added in place.
        rng: Random stream of this stage.
    """
    n = len(pop["z_ability"])
    consc, curio, anx = pop["z_conscientiousness"], pop["z_curiosity"], pop["z_anxiety"]

    motivation = (
        0.45 * curio + 0.35 * consc + 0.15 * pop["z_prior"] - 0.20 * anx + rng.normal(0, 0.70, n)
    )
    pop["z_motivation"] = motivation
    pop["motivation_score"] = bounded(0.35 + 0.75 * motivation + rng.normal(0, 0.65, n), 1, 10)

    procrastination = -0.55 * consc - 0.30 * motivation + 0.25 * anx + rng.normal(0, 0.60, n)
    pop["z_procrastination"] = procrastination
    pop["procrastination_score"] = bounded(
        -0.05 + 0.80 * procrastination + rng.normal(0, 0.65, n), 1, 10
    )

    # Mature students have more outside commitments, so slightly fewer hours.
    commitments = np.clip((pop["age"] - 24) / 15, 0, 1.5)
    log_hours = (
        np.log(field_values(pop, "hours"))
        + 0.17 * motivation
        + 0.13 * consc
        - 0.08 * procrastination
        - 0.10 * commitments
        + rng.normal(0, 0.27, n)
    )
    pop["true_study_hours"] = np.clip(np.exp(log_hours), 1, 65)
    pop["weekly_study_hours"] = np.clip(
        heap(pop["true_study_hours"] * np.exp(rng.normal(0, 0.20, n)), 0.5), 1, 70
    )

    consistency = 0.60 * consc - 0.45 * procrastination + 0.20 * motivation + rng.normal(0, 0.55, n)
    pop["z_consistency"] = consistency
    pop["study_consistency"] = bounded(0.35 + 0.70 * consistency + rng.normal(0, 0.60, n), 0, 100)

    attendance = (
        1.75
        + 0.45 * motivation
        + 0.35 * consc
        - 0.25 * commitments
        - 0.08 * (pop["study_year"] - 1)
        + rng.normal(0, 0.65, n)
    )
    pop["true_attendance"] = expit(attendance)
    pop["attendance_rate"] = bounded(attendance + rng.normal(0, 0.15, n), 0, 100)


def add_engagement(pop: Population, rng: np.random.Generator) -> None:
    """Add independent study and engagement, which respond to how AI is used.

    Args:
        pop: Population built so far; new columns are added in place.
        rng: Random stream of this stage.
    """
    n = len(pop["z_ability"])
    mix, motivation = pop["mix"], pop["z_motivation"]

    # Share of study done without AI or an instructor.
    share = expit(
        0.05
        + 0.25 * pop["z_conscientiousness"]
        + 0.15 * pop["z_curiosity"]
        - 1.0 * mix["answer_generation"]
        - 0.9 * pop["true_dependency"]
        + rng.normal(0, 0.45, n)
    )
    pop["true_independent_hours"] = share * pop["true_study_hours"]
    pop["independent_study_hours"] = np.minimum(
        heap(share * pop["weekly_study_hours"], 0.5), pop["weekly_study_hours"]
    )

    engagement = (
        0.55 * motivation
        + 0.25 * pop["z_curiosity"]
        + 1.2 * (pop["true_attendance"] - 0.8)
        + 0.35 * mix["learning_support"]
        - 0.45 * mix["answer_generation"]
        + rng.normal(0, 0.50, n)
    )
    pop["z_engagement"] = engagement
    pop["learning_engagement"] = bounded(0.35 + 0.75 * engagement + rng.normal(0, 0.60, n), 0, 100)
