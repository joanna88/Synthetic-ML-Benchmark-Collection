"""Stress, sleep and self-assessments."""

from __future__ import annotations

import numpy as np

from shared.distributions import bounded, heap, likert

from .schema import Population


def add_wellbeing(pop: Population, rng: np.random.Generator) -> None:
    """Add stress and sleep.

    Args:
        pop: Population built so far; new columns are added in place.
        rng: Random stream of this stage.
    """
    n = len(pop["z_ability"])
    workload = np.log(pop["true_study_hours"] / 17)
    stress = (
        0.60 * pop["z_anxiety"]
        + 0.30 * pop["z_procrastination"]
        + 0.45 * workload
        - 0.15 * pop["z_prior"]
        + rng.normal(0, 0.60, n)
    )
    pop["z_stress"] = stress
    pop["stress_level"] = likert(stress + rng.normal(0, 0.2, n), [-1.15, -0.30, 0.55, 1.40])

    sleep = (
        7.15
        - 0.42 * stress
        - 0.25 * workload
        - 0.15 * pop["z_procrastination"]
        - 0.0025 * pop["true_minutes"]
        + rng.normal(0, 0.75, n)
    )
    pop["true_sleep"] = np.clip(sleep, 3, 11)
    pop["sleep_hours"] = np.clip(heap(sleep + rng.normal(0, 0.2, n), 0.1), 3, 11)


def add_perceptions(pop: Population, rng: np.random.Generator) -> None:
    """Add self-assessments.

    Perceived effectiveness rises with the coursework lift, so students who generate
    answers overrate their learning.

    Args:
        pop: Population built so far; new columns are added in place.
        rng: Random stream of this stage.
    """
    n = len(pop["z_ability"])
    know = pop["knowledge"]
    confidence = (
        0.45 * know
        - 0.40 * pop["z_anxiety"]
        + 0.20 * pop["z_motivation"]
        - 0.60 * pop["true_dependency"]
        + rng.normal(0, 0.50, n)
    )
    pop["self_confidence"] = bounded(0.35 + 0.85 * confidence, 1, 10)
    satisfaction = (
        0.40 * know + 0.35 * pop["z_motivation"] - 0.30 * pop["z_stress"] + rng.normal(0, 0.65, n)
    )
    pop["academic_satisfaction"] = likert(satisfaction, [-1.45, -0.65, 0.25, 1.20])
    perceived = (
        0.35 * know
        + 0.30 * pop["z_engagement"]
        + 0.90 * pop["coursework_lift"]
        + 0.30 * pop["mix"]["learning_support"]
        + rng.normal(0, 0.55, n)
    )
    pop["perceived_learning_effectiveness"] = bounded(0.20 + 0.85 * perceived, 1, 10)
