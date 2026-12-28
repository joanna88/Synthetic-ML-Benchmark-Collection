"""Knowledge state, mid-term scores and the target."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from shared.distributions import bounded

from .ai_effects import dependency_effect, productivity_effect, shortcut_effect, tutoring_effect
from .schema import TARGET, Population, field_values


def add_knowledge(pop: Population, rng: np.random.Generator, effects: dict[str, float]) -> None:
    """Combine all causes into the unpublished mid-term knowledge state.

    Args:
        pop: Population built so far; new columns are added in place.
        rng: Random stream of this stage.
        effects: Mechanism strengths (``ai_effects`` in the configuration).
    """
    n = len(pop["z_ability"])
    # Hours have diminishing returns and count more when spread consistently.
    effective_hours = pop["true_study_hours"] * (0.55 + 0.75 * expit(pop["z_consistency"]))
    study = 0.40 * np.log(effective_hours / 16)
    # Moderate stress is best (inverted U); sleep matters mostly when short.
    stress = -0.09 * (pop["z_stress"] - 0.1) ** 2
    sleep = -0.16 * np.maximum(6.8 - pop["true_sleep"], 0) ** 1.3

    pop["knowledge"] = (
        0.34 * pop["z_ability"]
        + 0.26 * pop["z_prior"]
        + study
        + 0.12 * pop["z_motivation"]
        + 0.14 * pop["z_engagement"]
        + 0.60 * (pop["true_attendance"] - 0.8)
        + stress
        + sleep
        + tutoring_effect(pop, effects)
        + shortcut_effect(pop, effects)
        + productivity_effect(pop, effects)
        + rng.normal(0, 0.30, n)
    )
    pop["dependency_loss"] = dependency_effect(pop, effects)
    pop["independent_skill"] = pop["knowledge"] + pop["dependency_loss"]


def add_scores(pop: Population, rng: np.random.Generator, effects: dict[str, float]) -> None:
    """Add mid-term assessments and assignment time.

    Every score is a noisy view of knowledge with its own bias.

    Args:
        pop: Population built so far; new columns are added in place.
        rng: Random stream of this stage.
        effects: Mechanism strengths (``ai_effects`` in the configuration).
    """
    n = len(pop["z_ability"])
    mix, know, skill = pop["mix"], pop["knowledge"], pop["independent_skill"]
    ai_time = 1 - np.exp(-pop["true_minutes"] / 45)

    # Generated answers raise assignment marks although they add no knowledge.
    pop["coursework_lift"] = ai_time * (
        effects["coursework_lift"] * (mix["answer_generation"] + 0.40 * mix["productivity"])
    )
    coursework = 0.55 * know + 0.20 * pop["z_conscientiousness"] + pop["coursework_lift"]
    pop["assignment_score"] = bounded(0.95 + 0.80 * coursework + rng.normal(0, 0.42, n), 0, 100)
    pop["exam_score"] = bounded(
        0.55 + 0.72 * skill - 0.10 * pop["z_anxiety"] + rng.normal(0, 0.45, n), 0, 100
    )
    pop["project_score"] = bounded(
        0.90
        + 0.45 * know
        + 0.18 * pop["z_motivation"]
        + 0.40 * pop["coursework_lift"]
        + rng.normal(0, 0.50, n),
        0,
        100,
    )
    pop["critical_thinking_score"] = bounded(
        0.45
        + 0.40 * skill
        + 0.22 * pop["z_curiosity"]
        + 0.12 * pop["z_experience"]
        + 0.50 * pop["uses_ai"] * (pop["true_verification"] - 0.5)
        + rng.normal(0, 0.45, n),
        0,
        100,
    )
    pop["problem_solving_score"] = bounded(
        0.50
        + 0.42 * skill
        + 0.25 * pop["z_ability"]
        + 0.6 * pop["dependency_loss"]
        + rng.normal(0, 0.45, n),
        0,
        100,
    )
    pop["academic_progress"] = bounded(
        0.75
        + 0.40 * know
        + 0.30 * pop["z_consistency"]
        - 0.15 * pop["z_procrastination"]
        + rng.normal(0, 0.50, n),
        0,
        100,
    )

    workload = np.log(field_values(pop, "hours") / 17)
    log_time = (
        np.log(6.5)
        + 0.5 * workload
        - 0.10 * pop["z_ability"]
        + 0.08 * pop["z_conscientiousness"]
        + 0.10 * pop["z_procrastination"]
        - ai_time * (0.85 * mix["answer_generation"] + 0.45 * mix["productivity"])
        + rng.normal(0, 0.28, n)
    )
    pop["assignment_completion_time"] = np.clip(np.exp(log_time), 0.5, 40)


def add_target(pop: Population, rng: np.random.Generator) -> None:
    """Add the final GPA on a 0-4 scale.

    Built from latent causes, never from the published score columns. The shock
    is larger for inconsistent students (heteroscedastic) and appears nowhere else.

    Args:
        pop: Population built so far; new columns are added in place.
        rng: Random stream of this stage.
    """
    n = len(pop["z_ability"])
    shock_sd = 0.27 + 0.16 * expit(-1.5 * pop["z_consistency"])
    signal = (
        0.36 * pop["independent_skill"]
        + 0.17 * pop["knowledge"]
        + 0.10 * pop["z_prior"]
        + 0.08 * pop["z_conscientiousness"]
        + 0.14 * pop["coursework_lift"]
        + field_values(pop, "grading")
    )
    pop[TARGET] = bounded(0.95 + 1.05 * signal + shock_sd * rng.standard_normal(n), 0, 4)
