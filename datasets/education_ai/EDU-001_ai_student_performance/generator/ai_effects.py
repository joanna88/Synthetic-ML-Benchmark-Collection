"""The explicit AI mechanisms. Strengths come from ``ai_effects`` in the config."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from .schema import Population, field_values


def tutoring_effect(pop: Population, effects: dict[str, float]) -> np.ndarray:
    """Benefit of learning-oriented use.

    Inverted U in daily minutes (peak at 60), scaled by verification, motivation
    and field, and larger for students with weaker prior knowledge.

    Args:
        pop: Population with AI usage and study habits already set.
        effects: Mechanism strengths (``ai_effects`` in the configuration).

    Returns:
        Change in knowledge per student, in latent units.
    """
    dose = pop["true_minutes"] / 60
    inverted_u = dose * np.exp(1 - dose)
    weight = pop["mix"]["learning_support"] + 0.35 * pop["mix"]["exploration"]
    motivation = 0.4 + 1.2 * expit(1.3 * pop["z_motivation"])
    catch_up = 1.5 - expit(1.2 * pop["z_prior"])
    verification = 0.4 + pop["true_verification"]
    return (
        effects["tutoring_benefit"]
        * weight
        * inverted_u
        * verification
        * motivation
        * catch_up
        * field_values(pop, "tutor_gain")
    )


def shortcut_effect(pop: Population, effects: dict[str, float]) -> np.ndarray:
    """Learning lost to unverified answer generation (negative).

    Saturates with time, vanishes with full verification, and is buffered by
    independent study.

    Args:
        pop: Population with AI usage and study habits already set.
        effects: Mechanism strengths (``ai_effects`` in the configuration).

    Returns:
        Change in knowledge per student, in latent units.
    """
    saturation = 1 - np.exp(-pop["true_minutes"] / 45)
    unverified = 1 - pop["true_verification"]
    buffer = 1.3 - 0.8 * (1 - np.exp(-pop["true_independent_hours"] / 8))
    return (
        -effects["shortcut_cost"]
        * pop["mix"]["answer_generation"]
        * saturation
        * unverified
        * buffer
        * field_values(pop, "shortcut_cost")
    )


def productivity_effect(pop: Population, effects: dict[str, float]) -> np.ndarray:
    """Time savings help disciplined students and slightly hurt the others.

    Args:
        pop: Population with AI usage and study habits already set.
        effects: Mechanism strengths (``ai_effects`` in the configuration).

    Returns:
        Change in knowledge per student, in latent units.
    """
    saturation = 1 - np.exp(-pop["true_minutes"] / 45)
    return (
        effects["productivity_gain"]
        * pop["mix"]["productivity"]
        * saturation
        * np.tanh(pop["z_conscientiousness"] + 0.3)
    )


def dependency_effect(pop: Population, effects: dict[str, float]) -> np.ndarray:
    """Loss of independent skill above a dependency threshold of 0.5.

    Args:
        pop: Population with AI usage and study habits already set.
        effects: Mechanism strengths (``ai_effects`` in the configuration).

    Returns:
        Change in independent skill per student, in latent units.
    """
    return -effects["dependency_cost"] * np.maximum(pop["true_dependency"] - 0.5, 0)
