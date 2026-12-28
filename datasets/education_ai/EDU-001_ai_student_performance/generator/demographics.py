"""Latent traits and academic background."""

from __future__ import annotations

import numpy as np
from scipy.special import softmax

from shared.distributions import bounded, correlated_normals, sample_rows

from .schema import EXPERIENCE_LEVELS, FIELDS, LEARNING_STYLES, Population, field_values

# Unpublished standard-normal traits that drive all later columns.
TRAITS = ["ability", "conscientiousness", "curiosity", "anxiety", "tech_affinity"]
TRAIT_CORRELATION = np.array(
    [
        # abil  consc  curio  anx    tech
        [1.00, 0.15, 0.30, -0.15, 0.10],
        [0.15, 1.00, 0.20, -0.10, 0.00],
        [0.30, 0.20, 1.00, -0.05, 0.20],
        [-0.15, -0.10, -0.05, 1.00, -0.10],
        [0.10, 0.00, 0.20, -0.10, 1.00],
    ]
)

# Shares of study years 1 to 5.
STUDY_YEAR_SHARES = [0.28, 0.25, 0.21, 0.15, 0.11]


def generate_traits(n: int, rng: np.random.Generator) -> Population:
    """Draw the correlated latent traits.

    Args:
        n: Number of students.
        rng: Random stream of this stage.

    Returns:
        A new population holding one ``z_<trait>`` array per trait.
    """
    values = correlated_normals(n, TRAIT_CORRELATION, rng)
    return {f"z_{name}": values[:, i] for i, name in enumerate(TRAITS)}


def add_background(pop: Population, rng: np.random.Generator) -> None:
    """Add discipline, study year, age, experience, learning style and prior GPA.

    Args:
        pop: Population built so far; new columns are added in place.
        rng: Random stream of this stage.
    """
    n = len(pop["z_ability"])

    # Field choice leans on technology affinity and curiosity.
    utility = np.tile(np.log(FIELDS["share"].to_numpy()), (n, 1))
    utility += np.outer(pop["z_tech_affinity"], FIELDS["tech_pull"])
    utility += np.outer(pop["z_curiosity"], FIELDS["curiosity_pull"])
    pop["field_idx"] = sample_rows(rng, softmax(utility, axis=1))
    pop["study_field"] = FIELDS.index.to_numpy(dtype=object)[pop["field_idx"]]

    year = rng.choice(np.arange(1, 6), size=n, p=STUDY_YEAR_SHARES)
    pop["study_year"] = year

    # Most students follow the standard path; about 12% are mature students.
    mature = rng.random(n) < 0.12
    delay = np.where(mature, 3 + rng.gamma(1.6, 4.5, n), rng.exponential(0.6, n))
    pop["age"] = np.clip(np.floor(17.8 + year - 1 + rng.random(n) * 0.9 + delay), 17, 60)

    experience = 0.75 * (year - 1) + 0.6 * mature + rng.normal(0, 0.55, n)
    pop["academic_experience"] = np.array(EXPERIENCE_LEVELS, dtype=object)[
        np.digitize(experience, [0.9, 2.3])
    ]
    pop["z_experience"] = (experience - 1.2) / 1.1

    # Deliberate null feature: weakly tied to field, no effect on any outcome.
    style_weights = np.tile([0.34, 0.18, 0.27, 0.21], (n, 1))
    style_weights[pop["study_field"] == "arts_design"] = [0.48, 0.12, 0.13, 0.27]
    style_weights[pop["study_field"] == "humanities"] = [0.22, 0.20, 0.43, 0.15]
    pop["learning_style"] = np.array(LEARNING_STYLES, dtype=object)[sample_rows(rng, style_weights)]

    prior = (
        0.95
        + 0.42 * pop["z_ability"]
        + 0.24 * pop["z_conscientiousness"]
        + field_values(pop, "grading")
        + rng.normal(0, 0.28, n)
    )
    pop["prior_gpa"] = bounded(prior, 0, 4)
    pop["z_prior"] = (prior - 0.95) / 0.60
