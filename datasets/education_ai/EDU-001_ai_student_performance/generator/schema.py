"""Published schema of EDU-001: columns, ranges, categories and field parameters."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Working population: published columns plus unpublished internals. "z_*" are
# latent values and "true_*" are values before reporting error.
Population = dict[str, Any]

TARGET = "final_gpa"
ID_COLUMN = "student_id"

# Discipline parameters:
#   share           base population share
#   tech_pull       pull of technology affinity on choosing the field
#   curiosity_pull  pull of curiosity on choosing the field
#   adoption        shift in the log-odds of using AI
#   hours           typical weekly study hours
#   grading         shift in grading leniency on the GPA logit
#   tutor_gain      multiplier on the tutoring benefit
#   shortcut_cost   multiplier on the shortcut cost
FIELDS = pd.DataFrame(
    [
        ("computer_science", 0.17, 0.55, 0.05, 0.90, 19.0, -0.05, 1.30, 1.10),
        ("engineering", 0.16, 0.30, 0.0, 0.45, 21.0, -0.12, 1.15, 1.30),
        ("business", 0.20, 0.0, -0.2, 0.35, 14.0, 0.05, 0.90, 0.80),
        ("health_sciences", 0.14, -0.1, 0.0, -0.15, 22.0, 0.00, 1.00, 1.25),
        ("natural_sciences", 0.10, 0.05, 0.2, 0.10, 20.0, -0.10, 1.10, 1.30),
        ("social_sciences", 0.12, -0.15, 0.05, 0.05, 15.0, 0.05, 0.90, 0.90),
        ("humanities", 0.07, -0.3, 0.2, -0.25, 15.5, 0.08, 0.75, 1.00),
        ("arts_design", 0.04, -0.2, 0.1, -0.40, 14.5, 0.12, 0.60, 0.60),
    ],
    columns=[
        "field",
        "share",
        "tech_pull",
        "curiosity_pull",
        "adoption",
        "hours",
        "grading",
        "tutor_gain",
        "shortcut_cost",
    ],
).set_index("field")

PURPOSES = ["learning_support", "answer_generation", "productivity", "exploration"]
NO_AI_USE = "no_ai_use"
NO_AI_TOOL = "no_tool"
FREQUENCY_LEVELS = ["never", "rarely", "weekly", "several_times_a_week", "daily"]
EXPERIENCE_LEVELS = ["beginner", "intermediate", "advanced"]
LEARNING_STYLES = ["visual", "auditory", "reading_writing", "kinesthetic"]
TOOLS = ["general_chatbot", "coding_assistant", "writing_assistant", "ai_search", "math_solver"]
USE_CASES = [
    "concept_explanation",
    "essay_writing",
    "coding_help",
    "problem_solving",
    "research_summary",
    "exam_preparation",
]
# Published columns in file order.
COLUMNS = [
    "student_id",
    "age",
    "study_field",
    "study_year",
    "prior_gpa",
    "academic_experience",
    "learning_style",
    "ai_tool_preference",
    "ai_usage_frequency",
    "daily_ai_usage_minutes",
    "ai_use_case",
    "ai_dependency_score",
    "ai_output_verification_rate",
    "ai_usage_purpose",
    "weekly_study_hours",
    "independent_study_hours",
    "study_consistency",
    "assignment_completion_time",
    "procrastination_score",
    "attendance_rate",
    "learning_engagement",
    "assignment_score",
    "exam_score",
    "project_score",
    "critical_thinking_score",
    "problem_solving_score",
    "academic_progress",
    "motivation_score",
    "stress_level",
    "sleep_hours",
    "academic_satisfaction",
    "self_confidence",
    "perceived_learning_effectiveness",
    TARGET,
]
# Inclusive valid range of every numeric column.
RANGES = {
    "age": (17, 60),
    "study_year": (1, 5),
    "prior_gpa": (0, 4),
    "daily_ai_usage_minutes": (0, 300),
    "ai_dependency_score": (0, 100),
    "ai_output_verification_rate": (0, 100),
    "weekly_study_hours": (1, 70),
    "independent_study_hours": (0, 70),
    "study_consistency": (0, 100),
    "assignment_completion_time": (0.5, 40),
    "procrastination_score": (1, 10),
    "attendance_rate": (0, 100),
    "learning_engagement": (0, 100),
    "assignment_score": (0, 100),
    "exam_score": (0, 100),
    "project_score": (0, 100),
    "critical_thinking_score": (0, 100),
    "problem_solving_score": (0, 100),
    "academic_progress": (0, 100),
    "motivation_score": (1, 10),
    "stress_level": (1, 5),
    "sleep_hours": (3, 11),
    "academic_satisfaction": (1, 5),
    "self_confidence": (1, 10),
    "perceived_learning_effectiveness": (1, 10),
    TARGET: (0, 4),
}
CATEGORIES = {
    "study_field": list(FIELDS.index),
    "academic_experience": EXPERIENCE_LEVELS,
    "learning_style": LEARNING_STYLES,
    "ai_tool_preference": [*TOOLS, NO_AI_TOOL],
    "ai_usage_frequency": FREQUENCY_LEVELS,
    "ai_use_case": [*USE_CASES, NO_AI_USE],
    "ai_usage_purpose": [*PURPOSES, NO_AI_USE],
}
INTEGER_COLUMNS = [
    "age",
    "study_year",
    "daily_ai_usage_minutes",
    "stress_level",
    "academic_satisfaction",
]
# Columns without missing values.
COMPLETE_COLUMNS = [
    "student_id",
    "age",
    "study_field",
    "study_year",
    "academic_experience",
    "ai_tool_preference",
    "ai_usage_frequency",
    "ai_use_case",
    "ai_usage_purpose",
    "weekly_study_hours",
    "study_consistency",
    "procrastination_score",
    "learning_engagement",
    "assignment_score",
    "exam_score",
    "critical_thinking_score",
    "problem_solving_score",
    "academic_progress",
    TARGET,
]


def field_values(pop: Population, column: str) -> np.ndarray:
    """Look up a ``FIELDS`` parameter for every student.

    Args:
        pop: Population with ``field_idx`` already set.
        column: Column of ``FIELDS``.

    Returns:
        One parameter value per student.
    """
    return FIELDS[column].to_numpy()[pop["field_idx"]]
