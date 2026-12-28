"""Tests for the EDU-001 generator."""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DATASET_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DATASET_DIR))

from generator import DEFAULT_CONFIG, generate  # noqa: E402
from generator.ai_effects import (  # noqa: E402
    dependency_effect,
    shortcut_effect,
    tutoring_effect,
)
from generator.checks import validate_table  # noqa: E402
from generator.pipeline import STAGES, build_table, simulate_population  # noqa: E402
from generator.schema import COLUMNS, FIELDS, PURPOSES  # noqa: E402

from shared.reproducibility import make_streams  # noqa: E402
from shared.utils import load_config, write_csv  # noqa: E402

CONFIG = load_config(DEFAULT_CONFIG)
EFFECTS = CONFIG["ai_effects"]


def config(**overrides) -> dict:
    return copy.deepcopy(CONFIG) | overrides


def simulate(effects: dict, n: int = 20_000) -> dict:
    return simulate_population(n, effects, make_streams(CONFIG["seed"], STAGES))


@pytest.fixture(scope="module")
def data():
    return generate(config())


@pytest.fixture(scope="module")
def population():
    return simulate(EFFECTS)


def test_published_files_match_generator(data, tmp_path):
    for name, part in zip(["train.csv", "test.csv"], data, strict=True):
        write_csv(part, tmp_path / name)
        expected = pd.read_csv(DATASET_DIR / "data" / name)
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / name), expected)


def test_same_seed_same_data_other_seed_other_data():
    first, second = generate(config(n_students=1000)), generate(config(n_students=1000))
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])
    other = generate(config(n_students=1000, seed=7))
    assert not first[0]["final_gpa"].equals(other[0]["final_gpa"])


def test_split(data):
    train, test = data
    assert (len(train), len(test)) == (16_000, 4_000)
    assert list(train.columns) == list(test.columns) == COLUMNS
    assert set(train["student_id"]).isdisjoint(test["student_id"])
    assert train["final_gpa"].notna().all() and test["final_gpa"].notna().all()
    assert abs(train["final_gpa"].mean() - test["final_gpa"].mean()) < 0.02


def test_validation_rejects_broken_rows(data):
    train, _ = data
    bad = train.copy()
    bad.loc[0, "independent_study_hours"] = bad.loc[0, "weekly_study_hours"] + 1
    with pytest.raises(ValueError, match="independent study"):
        validate_table(bad)
    bad = train.copy()
    bad.loc[0, "final_gpa"] = 4.5
    with pytest.raises(ValueError, match="final_gpa"):
        validate_table(bad)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        (None, "n_students", 10, "n_students"),
        (None, "seed", 1.5, "seed"),
        (None, "sead", 1, "sead"),
        ("split", "test_fraction", 1.0, "test_fraction"),
        ("ai_effects", "tutoring_benefit", "high", "tutoring_benefit"),
        ("missing", "scale", -1, "scale"),
    ],
)
def test_invalid_config_is_rejected(section, key, value, message):
    cfg = config()
    (cfg[section] if section else cfg)[key] = value
    with pytest.raises(ValueError, match=message):
        generate(cfg)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_validation_passes_for_other_seeds(seed):
    generate(config(seed=seed))


def test_validation_passes_without_ai_effects():
    generate(config(ai_effects=dict.fromkeys(EFFECTS, 0.0)))


def test_ids_and_row_order_do_not_reveal_target(data):
    for part in data:
        gpa = part["final_gpa"]
        assert abs(gpa.corr(part["student_id"].rank())) < 0.05
        assert abs(gpa.corr(pd.Series(part.index))) < 0.05


def test_target_shock_reaches_no_feature():
    """Redrawing only the target stage must leave every feature unchanged."""
    streams = make_streams(CONFIG["seed"], STAGES)
    base = build_table(simulate_population(2000, EFFECTS, streams))
    streams = make_streams(CONFIG["seed"], STAGES)
    streams["target"] = np.random.default_rng(999)
    redrawn = build_table(simulate_population(2000, EFFECTS, streams))
    pd.testing.assert_frame_equal(base.drop(columns="final_gpa"), redrawn.drop(columns="final_gpa"))
    assert not base["final_gpa"].equals(redrawn["final_gpa"])


def test_missing_scale_zero_leaves_only_structural_blanks():
    cfg = config(n_students=2000)
    cfg["missing"]["scale"] = 0
    df = pd.concat(generate(cfg))
    blank = df.isna().sum()
    non_users = (df["ai_usage_frequency"] == "never").sum()
    assert blank.pop("ai_output_verification_rate") == non_users
    assert blank.sum() == 0


# --- AI mechanisms -------------------------------------------------------


def one_student(purpose: str, **overrides) -> dict:
    values = {
        "true_minutes": 60, "true_verification": 0.5, "true_dependency": 0.3,
        "true_independent_hours": 8, "z_motivation": 0, "z_prior": 0, "z_conscientiousness": 0,
    }  # fmt: skip
    pop = {k: np.array([v], dtype=float) for k, v in (values | overrides).items()}
    pop["field_idx"] = np.array([overrides.get("field_idx", 0)])
    pop["mix"] = {p: np.array([float(p == purpose)]) for p in PURPOSES}
    return pop


def effect(function, purpose: str, **overrides) -> float:
    return function(one_student(purpose, **overrides), EFFECTS).item()


def test_tutoring_has_inverted_u_dose_and_moderators():
    def f(**kw):
        return effect(tutoring_effect, "learning_support", **kw)

    assert f(true_minutes=60) > f(true_minutes=15) > 0
    assert f(true_minutes=60) > f(true_minutes=240)
    assert f(z_motivation=1) > f(z_motivation=-1)
    assert f(z_prior=-1) > f(z_prior=1)
    assert f(true_verification=0.9) > f(true_verification=0.1)
    fields = list(FIELDS.index)
    assert f(field_idx=fields.index("computer_science")) > f(field_idx=fields.index("arts_design"))


def test_shortcuts_harm_unless_verified_or_buffered():
    def f(**kw):
        return effect(shortcut_effect, "answer_generation", **kw)

    assert f(true_minutes=120) < f(true_minutes=15) < 0
    assert f(true_verification=1.0) == pytest.approx(0)
    assert f(true_independent_hours=20) > f(true_independent_hours=1)


def test_dependency_only_matters_above_threshold():
    assert effect(dependency_effect, "productivity", true_dependency=0.4) == 0
    assert effect(dependency_effect, "productivity", true_dependency=0.8) < 0


def test_ai_effect_on_gpa_is_heterogeneous(population):
    """Same students, same random numbers, AI effects switched off."""
    without = simulate(dict.fromkeys(EFFECTS, 0.0))
    np.testing.assert_array_equal(population["ai_usage_purpose"], without["ai_usage_purpose"])
    delta = pd.Series(population["final_gpa"] - without["final_gpa"])
    by_purpose = delta.groupby(population["ai_usage_purpose"]).mean()
    assert by_purpose["learning_support"] > 0.05
    assert by_purpose["answer_generation"] < -0.05
    assert by_purpose["no_ai_use"] == pytest.approx(0)


def test_shortcuts_are_faster_and_lift_coursework_but_not_exams(data):
    means = pd.concat(data).groupby("ai_usage_purpose").mean(numeric_only=True)
    answers, none = means.loc["answer_generation"], means.loc["no_ai_use"]
    assert answers["assignment_completion_time"] < none["assignment_completion_time"] - 1
    gap = means["assignment_score"] - means["exam_score"]
    assert gap["answer_generation"] > gap["no_ai_use"] + 5


def test_learning_style_is_a_null_feature(data):
    means = pd.concat(data).groupby("learning_style")["final_gpa"].mean()
    assert means.max() - means.min() < 0.05
