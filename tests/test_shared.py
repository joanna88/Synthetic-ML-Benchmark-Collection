"""Tests for the shared package."""

import json

import numpy as np
import pandas as pd
import pytest

from shared.distributions import bounded, correlated_normals, heap, likert, sample_rows
from shared.kaggle import build_package
from shared.missing_data import mask_values
from shared.reproducibility import make_streams
from shared.splitting import stratified_split
from shared.utils import load_config
from shared.validation import check_duplicates, check_missing_shares, check_split, check_variation


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"id": np.arange(1003), "x": rng.normal(size=1003), "y": rng.random(1003)})


def test_sample_rows_follows_weights():
    draws = sample_rows(np.random.default_rng(0), np.tile([0.0, 1.0, 3.0], (20_000, 1)))
    shares = np.bincount(draws, minlength=3) / len(draws)
    np.testing.assert_allclose(shares, [0, 0.25, 0.75], atol=0.02)


def test_transformations():
    np.testing.assert_allclose(bounded(np.array([-50.0, 0.0, 50.0]), 1, 10), [1, 5.5, 10])
    assert likert(np.array([-1.0, 0.5, 2.0]), [0, 1]).tolist() == [1, 2, 3]
    np.testing.assert_allclose(heap(np.array([12.4, 12.6]), 5), [10, 15])


def test_correlated_normals():
    target = np.array([[1.0, 0.6], [0.6, 1.0]])
    draws = correlated_normals(50_000, target, np.random.default_rng(0))
    np.testing.assert_allclose(np.corrcoef(draws.T), target, atol=0.02)


def test_streams_are_reproducible_and_independent():
    first, second = make_streams(1, ["a", "b"]), make_streams(1, ["a", "b", "c"])
    first["a"].random(10)
    assert first["b"].random() == second["b"].random()
    assert second["a"].random() != second["c"].random()


def test_mask_values_uses_row_rates_and_keeps_input(table):
    masked = mask_values(
        table, {"x": np.where(table["id"] < 500, 1.0, 0.0)}, np.random.default_rng(0)
    )
    assert masked["x"].isna().sum() == 500
    assert table["x"].notna().all()


@pytest.mark.parametrize("n_strata", [1, 7, 10])
def test_stratified_split_is_exact_and_disjoint(table, n_strata):
    train, test = stratified_split(table, "y", 0.2, n_strata, np.random.default_rng(0))
    check_split(train, test, "id", "y", 1003, 201)


def test_checks_reject_bad_tables(table):
    with pytest.raises(ValueError, match="duplicate records"):
        check_duplicates(pd.concat([table, table.iloc[[0]]]), "id")
    with pytest.raises(ValueError, match="nearly constant"):
        check_variation(table.assign(x=1.0))
    with pytest.raises(ValueError, match="missing values"):
        check_missing_shares(table, {"x": 0.1})
    with pytest.raises(ValueError, match="same id"):
        check_split(table, table, "id", "y", 2006, 1003)


@pytest.mark.parametrize("text", ["", "- 1", "a: [1"])
def test_load_config_rejects_invalid_files(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=r"config\.yaml"):
        load_config(path)


@pytest.fixture
def dataset(tmp_path):
    folder = tmp_path / "dataset"
    (folder / "data").mkdir(parents=True)
    (folder / "kaggle").mkdir()
    (folder / "data" / "train.csv").write_text("a,b\n1,2\n")
    (folder / "README.md").write_text("# Title\n\n![Cover](kaggle/cover.png)\n\nDescription.\n")
    return folder


def write_metadata(folder, **overrides):
    metadata = {
        "title": "Example dataset",
        "subtitle": "A subtitle of sufficient length",
        "id": "INSERT_KAGGLE_USERNAME/example-dataset",
        "licenses": [{"name": "other"}],
        "keywords": ["tabular"],
        "resources": [
            {"path": "train.csv", "schema": {"fields": [{"name": "a"}, {"name": "b"}]}},
            {"path": "LICENSE"},
        ],
    }
    (folder / "kaggle" / "dataset-metadata.json").write_text(json.dumps(metadata | overrides))


def test_kaggle_package_is_complete(dataset, tmp_path):
    write_metadata(dataset)
    package = build_package(dataset, "owner", tmp_path / "out")
    names = {path.name for path in package.iterdir()}
    assert names == {"train.csv", "LICENSE", "dataset-metadata.json"}
    metadata = json.loads((package / "dataset-metadata.json").read_text())
    assert metadata["id"] == "owner/example-dataset"
    assert metadata["description"] == "Description."


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"title": "x"}, "title"),
        ({"subtitle": "short"}, "subtitle"),
        ({"licenses": []}, "licenses"),
        ({"resources": [{"path": "train.csv", "schema": {"fields": [{"name": "a"}]}}]}, "columns"),
    ],
)
def test_kaggle_package_rejects_bad_metadata(dataset, tmp_path, overrides, message):
    write_metadata(dataset, **overrides)
    with pytest.raises(ValueError, match=message):
        build_package(dataset, "owner", tmp_path / "out")
