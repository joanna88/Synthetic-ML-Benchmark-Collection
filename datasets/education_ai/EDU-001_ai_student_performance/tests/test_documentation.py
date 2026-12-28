"""Tests that the EDU-001 documentation and metadata match the published data."""

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from shared.kaggle import build_package
from shared.reproducibility import sha256

DATASET_DIR = Path(__file__).resolve().parents[1]
README = (DATASET_DIR / "README.md").read_text(encoding="utf-8")
DICTIONARY = (DATASET_DIR / "data_dictionary.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def data():
    files = [pd.read_csv(DATASET_DIR / "data" / name) for name in ("train.csv", "test.csv")]
    return pd.concat(files)


@pytest.mark.parametrize("name", ["train.csv", "test.csv"])
def test_readme_checksums(name):
    documented = re.search(rf"^{re.escape(name)}\s+([0-9a-f]{{64}})$", README, re.MULTILINE)
    assert documented is not None
    assert documented[1] == sha256(DATASET_DIR / "data" / name)


def test_readme_lists_features_in_order(data):
    section = README.partition("## Feature descriptions")[2].partition("\n## ")[0]
    assert re.findall(r"^\| `(\w+)`", section, re.MULTILINE) == list(data.columns[:-1])


def test_dictionary_columns_and_missing_shares(data):
    rows = re.findall(r"^\| `(\w+)` \|[^|]+\|[^|]+\| ([\d.]+)% \|", DICTIONARY, re.MULTILINE)
    assert [name for name, _ in rows] == list(data.columns)
    for name, share in rows:
        assert float(share) == pytest.approx(100 * data[name].isna().mean(), abs=0.051), name


def test_readme_class_shares(data):
    classes = pd.cut(data["final_gpa"], [0, 2, 3, 3.5, 4.01], right=False)
    actual = classes.value_counts(normalize=True, sort=False).mul(100).round().astype(int)
    section = README.partition("## Target variable")[2].partition("\n## ")[0]
    assert [int(share) for share in re.findall(r"(\d+)% \|$", section, re.MULTILINE)] == list(
        actual
    )


def test_kaggle_package(tmp_path):
    package = build_package(DATASET_DIR, "owner", tmp_path)
    names = {path.name for path in package.iterdir()}
    assert names == {
        "train.csv", "test.csv", "data_dictionary.md", "LICENSE", "dataset-metadata.json",
    }  # fmt: skip
    metadata = json.loads((package / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert README.startswith(f"# {metadata['title']}\n")
    # Relative links would break outside the repository.
    assert not re.findall(r"\]\((?!https://)", metadata["description"])
