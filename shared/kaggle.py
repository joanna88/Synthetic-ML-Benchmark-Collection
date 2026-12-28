"""Build a self-contained Kaggle upload folder for one dataset.

Usage:
    python -m shared.kaggle <dataset folder> --owner <Kaggle username>

The source metadata in ``<dataset folder>/kaggle/dataset-metadata.json`` leaves the
owner open and has no description. Both are filled in here, the description from the
dataset's README. The limits checked below follow the Kaggle CLI documentation:
https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets_metadata.md
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path
from typing import Any

from .validation import require

METADATA_NAME = "dataset-metadata.json"
OWNER_PLACEHOLDER = "INSERT_KAGGLE_USERNAME"
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def validate_metadata(metadata: dict[str, Any], folder: Path) -> None:
    """Check a complete upload folder against the limits of the Kaggle CLI.

    Args:
        metadata: Content of ``dataset-metadata.json``.
        folder: Folder that holds the files listed under ``resources``.

    Raises:
        ValueError: If the metadata is invalid or does not match the files.
    """
    fields = ("title", "subtitle", "description", "id", "licenses", "resources", "keywords")
    absent = [key for key in fields if not metadata.get(key)]
    require(not absent, f"metadata lacks {absent}")
    require(6 <= len(metadata["title"]) <= 50, "title must have 6 to 50 characters")
    require(20 <= len(metadata["subtitle"]) <= 80, "subtitle must have 20 to 80 characters")
    require(len(metadata["licenses"]) == 1, "exactly one license is required")

    owner, _, slug = metadata["id"].partition("/")
    require(owner != OWNER_PLACEHOLDER, "the Kaggle username is not set")
    require(re.fullmatch(r"[A-Za-z0-9-]+", owner) is not None, f"invalid Kaggle owner '{owner}'")
    require(re.fullmatch(r"[a-z0-9-]{6,50}", slug) is not None, f"invalid dataset slug '{slug}'")

    for resource in metadata["resources"]:
        path = folder / resource["path"]
        require(path.is_file(), f"{path.name} is listed but missing")
        if path.suffix == ".csv":
            with path.open(encoding="utf-8", newline="") as handle:
                header = next(csv.reader(handle))
            names = [field["name"] for field in resource["schema"]["fields"]]
            require(names == header, f"metadata fields do not match the columns of {path.name}")


def build_package(dataset_dir: Path, owner: str, output_dir: Path) -> Path:
    """Assemble the data files, documentation and metadata for one Kaggle dataset.

    Args:
        dataset_dir: Dataset folder in this repository.
        owner: Kaggle username or organization slug.
        output_dir: Parent folder of the package. An earlier package of the same
            dataset is replaced.

    Returns:
        The package folder.

    Raises:
        OSError: If a source file is missing.
        ValueError: If the finished package is invalid.
    """
    source = dataset_dir / "kaggle" / METADATA_NAME
    metadata = json.loads(source.read_text(encoding="utf-8"))
    metadata["id"] = metadata["id"].replace(OWNER_PLACEHOLDER, owner)
    # Kaggle shows the title and cover separately and cannot resolve repository paths,
    # so the README heading and local images are dropped.
    readme = (dataset_dir / "README.md").read_text(encoding="utf-8")
    description = re.sub(r"!\[[^\]]*\]\((?!https?://)[^)]*\)\n*", "", readme.partition("\n")[2])
    metadata["description"] = description.strip()

    package = output_dir / metadata["id"].partition("/")[2]
    shutil.rmtree(package, ignore_errors=True)
    package.mkdir(parents=True)
    for resource in metadata["resources"]:
        name = resource["path"]
        candidates = [dataset_dir / "data" / name, dataset_dir / name, REPOSITORY_ROOT / name]
        found = next((path for path in candidates if path.is_file()), None)
        if found is None:
            raise FileNotFoundError(f"{name} is listed in {source} but does not exist")
        shutil.copyfile(found, package / name)
    text = json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    (package / METADATA_NAME).write_text(text, encoding="utf-8")
    validate_metadata(metadata, package)
    return package


def main() -> None:
    """Build the package named on the command line."""
    parser = argparse.ArgumentParser(
        prog="python -m shared.kaggle", description="Build a Kaggle upload folder."
    )
    parser.add_argument("dataset_dir", type=Path, help="dataset folder")
    parser.add_argument("--owner", required=True, help="Kaggle username or organization slug")
    parser.add_argument("--output-dir", type=Path, default=REPOSITORY_ROOT / "build" / "kaggle")
    args = parser.parse_args()
    try:
        package = build_package(args.dataset_dir, args.owner, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"Package ready: {package}")


if __name__ == "__main__":
    main()
