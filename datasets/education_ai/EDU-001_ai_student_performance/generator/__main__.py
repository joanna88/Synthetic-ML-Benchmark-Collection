"""Command line entry point: ``python -m generator`` from the dataset folder."""

from __future__ import annotations

import argparse
from pathlib import Path

from shared.reproducibility import sha256
from shared.utils import load_config, write_csv

from .pipeline import DEFAULT_CONFIG, generate
from .schema import TARGET


def main() -> None:
    """Generate the dataset and write ``train.csv`` and ``test.csv``."""
    parser = argparse.ArgumentParser(
        prog="python -m generator", description="Generate the EDU-001 synthetic dataset."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML configuration")
    parser.add_argument("--seed", type=int, help="override the configured seed")
    parser.add_argument("--n-students", type=int, help="override the configured population size")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_CONFIG.parents[1] / "data",
        help="target folder (default: the dataset's data folder)",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        overrides = {"seed": args.seed, "n_students": args.n_students}
        config |= {key: value for key, value in overrides.items() if value is not None}
        train, test = generate(config)
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, part in {"train.csv": train, "test.csv": test}.items():
        path = args.output_dir / name
        write_csv(part, path)
        print(
            f"{name}: {len(part):,} rows x {part.shape[1]} columns, "
            f"{TARGET} mean {part[TARGET].mean():.3f}, sd {part[TARGET].std():.3f}, "
            f"sha256 {sha256(path)}"
        )


if __name__ == "__main__":
    main()
