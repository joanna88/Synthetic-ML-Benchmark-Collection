# Synthetic ML Benchmark Collection

Realistic, reproducible synthetic datasets for practicing and benchmarking machine learning.

> **All records are artificial.** Relationships in the data are simulation assumptions. They are not
> evidence about real people, organizations or events.

## Why synthetic benchmarks

Real datasets rarely tell you which relationships are true, and privacy often limits what can be shared.
Here the full generating process is public. You can check whether a model or an explanation finds what is
really in the data, change one mechanism and compare, and share everything freely.

The datasets are built to behave like real ones: related features, diverse populations, measurement
error, missing values and imbalanced classes.

## Datasets

| ID | Dataset | Domain | Records | Target | Tasks | Kaggle |
|---|---|---|---|---|---|---|
| EDU-001 | [AI Usage & Student Academic Performance](datasets/education_ai/EDU-001_ai_student_performance/README.md) | Education & AI | 20,000 | `final_gpa` | regression, classification, clustering | [dataset](https://www.kaggle.com/datasets/xjoannax88/edu-001-ai-usage-student-academic-performance), [notebook](https://www.kaggle.com/code/xjoannax88/ai-usage-and-student-gpa-eda-and-baseline) |

## Use a dataset

Download the files from the dataset's `data/` folder, or clone the repository:

```bash
git clone https://github.com/joanna88/Synthetic-ML-Benchmark-Collection.git
cd Synthetic-ML-Benchmark-Collection
```

Each dataset has a `train.csv` and a `test.csv`. Both include the target, so you can score your own
models:

```python
import pandas as pd

folder = "datasets/education_ai/EDU-001_ai_student_performance/data"
train = pd.read_csv(f"{folder}/train.csv")
test = pd.read_csv(f"{folder}/test.csv")
```

The [EDU-001 analysis notebook](datasets/education_ai/EDU-001_ai_student_performance/notebooks/exploratory_data_analysis.ipynb)
is a guided tour of the data, from quality checks to a model baseline. Shorter baselines:
[regression](examples/regression_baseline.ipynb),
[classification](examples/classification_baseline.ipynb) and
[clustering](examples/clustering_baseline.ipynb). To run them, install the project as shown below and
then `pip install -e ".[notebooks]"`.

## Generate a dataset

Requires Python 3.12 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd datasets/education_ai/EDU-001_ai_student_performance
python -m generator
```

This rebuilds the published files in `data/`. Use `--output-dir` to write elsewhere, and
`python -m generator --help` for all options.

### With Docker

Docker Compose provides all packages without a local Python installation. From the repository root:

```bash
docker compose run --rm generate      # rebuild the EDU-001 data files
docker compose run --rm test          # lint and run all tests
docker compose up notebook            # JupyterLab; open the 127.0.0.1 link from the log
```

Generator options go at the end, for example
`docker compose run --rm generate --seed 7 --output-dir /app/build/variant`. The repository is mounted
into the container, so output appears in your working copy. On Linux, if your user id is not 1000, run
`export HOST_UID=$(id -u) HOST_GID=$(id -g)` first. After changing dependencies, run
`docker compose build`.

## Reproducibility

- One seed in `config/default.yaml` determines the whole dataset.
- Every generation stage has its own random stream, so changing one stage does not disturb the others.
- `requirements.txt` pins the versions used to build the published files, and each dataset README lists
  their SHA-256 checksums.
- The generator validates the data before writing it, and tests confirm that the published files match the
  code.

## Repository layout

```
datasets/<domain>/<ID>_<name>/   one self-contained dataset
    data/                        train.csv, test.csv
    generator/                   generation code
    config/default.yaml          seed, size, split and adjustable effects
    notebooks/                   data analysis and model baseline
    tests/                       dataset tests
    kaggle/                      Kaggle metadata and publication checklist
    README.md                    dataset description
    data_dictionary.md           every column in detail
shared/                          code used by every generator
tests/                           tests of the shared code
documentation/                   standards and methodology
examples/                        baseline notebooks
Dockerfile, compose.yaml         container setup
```

## Documentation

- [Dataset standards](documentation/dataset_standards.md): what every dataset contains
- [Generation methodology](documentation/generation_methodology.md): how the data is simulated
- [Quality assurance](documentation/quality_assurance.md): checks a dataset passes before release

## License

[MIT](LICENSE), for code and data.
