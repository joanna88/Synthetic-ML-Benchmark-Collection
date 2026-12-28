# Dataset standards

Every dataset in the collection meets these requirements.
[EDU-001](../datasets/education_ai/EDU-001_ai_student_performance/) is the reference example.

## Location and name

`datasets/<domain>/<ID>_<short_name>/`, for example
`datasets/education_ai/EDU-001_ai_student_performance/`. Ids are never reused.

The id is a domain prefix and a three-digit number. The prefix is unique to the domain folder: `EDU` for
`education_ai`. Folder names use `snake_case` after the id.

## Required files

| Path | Content |
|---|---|
| `data/train.csv`, `data/test.csv` | The published data. Both include the target. |
| `generator/` | Package that runs with `python -m generator` |
| `config/default.yaml` | The exact settings behind the published files |
| `tests/` | Tests described in [quality assurance](quality_assurance.md) |
| `notebooks/exploratory_data_analysis.ipynb` | Executed report with data quality, exploration and a model baseline; see below |
| `kaggle/dataset-metadata.json` | Title, subtitle, tags, license, files and columns for Kaggle |
| `kaggle/dataset-cover-image.png` | Cover image for Kaggle and the dataset README |
| `kaggle/kernel-metadata.json` | Settings for publishing the notebook on Kaggle |
| `kaggle/PUBLISHING.md` | Publication checklist |
| `README.md` | Public description, also used on Kaggle; see below |
| `data_dictionary.md` | Every column: type, range or values, missing share, meaning |

## README structure

Every dataset README has these sections in this order. EDU-001 shows the expected content.

1. Title, short description and disclosure
2. Overview
3. Objectives and use cases
4. Dataset characteristics
5. Files
6. Feature descriptions
7. Data generation
8. Relationships and simulation assumptions
9. Target variable
10. Train/test split
11. Recommended machine learning tasks
12. Evaluation metrics
13. Limitations and responsible interpretation
14. Reproducibility
15. Citation and attribution
16. License
17. Related repository

The README is published on Kaggle without the rest of the repository, so use absolute links.

## Notebook

The notebook runs from top to bottom without the rest of the repository, both locally and on Kaggle.

- Follow the ten sections of the EDU-001 notebook, and choose analyses that fit the domain and target.
- Reuse its title banner, KPI cards, text panels and color palette.
- Explore the training file only. Choose models by cross-validation and score the test file once.
- Calculate the numbers in findings in code, so the text cannot drift from the data.

## File format

- CSV, UTF-8, comma-separated, `\n` line endings, one header row, no index column.
- Column names in `snake_case`. Units are in the name or in the data dictionary.
- A blank cell means missing. A category such as "does not use AI" gets its own text value. Avoid
  `none`, `null` and `NA`, which many readers turn into missing values.
- The target is the last column and is never missing.

## Disclosure

Each README states near the top that all records are artificial and that the relationships are
simulation assumptions, not empirical evidence. Data must not contain names of real people, companies
or products.
