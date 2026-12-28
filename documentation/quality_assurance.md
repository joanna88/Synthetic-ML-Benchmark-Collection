# Quality assurance

## Checks during generation

The generator stops with an error, and writes nothing, if one of these fails:

- **Configuration:** unknown or missing keys, wrong types, values outside their limits
- **Schema:** column order, unique ids, numeric types, ranges, allowed categories, required values
- **Records:** no duplicates apart from the id
- **Logic:** rules between columns, such as a part never exceeding its total
- **Split:** same schema, exact sizes, no shared ids, similar target distribution
- **Distributions** (large samples only): missing shares as configured, no near-constant column, plausible
  target, no pile-up at a limit, no near-empty group, expected direction of key relationships, no single
  feature that nearly determines the target

## Tests

Each dataset tests that:

- the published files match the generator and the checksums in the README
- the same seed gives the same data, and another seed gives different data
- validation rejects broken rows and invalid configurations
- redrawing the target's shock changes no feature, and row order and ids say nothing about the target
- each documented mechanism has the documented shape
- the README, data dictionary and Kaggle metadata match the data

From the repository root:

```bash
pip install -r requirements.txt
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest tests
pytest datasets/education_ai/EDU-001_ai_student_performance
```

Run each dataset's tests separately, because every dataset has its own package called `generator`. The
workflow in `.github/workflows/ci.yml` runs the same commands.

## Before release

- Train simple baselines on harder and easier feature sets. A near-perfect score suggests leakage, and a
  score near the mean predictor suggests too little signal.
- Compare a linear and a nonlinear model, and report the result even if the difference is small.
- Run all notebooks and look at the plots.
- Check every number in the README against the published files.
- Work through the dataset's `kaggle/PUBLISHING.md`.
