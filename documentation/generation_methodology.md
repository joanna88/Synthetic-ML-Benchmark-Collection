# Generation methodology

## Principles

1. **Simulate causes, not columns.** Start from a few correlated hidden traits, then generate each
   column from its causes. Correlations then have an explanation.
2. **Write mechanisms as code.** Important effects are named functions with a docstring that states
   their shape and moderators.
3. **Separate truth from measurement.** Outcomes depend on true values. The published column is the
   true value plus reporting error and rounding.
4. **Let effects vary.** Use interactions, thresholds and saturation where the domain suggests them.
5. **Keep part of the outcome unexplained.** The target gets its own random shock, so no model can
   reach a perfect score.

## Preventing leakage

- Never compute a feature from the target.
- Never use a sample statistic (mean, rank, quantile) in a feature. Use fixed constants.
- State when each feature is observed relative to the target.
- Give the target a shock that reaches no other column.

## Reproducibility

`shared.reproducibility.make_streams` gives each stage its own random stream derived from one seed.
Changing the random draws of one stage does not change those of another, which makes counterfactual
runs possible: change one effect, keep the seed, and compare the same individuals. Add new stages at
the end of the list, because streams depend on position.

## Missing values

Use more than one pattern and document each one: undefined values, completely at random, dependent on
another column, and dependent on the value itself. Never use the target to decide what is missing.

## Shared code

| Module | Purpose |
|---|---|
| `shared/distributions.py` | Correlated normals, category sampling, bounded scales, ordinal levels, rounding |
| `shared/missing_data.py` | Blank out cells by column or row probability |
| `shared/splitting.py` | Stratified train/test split |
| `shared/validation.py` | Schema, duplicate, variation, missing-value and split checks |
| `shared/reproducibility.py` | Random streams and checksums |
| `shared/utils.py` | Configuration loading and CSV output |
| `shared/kaggle.py` | Kaggle upload package |
