# Kaggle publication checklist: EDU-001

## Prepare

- [ ] The [dataset tests](../tests/) pass.
- [ ] The license in `dataset-metadata.json` matches the repository [license](../../../../LICENSE).
      Kaggle offers no MIT option, so the metadata uses `other` and the description names the license.
- [ ] The repository is pushed, so links in the description work.

## Build

From the repository root, with the Kaggle username that will own the dataset:

```bash
python -m shared.kaggle datasets/education_ai/EDU-001_ai_student_performance --owner <username>
```

This writes `build/kaggle/edu-001-ai-usage-student-academic-performance/` with `train.csv`, `test.csv`,
`data_dictionary.md`, `LICENSE` and the completed `dataset-metadata.json`. The dataset README becomes
the description. Generator code, tests and notebooks are not included.

## Publish

New datasets are private by default. With the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli)
installed and signed in:

```bash
kaggle datasets create -p build/kaggle/edu-001-ai-usage-student-academic-performance
```

For a later version, use `kaggle datasets version` with the same `-p` and a message in `-m`.

## Publish the notebook

The [analysis notebook](../notebooks/exploratory_data_analysis.ipynb) is published separately:

1. Create a notebook on Kaggle and import the `.ipynb` file.
2. Add the published dataset as input. The notebook finds the files by the dataset slug.
3. Run all cells and save a version.

## Check on Kaggle

- [ ] The tables in the description display correctly.
- [ ] Both files show 34 columns with descriptions.
- [ ] The tags were accepted. Kaggle ignores tags it does not know.
- [ ] A cover image of at least 560 x 280 pixels is set.
- [ ] The dataset is switched to public.
- [ ] The Kaggle link is added to the dataset table in the main README.
