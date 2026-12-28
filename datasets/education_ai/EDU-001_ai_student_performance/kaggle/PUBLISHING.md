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

This writes `build/kaggle/edu-001-ai-usage-student-academic-performance/` with `train.csv`, `test.csv`
and the completed `dataset-metadata.json`. The dataset README becomes the description, which links to the
license and the data dictionary. Generator code, tests and notebooks are not included.

## Publish

New datasets are private by default. With the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli)
installed and signed in:

```bash
kaggle datasets create -p build/kaggle/edu-001-ai-usage-student-academic-performance
```

For a later version, use `kaggle datasets version` with the same `-p` and a message in `-m`.

## Publish the notebook

The [analysis notebook](../notebooks/exploratory_data_analysis.ipynb) is published separately:

1. Check the username, title and dataset in [`kernel-metadata.json`](kernel-metadata.json).
2. Upload and run the notebook. It starts as private:

   ```bash
   kaggle kernels push -p datasets/education_ai/EDU-001_ai_student_performance/kaggle
   ```

3. When the run has finished without errors, switch the notebook to public on Kaggle and set `is_private`
   to `false`, so that later uploads keep it public.

## Check on Kaggle

- [ ] The tables in the description display correctly.
- [ ] Both files show 34 columns with descriptions.
- [ ] The tags were accepted. Kaggle ignores tags it does not know.
- [ ] A cover image of at least 560 x 280 pixels is set.
- [ ] The dataset is switched to public.
- [ ] The Kaggle link is added to the dataset table in the main README.
