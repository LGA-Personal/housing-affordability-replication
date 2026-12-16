# Housing Affordability Challenge: replication package

Replicates the two final submissions (Pick A = `submission.csv`, Pick B = `housing_affordability_July2026_pickB.csv`) for the
Melissa Data Science "Predicting Housing Affordability in the U.S." Kaggle competition.

One notebook, [`notebooks/housing_affordability_pipeline.ipynb`](notebooks/housing_affordability_pipeline.ipynb), contains all training and inference code
and writes both submission files in a single run (about 15 min on an L4, about 25 min on a T4; see `docs/REPRODUCIBILITY.md`).
No data is bundled; no external datasets are used (`docs/RULES_COMPLIANCE.md`).

## Reproduce on Google Colab (step by step)

1. **Get the data.** On the competition's Data page on Kaggle, download `train.csv`, `test.csv` and `sample_submission.csv`
   (keep them unmodified; the notebook checks their SHA-256 against `data/SHA256SUMS`).
2. **Open the notebook in Colab.** Go to <https://colab.research.google.com> > File > Upload notebook >
   choose `notebooks/housing_affordability_pipeline.ipynb` from this repo.
3. **Choose hardware.** Runtime > Change runtime type > Hardware accelerator **GPU**.
   - **T4** (free tier): matches the submitted files to within about 1e-3 on the 0-100 scale (not byte-exact).
   - **L4** (needs Colab Pro / pay-as-you-go): the hardware the submitted files were generated on (reference run).
4. **Run all** (Runtime > Run all). When the data cell prompts, click *Choose files* and select the three CSVs from step 1.
   The first cell installs the pinned packages `structured-data-models==0.2.1` and `lightgbm==4.6.0`; the Kumo weights
   download automatically from Hugging Face (`nvidia/Kumo-Tabular`, revision `v1.0.1`), so the runtime needs internet access.
5. **Collect outputs.** Files appear in `/content/out/`: `submission.csv` (= Pick A), `housing_affordability_July2026_pickA.csv`,
   `housing_affordability_July2026_pickB.csv`, per-seed members `member_*.csv`, `manifest.json`, `env_versions.json`, `pip_freeze.txt`.
6. **Compare with the submitted files.** The last notebook cell does this if this repo is present next to the notebook.
   Otherwise download `/content/out` and run `python scripts/verify_outputs.py path/to/out`
   (needs pandas and numpy only). It reports byte-identical, within 1e-3, or differs.

Running locally without a GPU is not supported for reproduction (`HC_STUB=1` swaps Kumo for LightGBM as a smoke test only).
The 6,830 seen-ZIP predictions do not use the GPU and reproduce byte-for-byte on CPU anywhere.

## Layout
| path | content |
|---|---|
| `notebooks/housing_affordability_pipeline.ipynb` / `.py` | the full pipeline (the `.py` is the same code in jupytext percent format) |
| `scripts/verify_outputs.py` | compares an output folder with the submitted files |
| `reference/submitted/` | the two files submitted to the competition (+ SHA-256) |
| `reference/l4_run_2026-11-03/` | per-seed members, manifest, environment and log of the L4 run that produced them |
| `data/SHA256SUMS` | checksums of the competition files expected in step 1 |
| `docs/METHODOLOGY.md` | modeling approach, features, validation, blends |
| `docs/REPRODUCIBILITY.md` | environment, versions, determinism, expected differences |
| `docs/RULES_COMPLIANCE.md` | external data / tools statement |
