# Entry points

There is no separate train / predict split: Kumo-Tabular is a pretrained in-context model, so "training" is feeding the labelled June rows as
context at prediction time. One command runs everything (feature building, 18 Kumo fits+predictions, seen-ZIP model, blending, writing files).

| command | what it does |
|---|---|
| `python run_pipeline.py` | reads `SETTINGS.json`; reads `RAW_DATA_DIR/{train,test,sample_submission}.csv`; writes `SUBMISSION_DIR/submission.csv` (= Pick A), `housing_affordability_July2026_pickA.csv`, `..._pickB.csv`, per-seed `member_*.csv`, `manifest.json`, `env_versions.json`, `pip_freeze.txt` |
| `notebooks/housing_affordability_pipeline.ipynb` | the same code as a Colab notebook (uploads data via a dialog, writes to `/content/out`) |
| `python scripts/verify_outputs.py out data` | compares the outputs with the submitted files (`reference/submitted/`) |

Side effects: pip-installs pinned `torch`, `structured-data-models`, `lightgbm` into the active environment (notebook/pipeline first step) and downloads
the Kumo weights into the Hugging Face cache. The raw data is never modified. `SUBMISSION_DIR` is created if absent and files in it are overwritten.
