# Housing Affordability Challenge: replication package

Replicates the two final submissions (Pick A = `submission.csv`, Pick B = `housing_affordability_July2026_pickB.csv`) for the
Melissa Data Science "Predicting Housing Affordability in the U.S." Kaggle competition.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LGA-Personal/housing-affordability-replication/blob/main/notebooks/housing_affordability_pipeline.ipynb)

One notebook, [`notebooks/housing_affordability_pipeline.ipynb`](notebooks/housing_affordability_pipeline.ipynb), contains all training and inference code
and writes both submission files in a single run (about 20 min on an L4, about 40 min on a T4).
No data is bundled; no external datasets are used (`docs/RULES_COMPLIANCE.md`).

## What "reproduced" means here (please read)
The target is the **two files actually submitted to the competition** (`reference/submitted/submission.csv` = Pick A and `housing_affordability_July2026_pickB.csv` = Pick B,
SHA-256 in `reference/submitted/SHA256SUMS`), not any other file in this repository.

The 6,830 seen-ZIP predictions are plain CPU code and match the submitted files exactly on any machine. The 1,704 new-ZIP predictions come from a neural network on a GPU, and GPU floating-point
arithmetic is not bit-identical across GPU models, CUDA/cuBLAS builds or PyTorch versions, even with fixed seeds (explained, with sources, in `docs/REPRODUCIBILITY.md`). So a rerun matches the submitted files:
- **byte-for-byte** on a Colab **L4** GPU with the pinned versions (the hardware the submitted files came from; verified, same SHA-256);
- **to within about 2.4e-4 percentage points on every ZIP** on a free-tier **T4** (RMSE of the difference 2e-5), and to about 1e-4 on an L4 with a newer PyTorch. On the 0-100 target this is a difference in the
  fourth decimal place and changes the competition metric by far less than 1e-5. Please treat agreement to roughly 1e-3 as a successful reproduction.
`scripts/verify_outputs.py` reports the exact differences against the submitted files.

## Reproduce on Google Colab (step by step)

1. **Get the data.** On the competition's Data page on Kaggle, download `train.csv`, `test.csv` and `sample_submission.csv`
   (keep them unmodified; the notebook checks their SHA-256 against `data/SHA256SUMS`).
2. **Open the notebook in Colab** with the badge above (or: <https://colab.research.google.com> > File > Open notebook > GitHub tab >
   `LGA-Personal/housing-affordability-replication`, or upload `notebooks/housing_affordability_pipeline.ipynb`).
   Opened via the badge the repo's `reference/` folder is not on the VM, so the final comparison cell prints a hint; run `scripts/verify_outputs.py` afterwards (step 6).
3. **Choose hardware.** Runtime > Change runtime type > Hardware accelerator **GPU**.
   - **L4** (needs Colab Pro / pay-as-you-go): the hardware the submitted files were generated on; reproduces them **byte-for-byte**.
   - **T4** (free tier): matches the submitted files to within 2.4e-4 points on any ZIP (RMSE of difference 2e-5), not byte-exact.
4. **Run all** (Runtime > Run all). When the data cell prompts, click *Choose files* and select the three CSVs from step 1.
   The first cell installs the pinned packages `torch==2.11.0`, `structured-data-models==0.2.1` and `lightgbm==4.6.0` (if it stops with `RuntimeError: torch was imported before the pinned install`, choose Runtime > Restart session and Run all again; Colab's preinstalled torch at the time of writing is 2.14.1, python 3.13); the Kumo weights
   download automatically from Hugging Face (`nvidia/Kumo-Tabular`, revision `v1.0.1`), so the runtime needs internet access.
5. **Collect outputs.** Files appear in `/content/out/`: `submission.csv` (= Pick A), `housing_affordability_July2026_pickA.csv`,
   `housing_affordability_July2026_pickB.csv`, per-seed members `member_*.csv`, `manifest.json`, `env_versions.json`, `pip_freeze.txt`.
6. **Compare with the submitted files.** If you opened the notebook from a clone/upload of this repo the last cell compares automatically;
   otherwise download `/content/out` to a clone of this repo and run `python scripts/verify_outputs.py path/to/out`
   (needs pandas and numpy only). It reports byte-identical, within 1e-3, or differs.

### Optional: CPU smoke test (not a reproduction)
Kumo needs a GPU, so the new-ZIP values cannot be reproduced on CPU. To check the code path and the seen-ZIP half locally:
put the three CSVs in `data/`, then from the repo root run (`pip install numpy pandas scikit-learn lightgbm torch threadpoolctl` first)
`HC_STUB=1 python notebooks/housing_affordability_pipeline.py` (writes `out/`; stub mode swaps Kumo for LightGBM) and
`python scripts/verify_outputs.py out data`. Expected: the 6,830 seen-ZIP rows are byte-identical to the submitted files, the 1,704 new-ZIP
rows differ, and the script reports DIFFERS overall. On macOS, if Python segfaults inside lightgbm, `import lightgbm` before `torch` (OpenMP clash).
Checksums can be checked with `shasum -a 256 -c data/SHA256SUMS` from inside the folder holding the CSVs.

## Hardware, OS, software (reference runs)
- **Reference (byte-exact):** Google Colab VM: 1x NVIDIA L4 (24 GB, sm_89), 12 vCPU Intel Xeon @ 2.20 GHz, 55.5 GB RAM, Linux 6.6 (Ubuntu, glibc 2.39, Colab image), CUDA 13.0 runtime, cuDNN 9.19, Python 3.13.18 (the 2026-12-16 reference rerun; the original 2026-11-03 run logged Python 3.13.16 and no OS/RAM).
- **Free-tier check:** Colab VM with 1x NVIDIA Tesla T4 (16 GB, sm_75), Xeon @ 2.00 GHz, same software. About 40 min.
- Exact package versions: `requirements.txt`; complete `pip freeze` of each run and the machine description: `reference/*/pip_freeze.txt`, `env_versions.json`.
- Core count, RAM and OS version were not logged in the reference runs (Colab-provisioned VM); the notebook now records `platform`, `cpu_count` and `ram_gb` in `out/env_versions.json`.
- Runs outside Colab: any Linux box with a CUDA GPU, Python 3.11+, `pip install -r requirements.txt`, then `python run_pipeline.py`
  (byte-exact only on the same GPU architecture and library versions, see `docs/REPRODUCIBILITY.md`).

## Layout
| path | content |
|---|---|
| `notebooks/housing_affordability_pipeline.ipynb` / `.py` | the full pipeline (the `.py` is the same code in jupytext percent format) |
| `run_pipeline.py`, `SETTINGS.json`, `entry_points.md` | command-line entry point, the only place paths are set, and the command list |
| `requirements.txt`, `directory_structure.txt` | exact versions; directory tree |
| `scripts/verify_outputs.py` | compares an output folder with the submitted files |
| `reference/submitted/` | the two files submitted to the competition (+ SHA-256) |
| `reference/l4_run_2026-11-03/` | per-seed members, manifest, environment and log of the L4 run that produced the submitted files |
| `reference/l4_run_final_commit_9fd0201/` | rerun of the final public commit via `python run_pipeline.py` on a fresh L4: byte-identical to the submitted files |
| `reference/t4_run_final_commit_9fd0201/` | same rerun on a free-tier T4: max difference 2.0e-4 (Pick A) / 2.4e-4 (Pick B) |
| `reference/l4_run_torch2.11.0/`, `t4_run_torch2.11.0/`, `l4_run_torch2.14.1/` | verification runs of this repo (outputs, `pip_freeze.txt`, logs) |
| `data/SHA256SUMS` | checksums of the competition files expected in step 1 |
| `docs/METHODOLOGY.md`, `docs/METHODOLOGY.pdf` | model summary and the research story: questions, tests, conclusions, how the final model was reached |
| `docs/REPRODUCIBILITY.md`, `docs/REPRODUCIBILITY.pdf` | environment, versions, determinism, expected differences |
| `docs/RULES_COMPLIANCE.md` | external data / tools statement |
