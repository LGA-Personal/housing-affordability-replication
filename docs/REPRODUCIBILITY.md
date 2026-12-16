# Reproducibility

The reference is always the **two files actually submitted** (`reference/submitted/`). Seen-ZIP values reproduce exactly everywhere; new-ZIP values (GPU) reproduce byte-for-byte on the original hardware/software and to about 1e-4 to 2.4e-4 points elsewhere.

## Reference environment (generated the submitted files)
Google Colab, NVIDIA L4 (compute capability 8.9), run on 2026-11-03.
Python 3.13.16 (rerun: 3.13.18), torch 2.11.0+cu130, numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, lightgbm 4.6.0, structured-data-models 0.2.1
(`reference/l4_run_2026-11-03/env_versions.json`). Seeds: 6021-6026 for each of the three Kumo components (`manifest.json`).
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)`, `cudnn.deterministic=True` are set by the notebook.
Kumo weights: Hugging Face `nvidia/Kumo-Tabular`, git tag `v1.0.1` (commit b2f5a9d6...), pinned inside `structured-data-models` 0.2.1.

### Package version evidence
Every run used `structured-data-models` 0.2.1: PyPI shows 0.2.0 (2026-10-14 16:12 UTC), 0.2.1 (17:12 UTC) and 0.3.0 (2026-11-20);
all experiment notebooks were executed between Oct 22 and Nov 1 with an unpinned `pip install`, and their saved outputs print
`Successfully installed structured-data-models-0.2.1`. The final notebook pins `==0.2.1`.

## What is deterministic, and what is not
| part | result across machines |
|---|---|
| Seen ZIPs (6,830; LightGBM on CPU, June labels) | byte-identical everywhere (verified on L4 reference vs an Apple-silicon CPU run with different pandas/sklearn versions) |
| New ZIPs (1,704; Kumo on GPU) | byte-identical on the same GPU architecture and software stack; differs by ~5e-4 points between a T4 and an L4 |

Why the GPU result depends on the chip: NVIDIA documents that cuBLAS routines "generate the same bit-wise results at every run when executed
on GPUs with the same architecture and the same number of SMs", while bit-wise reproducibility is not guaranteed across toolkit versions
([cuBLAS docs, Results Reproducibility](https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility)). PyTorch states that
"completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms" and that results
"may not be reproducible between CPU and GPU executions, even when using identical seeds"
([PyTorch randomness notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)). A T4 (sm_75) and an L4 (sm_89) select different
matrix-multiply kernels and accumulate sums in a different order, so float32 rounding differs in the last bits and a deep transformer
amplifies that to ~1e-4 in the output. The fixed seeds control sampling, not floating-point summation order.

Measured on this project: in Nov 2026 a T4 rerun reproduced the earlier (also T4) run exactly for the K members, while an L4 differed by 3e-4 to 9e-4 per member.
The verification runs below show the same: L4 vs L4 identical, T4 vs L4 about 2e-4.

## Expected agreement with the submitted files
| hardware | expected |
|---|---|
| Colab L4 (paid), pinned versions as installed by the notebook | byte-identical |
| Colab T4 (free tier) | max abs difference about 2e-4 percentage points on any ZIP, RMSE of difference about 2e-5 |

An error of 2e-4 points on a 0-100 target changes the competition metric (RMSE, about 8-10 points) by far less than 1e-5.

## Running on other hardware or outside Colab
The notebook and `run_pipeline.py` also run on any Linux machine with an NVIDIA CUDA GPU (setup commands in the README section "Running outside Colab"). Use a fresh virtualenv with `requirements.txt`. Results should agree with the submitted files to roughly 1e-4 to 2.5e-4 points per ZIP; byte-identical output is only expected on an L4 with the pinned versions. This path has not been run directly, only inferred from the Colab runs.

## Verification runs of this repository
All runs below used the notebook in this repository on Colab on 2026-12-15/16, same data (SHA-256 checked), same seeds, `structured-data-models` 0.2.1.
Outputs are stored under `reference/`.

| run | torch | GPU | vs submitted `submission.csv` (Pick A) | vs submitted Pick B |
|---|---|---|---|---|
| `l4_run_torch2.11.0` | 2.11.0+cu130 (pinned, as in the reference run) | L4 | **byte-identical** (SHA-256 5764f2c0...) | **byte-identical** (SHA-256 5f02b8ef...) |
| `l4_run_final_commit_9fd0201` (public repo cloned on a fresh L4 VM, `python run_pipeline.py`) | 2.11.0+cu130 | L4 | **byte-identical** | **byte-identical** |
| `t4_run_final_commit_9fd0201` (same, on a T4) | 2.11.0+cu130 | T4 | max 2.04e-4 (RMSE 1.8e-5) | max 2.39e-4 (RMSE 2.0e-5) |
| `l4_run_torch2.14.1` | 2.14.1+cu130 (Colab default today) | L4 | max 1.1e-4, RMSE 1.0e-5 | max 1.25e-4, RMSE 1.1e-5 |
| `t4_run_torch2.11.0` | 2.11.0+cu130 (pinned) | T4 (free tier hardware) | max 2.0e-4, RMSE 1.8e-5 | max 2.4e-4, RMSE 2.0e-5 |

Findings:
- **Byte-exact reproduction works** on an L4 with the pinned stack, on a different VM (CPU, Python 3.13.18 vs 3.13.16) than the original run,
  so the result does not depend on the particular VM.
- Colab's preinstalled torch moved from 2.11.0 (Nov 3) to 2.14.1 (Dec 15). A different torch changes the last digits (1e-4); this is why the notebook
  installs `torch==2.11.0` itself. Do not skip the pinned install.
- A T4 differs from the submitted L4 outputs by at most 2.4e-4 points on any ZIP (float32 kernel selection per GPU architecture, see above).

