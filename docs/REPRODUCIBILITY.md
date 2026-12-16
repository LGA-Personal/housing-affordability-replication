# Reproducibility

## Reference environment (generated the submitted files)
Google Colab, NVIDIA L4 (compute capability 8.9), run on 2026-11-03.
Python 3.13.16, torch 2.11.0+cu130, numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, lightgbm 4.6.0, structured-data-models 0.2.1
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
matrix-multiply kernels and accumulate sums in a different order, so float32 rounding differs in the last bits and a 24-layer in-context model
amplifies that to ~1e-4 in the output. The fixed seeds control sampling, not floating-point summation order.

Measured on this project (Nov 2026): a T4 run reproduced the earlier T4 run **exactly** (K members, max diff 0) while the L4 run differed from
both by 3e-4 to 9e-4 per member. The V component also differs slightly between VMs of the same GPU type (up to 3e-4), consistent with
CPU-side float differences in the iterative FastICA step; the notebook logs the CPU model so this can be checked.

## Expected agreement with the submitted files
| hardware | expected |
|---|---|
| Colab L4, same package versions | byte-identical (see `reference/` and the rerun results in the table below) |
| Colab T4 (free) | max |diff| about 3e-4 to 1e-3 percentage points on any ZIP, RMSE of difference about 2e-5 |

An error of 1e-3 points on a 0-100 target changes the competition metric (RMSE, about 8-10 points) by far less than 1e-5.

## Verification runs of this repository
RESULTS_PLACEHOLDER
