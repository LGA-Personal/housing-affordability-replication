# External data and tools statement (DRAFT for Logan to confirm)

**Data.** Only `train.csv`, `test.csv` and `sample_submission.csv` from the competition were used. No external datasets, no hand labels,
no probing of the leaderboard to reconstruct labels. The RentIndex (Zillow) and demographic columns are inside the competition files.

**Geography.** All geographic information is derived from columns of the competition files: `State`, `City`, `Metro`, and string prefixes
of the ZIP code itself (`Zip2`, `Zip3`, `Zip4`) plus the ZIP as a number. The leading digits of a US ZIP code encode its postal region; no
lookup table, shapefile, latitude/longitude, Census or other outside source is used. Group statistics (e.g. state / metro / ZIP3 means of income
and rent) are computed from the competition rows themselves.

**Pretrained model (the one item to disclose).** The pipeline uses the open-weight tabular foundation model *Kumo-Tabular* (large) through NVIDIA's
`structured-data-models` 0.2.1 (Apache-2.0 code, <https://github.com/NVIDIA/structured-data-models>; weights
<https://huggingface.co/nvidia/Kumo-Tabular>, tag v1.0.1, OpenMDW-1.1 license). It is used in-context: the competition's labelled rows are given
as context and predictions are made without fine-tuning. It is publicly available to every participant at no cost. Other libraries: PyTorch,
scikit-learn, LightGBM, NumPy, pandas (open source).
**Open question:** whether the competition rules (sections 2.7-2.9) treat publicly available pretrained models as permitted external tools. The
rule text still has to be checked against this paragraph before the confirmation is sent.

**Leakage.** Test-set labels are never present. The July (query-month) features of test ZIPs are used label-free (unsupervised statistics and
rank features over the pool of July rows), which is transductive use of the provided test features.
