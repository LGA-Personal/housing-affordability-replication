# External data and tools statement

**Data.** Only `train.csv`, `test.csv` and `sample_submission.csv` from the competition were used. No external datasets, no hand labels,
no probing of the leaderboard to reconstruct labels. The RentIndex (Zillow) and demographic columns are inside the competition files.

**Geography.** All geographic information is derived from columns of the competition files: `State`, `City`, `Metro`, and string prefixes
of the ZIP code itself (`Zip2`, `Zip3`, `Zip4`) plus the ZIP as a number. The leading digits of a US ZIP code encode its postal region; no
lookup table, shapefile, latitude/longitude, Census or other outside source is used. Group statistics (e.g. state / metro / ZIP3 means of income
and rent) are computed from the competition rows themselves.

**Pretrained model.** The pipeline uses the open-weight tabular foundation model *Kumo-Tabular* (large) through NVIDIA's
`structured-data-models` 0.2.1 (Apache-2.0 code), in-context only (the competition's labelled rows are the context; no fine-tuning).
- Code: <https://github.com/NVIDIA/structured-data-models>
- Weights: <https://huggingface.co/nvidia/Kumo-Tabular> (tag v1.0.1), licensed OpenMDW-1.1; free for every participant to download.
- Description: <https://huggingface.co/blog/nvidia/kumo-tabular>. Kumo-Tabular was pretrained only on synthetic, artificially generated
  data, so it was not trained on the competition's targets.
Rule 2.7(a) states that "the use of publicly available pretrained machine learning models is permitted, provided the model is available to all
Participants free of charge or under a license compatible with these Rules, and was not trained on data containing the Competition targets."
Kumo-Tabular meets each condition. Other libraries (open source): PyTorch, scikit-learn, LightGBM, NumPy, pandas.

**Leakage.** Test-set labels are never present. The July (query-month) features of test ZIPs are used label-free (unsupervised statistics and
rank features over the pool of July rows), which is transductive use of the provided test features.
