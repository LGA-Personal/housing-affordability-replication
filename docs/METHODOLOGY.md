# Methodology (first draft, edit freely)

## Problem
Predict `AffordabilityPercentageTrue` for 8,534 ZIPs in July 2026. Score = 0.2 RMSE(seen ZIPs) + 0.8 RMSE(new ZIPs).
Training data: May and June 2026 (6,830 ZIPs each). July test: 6,830 seen ZIPs and 1,704 ZIPs never labelled. New ZIPs carry 80% of the score.

## Two sub-problems
**Seen ZIPs (6,830).** The June label is the base prediction (persistence).
- Pick B: persistence only.
- Pick A: June label + a LightGBM correction (5 seeds averaged) trained on May-to-June pairs of all ZIPs (inputs: features and the earlier label;
  target: the demeaned month-over-month change) + half of the mean May-to-June drift (-0.332 points). ZIP-grouped cross-validation: RMSE 1.216 (no drift),
  1.170 (full drift) vs 1.252 for pure persistence.

**New ZIPs (1,704).** Three in-context Kumo-Tabular (large) pipelines, each fitted on the 6,830 June labels paired with the **July** features of the
same ZIPs ("current view"), 4 estimator passes, point prediction = mean of 999 predicted quantiles, 6 seeds each (6021-6026), averaged:
| component | features |
|---|---|
| V | engineered set (group-relative deltas vs ZIP3/state/metro, ZIP3/ZIP4/state/metro target encodings with ZIP-grouped inner folds, rent fill) + ICA(14)/PCA/FactorAnalysis(10) of demographics |
| K | raw row features + numeric ZIP position + string geo categoricals (State, City, Metro, Zip2/3/4), nothing else |
| R | V's spatial set without ICA/PCA/FA, plus month-pure within-group percentile ranks and share-of-total ratios |
- Pick A new ZIPs = 0.375 V + 0.375 K + 0.25 R (R weight from cross-fitted NNLS, mean 0.25).
- Pick B new ZIPs = 0.4 V + 0.6 K.
All predictions clipped to [0, 100].

## Key decisions
- **Current-view training.** Using June features next to June labels scored better on May-to-June validation but predicted new ZIPs about 4 points low
  in July, because July features shift (e.g. household size +2.2%). A seen-ZIP holdout from July features exposed this; July features are therefore paired with labels.
- **No leakage across ZIPs.** Validation held out whole ZIPs (state-stratified 5-fold, seed 0); target encodings use ZIP-grouped inner folds.
- Errors of V, K and R are ~0.95 correlated; the blend beats each (new-ZIP OOF RMSE: K 10.44, V 10.41, 50/50 10.31).

## Validation summary (new-ZIP OOF, May labels to June)
Single models about 10.4; blend about 10.3; with R about 10.2 (see notebook sanity-check cell and the research repository for the full experiment history).
Public leaderboard for the earlier single-Kumo submission was about 8.3. *(Final public/private leaderboard scores to be added by the author.)*
