# Winning-model documentation: model summary and research story

*Draft written from the project's experiment records; follows the Kaggle "Winning Model Documentation Guidelines" (section A). Items marked **[Logan]** need your input.
All RMSE numbers are out-of-fold (OOF) on the "new-ZIP" task unless stated; the competition score is 0.2 x RMSE(seen ZIPs) + 0.8 x RMSE(new ZIPs).*

## A1. Competition and team
- Competition: Predicting Housing Affordability in the U.S. (Melissa Data Science, Kaggle community competition)
- Team name / private leaderboard score / place: **[Logan]**
- Name, location, email: **[Logan]**

## A2. Background
**[Logan]** academic/professional background; prior experience that helped; why you entered; time spent. Suggested framing for "who did what": the work was
done by one competitor using Claude (Anthropic) as an AI coding assistant for code, experiments and analysis. **[Logan: confirm how you want this described.]**

## A3. Summary
The task has two parts. For the 6,830 **seen ZIPs** (labelled in May and June) the best predictor is the June label, nudged by a small LightGBM correction
and the average May-to-June drift. For the 1,704 **new ZIPs** (80% of the score) I used NVIDIA's pretrained in-context tabular foundation model Kumo-Tabular
(large): the 6,830 June labels, paired with the same ZIPs' July features, are the context, and the model predicts the new ZIPs' July values with no fine-tuning.
Three differently-featured Kumo pipelines (V: engineered spatial features plus ICA/PCA/factor-analysis rotations; K: raw columns plus ZIP position and
geography codes; R: spatial features plus within-group percentile ranks and share-of-total ratios) are each run with six seeds and blended
(Pick A 0.375 V + 0.375 K + 0.25 R; Pick B 0.4 V + 0.6 K). The decisive modelling choice was pairing labels with **July** (current-month) features, because July's
feature distribution shifts and the more accurate-looking alternative was about 4 points too low in July. Everything runs in one notebook in about 20 minutes on an
L4 GPU (about 40 minutes on a T4); no data other than the three competition files is used.

## A4. Feature selection / engineering
Geography comes only from competition columns: `State`, `City`, `Metro`, the ZIP as a number, and string prefixes of the ZIP (ZIP2/ZIP3/ZIP4, the postal-region digits).
No external geographic data. Feature groups (code: `notebooks/housing_affordability_pipeline.py`):
- **Base:** the 12 numeric columns plus logs of income, rent and sample size, rent-to-income, kids per adult, income per person/adult, owner share x income.
- **Rent fill (V, R):** missing `RentIndex` is replaced by the state median of (12 x rent / income) times the ZIP's own income / 12.
- **Group-relative deltas (V, R):** each ZIP's feature minus the leave-self-out mean of the other ZIPs in its ZIP3, state and metro.
- **Target encodings (V, R):** ZIP3, ZIP4, state and metro mean of the label (smoothed, strength 5), computed with ZIP-grouped inner folds on context rows so a ZIP never sees its own label.
- **Unsupervised rotations (V only):** ICA(14), PCA and factor analysis(10) of 14 standardised core features, fitted on the label-free pool of all July rows.
- **Rank and ratio blocks (R only):** percentile of each ZIP within its state / metro / city / ZIP3 / nation (same month), and shares of group totals (households, renters, kids, seniors).
- **K:** raw columns plus numeric ZIP, ZIP3 and string geography; nothing else.
Importance evidence (the in-context model has no native importance score, so these are ablations, LightGBM screen, new-ZIP OOF): row features + ZIP codes 13.92 ->
+ group-relative deltas and target encodings 12.49 (the spatial context gives about 1.4 RMSE); missing-rent handling and kNN-neighbour features change less than 0.1;
adding ICA/PCA/FA to LightGBM 12.14 -> 11.49, and to Kumo about 0.03 (10.441 -> 10.410-10.418).

## A5. Training methods and ensembling
- **New ZIPs:** Kumo-Tabular large (pretrained, Apache-2.0 code / OpenMDW-1.1 weights, trained on synthetic data only), 4 internal estimator passes, point prediction = mean of its 999 predicted quantiles, clipped to [0, 100]. V, K and R each run with seeds 6021-6026 and are averaged per component.
- **Blend weights:** the R weight 0.25 is the mean cross-fitted non-negative-least-squares weight over five fold seeds (0.16-0.32); V and K share the rest equally (A). Pick B is a hand-set safer 0.4 V + 0.6 K.
- **Seen ZIPs:** Pick B = June label. Pick A = June label + LightGBM correction (5 seeds) trained on May-to-June changes + half the mean drift (-0.33).

## A6. Interesting findings
- **The July trap.** Pairing June labels with June features gave better May-to-June validation but predicted new ZIPs about 4 points low in July (July household size is +2.2% vs June, while May-to-June was -0.4%). Only a proxy built from July features exposed it (hold out 20% of the seen ZIPs, predict from July features, compare with June labels: own-month mean 40.5 vs June mean 44.8; current-month 44.6). Validation alone would have shipped the biased model.
- **Diversity beats cleverness.** The reliable gains came from blending Kumo pipelines with different feature views (error correlation 0.95), not from any single feature trick.
- **Leaks we caught ourselves:** a "neighbour residual" post-processor appeared to give -0.14 RMSE but was a leak (OOF residuals of other folds contain the evaluated ZIP's label); a missing-rent indicator is a train/test shift trap (10% missing in training, 0.1% in July).
- **The target is not a formula:** rent/income alone has Spearman 0.31-0.46 with it; state/region dominates. Most new-ZIP error is the unobserved regional housing-cost level.

## A7. Simple model
Component K alone (raw columns + ZIP position + geography codes, one Kumo seed) scores new-ZIP OOF about 10.44 against about 10.2-10.3 for the final blend; plus June-label persistence for seen ZIPs (RMSE 1.252 vs 1.17-1.22). That is about 98% of the final accuracy with one model, one seed, about 16 seconds on an L4. **[Logan: confirm you are happy with this framing.]**

## A8. Execution time
Whole notebook: about 20 min (L4), about 40 min (T4), of which the final 18 Kumo runs are about 11 min on an L4 (per seed: V 55 s, K 16 s, R 38 s) and the rest is the bias check and sanity checks. Inference for new ZIPs is part of the same run. No training.

## A9. References
- NVIDIA structured-data-models: <https://github.com/NVIDIA/structured-data-models>; Kumo-Tabular: <https://huggingface.co/nvidia/Kumo-Tabular>, <https://huggingface.co/blog/nvidia/kumo-tabular>.
- Competition data dictionary cites Zillow Research (RentIndex); Harvard JCHS (2025) for context.

---

# How we got here: questions, tests, conclusions

**Protocol.** After an early phase with ad-hoc splits, every experiment used one shared out-of-fold protocol: five state-stratified, ZIP-disjoint folds; May labels of the other folds are the context;
the held-out ZIPs' June features are the query; score on their June labels. This mimics "predict ZIPs that have no label". 300+ OOF prediction columns were stored so any later idea could be tested as
"does it improve the current best blend, with weights fit on other folds?" (NNLS, cross-fitted, ZIP-bootstrap confidence intervals, four to five fold seeds).

## 1. First facts (EDA)
Exactly two labelled months (May, June), the same 6,830 ZIPs; July test = 6,830 seen + 1,704 never labelled. May-to-June persistence RMSE is 1.252 (mean change -0.33), so
seen ZIPs are nearly solved and the score is decided by the 80%-weight new ZIPs. Time-series and forecasting models do not apply with a two-point history (best seen-ZIP gain about 0.06 RMSE).

## 2. Choosing the base model
*Question: what predicts a ZIP with no label best?* In the first Colab notebooks (fixed split, seed 5960, four to five thousand context ZIPs) we compared Kumo-Tabular with LightGBM, Ridge,
generic autoencoders, synthetic labelled rows (mixup), TabICLv2 and Xiaomi-TabLDM. Kumo with ZIP2/ZIP3 geography won clearly; the others did not improve it. Later checks on the shared protocol confirmed it:
Kumo 10.44, TabLDM 13.12, TabICLv2 13.60, LightGBM with all our features about 12.5; blends with any of them got weight zero. More real context ZIPs helped (4,300 -> 5,400 about -0.30), which is why the final model uses all 6,830.
A first submission (Kumo large, three feature views, ten context seeds) scored about 8.3 on the public leaderboard.

## 3. What features help? (parallel investigations, all on the shared protocol)
| question | test | conclusion |
|---|---|---|
| Is spatial context the missing signal? | group-relative deltas + inner-fold target encodings, LightGBM | 13.92 -> 12.49: yes, about 1.4. Missing-rent imputation and neighbour/kNN features: within noise. |
| Do unsupervised representations help? | ~20 scikit-learn families (clustering, GMM, manifold, outlier scores, kernel PCA, NMF, ...) | Only full-rank ICA/PCA/FA rotations help (LightGBM 12.14 -> 11.49); random rotations only half as much; the rest is noise. |
| Push it further? Autoencoders? | DAE/sparse AE/VAE, ICA variants, rotation forest, 5 folds x 3 seeds on Kumo | Real but small for Kumo (about -0.03); autoencoders add nothing. |
| Rank / ratio features that are immune to a month-wide level shift? | within-group percentiles and share-of-total ratios | Helps the blend on all 5 fold seeds (-0.002 to -0.025); became component R. |
| Look-alike / feature-neighbour label features | kNN in feature space and ZIP order | No gain on top of the blend (+-0.003). |
| Is the target a formula of the features? | symbolic regression (PySR), rent/income analysis | No: PySR 16.5 vs LightGBM 12.7; rediscovers regional mean times household composition. |
| Other deep tabular models? | TabM, RealMLP, ResNet, FT-Transformer | Best (TabM-PLE) 11.03 vs Kumo 10.44; blend gain at most 0.07, not worth the complexity. |
| Transforms and weights? | raw / sqrt / arcsine / logit targets x sample-size weights | Transforms worse or neutral; weights within noise. |
| Joint May+June / multi-task / month stacking? | chained and multi-head models, stacking month pairs | Nothing beat or added to the blend; stacking helps trees only as data augmentation. |

## 4. Can we correct the predictions afterwards?
*Calibration, shrinkage, per-state offsets, isotonic maps, residual models:* all <= 0.01 or worse. Kumo is already calibrated on average (fit y ~ -0.8 + 1.011 x prediction); the extreme-end shrinkage is regression to the mean, not miscalibration.
A residual-of-neighbours correction looked like -0.14 but was caught as a leak and, made leak-free, shrank to about -0.02 with confidence intervals touching zero, so nothing was shipped.

## 5. Inductive vs transductive use of July features
*Question: may the model see label-free July features of test ZIPs, and does it help?* Pool choices (context rows only vs all rows) tie for the base model; unsupervised blocks fitted on the full pool are worth 0.02-0.06.
We use test features label-free (allowed: the same information exists at test time; no test labels are touched) and pair labels with July features in the context.

## 6. The July covariate-shift trap (the most important result)
The hill-climb over all 306 saved models picked an "own-month" view (June features with June labels): OOF 10.274 vs 10.347 for the safe blend. But OOF is May-to-June, and July's features
shift. Using a seen-ZIP proxy (above), own-month models were 3.5-4.5 points low on July while current-month ones were unbiased. The older multi-view first submission showed the same symptom
(one member's July mean 40.2 vs 44.5). Decision: only current-month views are allowed; validation numbers from other views are not trusted for July.

## 7. The final hill-climb and the third component
Current-month V and K (error correlation 0.954) blended 50/50 beat K by -0.14 to -0.18 and V by -0.07 to -0.12 on four fold seeds (confidence intervals exclude zero): 10.308 vs 10.347 for the earlier safe pick.
A cross-fitted NNLS over the whole current-month pool added nothing more, so the two-model blend was kept. Next we added component R; weights 0.16-0.32 across fold seeds, mean 0.25, improved OOF on all five fold seeds,
and a July seen-ZIP bias check showed R behaves like V and K (relative bias +0.05 / -0.004), no sign of the own-month problem. Seen ZIPs: June label + LightGBM drift correction (ZIP-grouped CV 1.216, 1.170 with full drift vs 1.252).

## 8. Final model and hardening
Final picks: **A** (0.375 V + 0.375 K + 0.25 R; corrected seen ZIPs) as the primary, and **B** (0.4 V + 0.6 K; plain persistence) as a conservative hedge against over-fitting the validation. Both come from one notebook run. To make the result reproducible we pinned every package, fixed seeds (6021-6026), enabled deterministic CUDA kernels and re-ran on an L4 GPU; the two submitted files are byte-identical to the output of this repository's notebook on that hardware (`docs/REPRODUCIBILITY.md`).

*Sources: experiment notebooks and reports of the research repository (kept privately; available on request): `final_hillclimb/REPORT.md`, `sklearn_unsupervised`, `unsup2`, `tabular_dl`, `open_fm`, `explore_features`, `pysr`, `month_pairs`, `ts`, `target_transform`, `shrink_calibrate`, `inductive_transductive`, `rank_ratio` and the early `archive/` Colab notebooks.*
