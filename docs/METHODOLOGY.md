# Methodology: how we built the model and why

*Written for the competition organizers' review (following Kaggle's Winning Model Documentation Guidelines, section A). Part 1 is the story in plain language,
Part 2 answers the standard questions, and the appendices hold the technical detail and every number. RMSE figures are out-of-fold on ZIPs the model never saw, unless stated.*

## Part 1. The story in three paragraphs

**What we asked first.** Before building anything we looked at what the competition really measures. There are only two labelled months, May and June, for the same 6,830 ZIPs, and the July test mixes those ZIPs
with 1,704 that were never labelled. Because 80% of the score comes from the never-seen ZIPs, two questions mattered: *how well can we predict a ZIP we have a label for, one month later?* (very well: simply repeating June is off by only 1.25 points, so little is left to win there) and *how well can we predict a ZIP with no label at all?* (hard: the answer depends on regional housing costs that are not in the data). So we
built our validation to imitate exactly that second situation: hold out whole ZIPs, learn from the others' labels, and score on the held-out ones. Every later idea was judged this way, repeated over several random splits.

**What we tried.** We first asked which kind of model suits "predict a place from similar labelled places". We compared gradient boosting, linear models, autoencoders, deep tabular networks, symbolic regression and other pretrained tabular models, and one stood out: NVIDIA's publicly available Kumo-Tabular
foundation model, which reads the labelled ZIPs as examples and predicts new ones without any training of our own. We then spent most of the project asking what to *give* it. The biggest gain came from putting each ZIP in regional context (how its income and rent compare with neighbouring ZIPs and its state). Smaller gains came from
rotating the demographic columns so patterns line up with the axes (ICA/PCA/factor analysis) and from percentile ranks within a region. Most other ideas (more models, target transforms, post-hoc calibration, joint modelling of both months, look-alike-ZIP features) did nothing; we kept only ideas that improved the result on held-out ZIPs across several splits, and we discarded one apparent
win after finding it leaked information.

**What nearly went wrong, and what we shipped.** The most important finding was a trap in our own validation. A model that paired June labels with June features looked best in May-to-June testing, but July's features differ from June's (for example household size rose 2.2%). A test built from July features showed that model
predicting about 4 points too low for July. We therefore only used models whose context carries July features next to the June labels, and blended three differently-featured versions (they make different mistakes, so the blend is better than any one). Our two final submissions are the main blend (Pick A) and a more conservative one (Pick B), both produced by the single notebook in this repository.

## Part 2. Model summary

### Team and background
- **Competitor:** Logan Ashby (Kaggle username `loganashby`; GitHub `LGA-Personal`; SF Bay Area, CA). Contact emails are given in the submission email.
- **Who did what:** I led the ideation and wrote rudimentary implementations and pseudocode. For rapid experimentation and refinement of implementations and ideas, Claude Opus 5.5 was used substantially for guidance.
- Competition: Predicting Housing Affordability in the U.S. (Melissa Data Science). Team name: individual. Private leaderboard score and place: **[Logan: add]**. Background, motivation and time spent: **[Logan: add a few sentences]**.

### What the model is
Two parts, matching the two parts of the score.
| part | method |
|---|---|
| **Seen ZIPs** (6,830; 20% of score) | Predict the June label. Pick A adds a small LightGBM correction learned from May-to-June changes plus half the average drift (-0.33); Pick B uses the June label unchanged. |
| **New ZIPs** (1,704; 80% of score) | The pretrained Kumo-Tabular model (large) is shown the 6,830 June labels paired with the same ZIPs' July features and predicts the new ZIPs' July values. Three feature versions (V, K, R), six random seeds each, averaged and blended. No fine-tuning. |

### Features (all from the three competition files)
| version | what it contains | why |
|---|---|---|
| **K** (simple) | the original columns, ZIP as a number, State/City/Metro and ZIP prefixes as categories | strong baseline; nothing engineered |
| **V** (spatial + unsupervised) | K-style basics plus: how each ZIP differs from other ZIPs in its ZIP3 / state / metro; regional average of the label (computed so a ZIP never sees its own label); filled-in missing rents; ICA/PCA/factor-analysis rotations of the demographics | regional context was the biggest single gain; rotations add a little |
| **R** (rank / ratio) | V's regional features without the rotations, plus each ZIP's percentile rank within its state, metro, city, ZIP3 and nation, and shares of regional totals | percentiles cancel a month-wide shift in level, which protects against the July problem |
Geography comes **only** from `State`, `City`, `Metro`, the ZIP code digits and their prefixes (the leading digits of a ZIP code identify its postal region). No outside geographic or economic data is used.

### Training and ensembling
There is no training of our own: Kumo is pretrained and uses the labelled ZIPs as in-context examples. For each of V, K and R we run six seeds (6021-6026) and average them, then blend:
**Pick A** = 0.375 V + 0.375 K + 0.25 R for new ZIPs (the 0.25 for R is the average weight learned on held-out folds); **Pick B** = 0.4 V + 0.6 K with plain June labels for seen ZIPs. Predictions are clipped to 0-100.

### Interesting findings
1. **The July trap** (see Part 1): validation on May-to-June alone would have shipped a model that is about 4 points low in July.
2. **Diversity beat cleverness:** blending feature versions was the only reliable gain after the base choices were made; individual tricks were worth a few hundredths of a point.
3. **Leaks are easy to make:** a neighbour-residual correction first looked like a 0.14 gain and turned out to be leakage; we caught it and dropped it. A missing-rent flag was another trap (10% missing in training, 0.1% in July).
4. **The target is not a formula:** rent/income alone explains little; the unobserved regional housing-cost level drives most of the error.

### A simpler model
One Kumo run on the K features (one seed, about 16 seconds on a GPU) plus June-label persistence for seen ZIPs gets within about 2% of the final blend on new ZIPs (10.44 vs about 10.25 RMSE).

### Run time
The whole notebook takes about 20 minutes on an L4 GPU and about 40 minutes on a T4 (the 18 final Kumo runs are about 11 minutes on an L4). It writes both submission files in one go.

### References and tools
NVIDIA structured-data-models <https://github.com/NVIDIA/structured-data-models>; Kumo-Tabular weights <https://huggingface.co/nvidia/Kumo-Tabular> and description <https://huggingface.co/blog/nvidia/kumo-tabular>; PyTorch, scikit-learn, LightGBM, pandas, NumPy.
How to reproduce: `README.md`; hardware, versions and tolerance: `docs/REPRODUCIBILITY.md`; rules statement: `docs/RULES_COMPLIANCE.md`.

---

# Appendix: technical detail

## Appendix A. Feature construction (code: `notebooks/housing_affordability_pipeline.py`)
- **Base columns:** 12 numeric columns plus logs of income, rent and sample size, rent-to-income, kids per adult, income per person and per adult, owner share x income.
- **Rent fill (V, R):** missing `RentIndex` := state median of (12 x rent / income) x the ZIP's own income / 12.
- **Group-relative deltas (V, R):** feature minus the leave-self-out mean of other ZIPs in the same ZIP3, state and metro.
- **Target encodings (V, R):** ZIP3, ZIP4, state and metro label means (smoothing 5) with ZIP-grouped inner folds on context rows.
- **Unsupervised block (V):** ICA(14), PCA, FactorAnalysis(10) on 14 standardised core features, fitted on the label-free pool of all July rows.
- **Rank/ratio blocks (R):** within-group percentile (state, metro, city, ZIP3, nation) and shares of group totals (households, renters, kids, seniors), same month.
- **Seen-ZIP model (Pick A):** LightGBM (5 seeds) on May features and May label -> demeaned May-to-June change; ZIP-grouped CV RMSE 1.216 (no drift), 1.170 (full drift) vs 1.252 persistence.
- **Importance evidence (ablations, LightGBM screen):** row features + ZIP codes 13.92; + group-relative deltas and target encodings 12.49; ICA/PCA/FA 12.14 -> 11.49 for LightGBM, about -0.03 for Kumo.

# Appendix B. How we got here: questions, tests, conclusions (technical detail)

**Protocol.** After an early phase with ad-hoc splits, every experiment used one shared out-of-fold protocol: five state-stratified, ZIP-disjoint folds; May labels of the other folds are the context;
the held-out ZIPs' June features are the query; score on their June labels. This mimics "predict ZIPs that have no label". 300+ OOF prediction columns were stored so any later idea could be tested as
"does it improve the current best blend, with weights fit on other folds?" (NNLS, cross-fitted, ZIP-bootstrap confidence intervals, four to five fold seeds).

## B.1 First facts (EDA)
Exactly two labelled months (May, June), the same 6,830 ZIPs; July test = 6,830 seen + 1,704 never labelled. May-to-June persistence RMSE is 1.252 (mean change -0.33), so
seen ZIPs are nearly solved and the score is decided by the 80%-weight new ZIPs. Time-series and forecasting models do not apply with a two-point history (best seen-ZIP gain about 0.06 RMSE).

## B.2 Choosing the base model
*Question: what predicts a ZIP with no label best?* In the first Colab notebooks (fixed split, seed 5960, four to five thousand context ZIPs) we compared Kumo-Tabular with LightGBM, Ridge,
generic autoencoders, synthetic labelled rows (mixup), TabICLv2 and Xiaomi-TabLDM. Kumo with ZIP2/ZIP3 geography won clearly; the others did not improve it. Later checks on the shared protocol confirmed it:
Kumo 10.44, TabLDM 13.12, TabICLv2 13.60, LightGBM with all our features about 12.5; blends with any of them got weight zero. More real context ZIPs helped (4,300 -> 5,400 about -0.30), which is why the final model uses all 6,830.
A first submission (Kumo large, three feature views, ten context seeds) scored about 8.3 on the public leaderboard.

## B.3 What features help? (parallel investigations, all on the shared protocol)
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

## B.4 Can we correct the predictions afterwards?
*Calibration, shrinkage, per-state offsets, isotonic maps, residual models:* all <= 0.01 or worse. Kumo is already calibrated on average (fit y ~ -0.8 + 1.011 x prediction); the extreme-end shrinkage is regression to the mean, not miscalibration.
A residual-of-neighbours correction looked like -0.14 but was caught as a leak and, made leak-free, shrank to about -0.02 with confidence intervals touching zero, so nothing was shipped.

## B.5 Inductive vs transductive use of July features
*Question: may the model see label-free July features of test ZIPs, and does it help?* Pool choices (context rows only vs all rows) tie for the base model; unsupervised blocks fitted on the full pool are worth 0.02-0.06.
We use test features label-free (allowed: the same information exists at test time; no test labels are touched) and pair labels with July features in the context.

## B.6 The July covariate-shift trap (the most important result)
The hill-climb over all 306 saved models picked an "own-month" view (June features with June labels): OOF 10.274 vs 10.347 for the safe blend. But OOF is May-to-June, and July's features
shift. Using a seen-ZIP proxy (above), own-month models were 3.5-4.5 points low on July while current-month ones were unbiased. The older multi-view first submission showed the same symptom
(one member's July mean 40.2 vs 44.5). Decision: only current-month views are allowed; validation numbers from other views are not trusted for July.

## B.7 The final hill-climb and the third component
Current-month V and K (error correlation 0.954) blended 50/50 beat K by -0.14 to -0.18 and V by -0.07 to -0.12 on four fold seeds (confidence intervals exclude zero): 10.308 vs 10.347 for the earlier safe pick.
A cross-fitted NNLS over the whole current-month pool added nothing more, so the two-model blend was kept. Next we added component R; weights 0.16-0.32 across fold seeds, mean 0.25, improved OOF on all five fold seeds,
and a July seen-ZIP bias check showed R behaves like V and K (relative bias +0.05 / -0.004), no sign of the own-month problem. Seen ZIPs: June label + LightGBM drift correction (ZIP-grouped CV 1.216, 1.170 with full drift vs 1.252).

## B.8 Final model and hardening
Final picks: **A** (0.375 V + 0.375 K + 0.25 R; corrected seen ZIPs) as the primary, and **B** (0.4 V + 0.6 K; plain persistence) as a conservative hedge against over-fitting the validation. Both come from one notebook run. To make the result reproducible we pinned every package, fixed seeds (6021-6026), enabled deterministic CUDA kernels and re-ran on an L4 GPU; the two submitted files are byte-identical to the output of this repository's notebook on that hardware (`docs/REPRODUCIBILITY.md`).

*Sources: experiment notebooks and reports of the research repository (kept privately; available on request): `final_hillclimb/REPORT.md`, `sklearn_unsupervised`, `unsup2`, `tabular_dl`, `open_fm`, `explore_features`, `pysr`, `month_pairs`, `ts`, `target_transform`, `shrink_calibrate`, `inductive_transductive`, `rank_ratio` and the early `archive/` Colab notebooks.*
