# Technical methodology

The project ranks synthetic credit card transactions by fraud risk. The final ensemble combines five independently trained score sources in three blending stages. This guide explains the frozen recipe, the development evidence behind it, and how to reproduce it. The original research log retains the full experiment tables and attribution. [Interactive architecture](https://daaviidmadrid.github.io/credit-card-fraud/docs/) · [Complete research log](https://github.com/daaviidmadrid/credit-card-fraud/blob/b733c0658edf100e1865e8964de045da3f261103/docs/methodology.md)

[Data and validation](#data-and-validation) · [Frozen recipe](#frozen-recipe-and-sensitivity) · [Results](#aligned-development-comparison) · [Reproduction](#reproduction)

## Data and validation

The labeled file contains 699,960 transactions with 24 predictors, including 11,689 frauds (1.67%). The test file contains 299,984 transactions. Transaction IDs align rows across prediction artifacts and are excluded from model features. CVV retries, merchant risk, and velocity have the strongest numerical rank associations with fraud. Observed fraud rises from 0.93% with zero CVV retries to 41.73% with two. The three-retry group contains only 25 transactions. [Data audit](data_audit.md) · [Exploratory analysis](../01_exploratory_data_analysis.ipynb)

The final comparison uses five stratified outer folds with seed 42. Every out-of-fold (OOF) score comes from a fit that excluded that transaction. Numerical transforms, category vocabularies, and target tables are fitted in the training partition. Supervised features for fitting rows are themselves cross-fitted, so each encoded value excludes its own label. Offset learners that consume GLM margins are fitted against inner-fold predictions. Test inference averages the predictions of the five outer fits of each component before blending.

ROC-AUC measures the probability that a randomly selected fraud ranks above a legitimate transaction, with ties receiving half credit. Average precision (AP) emphasizes the quality of the high-risk ranking under severe imbalance. Mean scores average the five fold metrics. Pooled scores evaluate one ranking across all OOF rows.

Earlier experiments used a separate development protocol. An 80:20 split reserved the original holdout. The development partition then separated an audit set from the matched three-fold selection set. Those results are labeled separately because their training sizes and splits differ from the final aligned five-fold protocol.

The earlier matched protocol used three stratified folds on 475,972 selection rows, with 83,996 reserved audit rows and 139,992 original holdout rows. In a frozen replay, standalone RealMLP reached 0.948789 audit AUC and 0.948813 holdout AUC, ahead of the then-current classical ensemble at 0.946382 and 0.947021. Each reserved score came from a single fit. The five-fold protocol later measured performance over the entire labeled dataset. [Reserved comparison and split seeds](https://github.com/daaviidmadrid/credit-card-fraud/blob/b733c0658edf100e1865e8964de045da3f261103/docs/methodology.md#frozen-reserve-replay)

## Statistical models and features

The statistical models capture local patterns through exact numerical values, signed digits and rounded magnitudes, fitting counts, and category interactions. For each feature key, a smoothed fraud rate is

$$
\hat p = \frac{k+\alpha p_0}{n+\alpha}.
$$

Here $k$ is the count of frauds, $n$ counts fitting rows in the cell, and $p_0$ is the broader group's rate or fitting prevalence. Unseen keys get the prior and a zero log frequency. The multiscale GLM uses log odds at smoothing strengths 5, 35, and 125, along with exact-value log frequencies. It standardizes the design, clips it at 12 standard deviations, and penalizes effect families differently. The family penalties shrink interaction and frequency columns more strongly.

A regularized logistic GLM returns a base margin $z(x)$. A shallow gradient-boosted correction learns $\Delta z(x)$ using cross-fitted base margins in training. Inference applies the sigmoid to the sum. The two multiscale LightGBM variants allow up to four and seven leaves per tree, respectively. Their drawn tree topologies are illustrative. The contextual GLM adds parent and child encodings, including merchant risk with authentication and velocity with warning indicators. It uses child log odds, the contrast with the parent, and support. A depth-three CatBoost model learns a second correction from cross-fitted contextual margins. [Statistical models and configurations](../02_statistical_models.ipynb) · [Contextual modeling reference](https://www.kaggle.com/code/evgendvorkin/s6e11-deep-eda-wide-lm-stack-oof-0-952766)

| Correction | Capacity | Rounds | Learning rate |
| --- | ---: | ---: | ---: |
| Historical GLM–LightGBM branch in the RealMLP hybrid | 4 leaves, depth 4 | 500 | 0.035 |
| Multiscale GLM–LightGBM | 4 leaves, depth 5 | 600 | 0.055 |
| Multiscale GLM–LightGBM | 7 leaves, depth 5 | 650 | 0.035 |
| Contextual GLM–CatBoost | Depth 3 | 480 | 0.045 |

The historical offset and the two multiscale offsets have separate base designs. LightGBM learns the additive correction from the supplied fitting margins, then scoring adds its raw tree contribution once. CatBoost incorporates the provided GLM baseline in the inference pool. The contextual child estimate shrinks toward its parent's estimate, making it possible to capture interactions even where some combinations are sparse.


<a id="11-neural-tabular-models"></a>

## Neural tabular models

**RealMLP.** Each outer fit averages 16 independently initialized members, with hidden widths 512, 256, and 128, SiLU activations, learned periodic numerical embeddings, and one-hot or embedded categorical features. The verified recipe uses three epochs, Adam, learning rate 0.073, and batch size 288. Fold-local inputs include decimal and integer-bin features, quantile bins, and cross-fitted encodings of elapsed time and two interactions. Predictions average member probabilities within a fold and then fold probabilities across the test set. The source reference reported 0.95030 pooled OOF AUC. The independent implementation reached 0.950305 while fitting transforms within each fold and excluding the scored fold from checkpoint selection. [Neural networks notebook](../03_neural_networks.ipynb) · [Pinned Kaggle reference](https://www.kaggle.com/code/yekenot/ps-s6-e11-realmlp-pytabkit?scriptVersionId=373501095) · [PyTabKit](https://github.com/dholzmueller/pytabkit/tree/v1.8.0)

**Neural GLM Offset.** A transformer with two blocks, width 64, four heads, and a numerical skip predicts a correction to the multiscale GLM margin. Category vocabularies, scaling, and GLM features are fold-local. The network predicts $\sigma(z_{\mathrm{GLM}}+f_\theta(x))$ and starts with its correction initialized to zero. A fitting-only split selects the epoch count, then the model refits on the full outer training partition. The selected run used batch size 512. [Neural offset implementation](../03_neural_networks.ipynb)

<a id="21-final-optimization"></a>

## Final ensemble

### Frozen recipe and sensitivity

The blend uses average-tie midpoint ranks $R(s_i)=(\operatorname{rank}(s_i)-0.5)/n$. Compute ranks within each OOF fold and across the full test batch at inference. The logit stages use $\ell(p)=\log(p/(1-p))$ after clipping $p$ to $[10^{-6},1-10^{-6}]$.

1. **RealMLP hybrid.** Combine 80% RealMLP and 20% GLM–LightGBM probability. Rescale rows with merchant risk below 12.8 to the lower score band using $0.49p$. Put the other rows in the upper band using $0.51+0.49p$.
2. **Rank ensemble.** Combine the ranks of the hybrid, four-leaf correction, and seven-leaf correction with weights 0.80, 0.10, and 0.10. Call the result $r$.
3. **Neural logit blend.** Combine $r$ with the Neural GLM Offset score $n$ as $b=\sigma(0.85\ell(r)+0.15\ell(n))$.
4. **Contextual logit blend.** Combine $b$ with the contextual GLM and CatBoost score $c$ as $h=\sigma(0.75\ell(b)+0.25\ell(c))$.
5. **Final low-risk adjustment.** Fitting partitions identify empirical support boundaries using minimum fraud risk, a low-risk and low-velocity region, and a minimum risk for clean, low-velocity frauds when sufficient examples exist. Move flagged rows below unflagged rows and recompute midpoint ranks while preserving order within each group. Test demotion requires all five fitting-fold rules to agree.

Each fitting fold scans merchant-risk and velocity deciles through the median for the rectangle. It requires zero observed frauds and support of at least 1,000 additional rows beyond the minimum-risk rule. The clean subgroup requires zero retries, zero disputes, and all warning flags false. The clean-risk floor also requires at least five qualifying fitting frauds to estimate it. The final rule covered 37,992 held-out transactions with zero observed frauds. This is evidence from the synthetic data. Against the provisional logit blend, the frozen recipe improved all five folds, with a paired mean AUC gain interval of [+0.000049, +0.000198]. The resampling conditions on the fitted models and the chosen recipe. [Frozen implementation](../05_final_ensemble.ipynb)

### Aligned development comparison

| Model | Mean ROC-AUC | Pooled ROC-AUC | Mean AP |
| --- | ---: | ---: | ---: |
| Five-fold RealMLP | 0.950374 | 0.950305 | 0.529201 |
| Multiscale GLM | 0.950307 | 0.950140 | 0.529029 |
| Contextual GLM | 0.950565 | 0.950401 | 0.531394 |
| Contextual GLM with CatBoost correction | 0.950601 | 0.950598 | 0.531564 |
| 80:10:10 rank ensemble | 0.951017 | 0.951017 | 0.532196 |
| Rank ensemble with neural offset | 0.951078 | 0.951049 | 0.532470 |
| **Frozen final ensemble** | **0.951206** | **0.951206** | **0.533667** |

Standalone RealMLP led the two frozen 60:40 and 25:25:50 neural-classical blends on the initial aligned comparison. The later rank ensemble draws complementary ordering from shallow offsets around stronger multiscale GLMs. Tests of alternative residual stackers informed the final contextual correction. Its 25% logit blend before the low-risk adjustment reached 0.951176 mean AUC on the same aligned predictions.

The frozen ensemble was developed after the competition. Submission **59114315** used standalone RealMLP and received **0.951600 public** and **0.947270 private** ROC-AUC. The aligned local results and official leaderboard measure performance on different samples. [Kaggle leaderboard](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard)

<a id="16-experimental-results"></a>

## Earlier experimental results

- The logistic baseline reached 0.940388 original-holdout AUC, followed by LightGBM at 0.944623 and the tuned LightGBM–CatBoost ensemble at 0.945287. The later independent-signal rank ensemble reached 0.948269 on matched CV and 0.947021 on the original holdout. [Historical experiments](https://github.com/daaviidmadrid/credit-card-fraud/blob/ea716a196869beb93e2f3cf3c307a6e0862d3ac8/notebooks/02_model_experiments.ipynb)
- On aligned five-fold evaluation, the compact historical GLM scored 0.948269 mean AUC. Adding magnitude and interaction features reached 0.950095 with a single smoothing scale. Multiscale log odds and family penalties brought it to 0.950307. This evidence motivated the multiscale offsets.
- The original CC0 source contains 20,000 rows and 339 frauds. Its feature distributions and conditional fraud rates shifted relative to competition training. The best source-weighted logistic result was 0.942901 matched CV AUC, below competition-only training at 0.942976. Final fits use competition data. [Original dataset and license](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)

<a id="19-local-neural-experiments-and-target-encoded-models"></a>

## Advanced experiments

### Verified complete neural runs

Masked tabular transformers tested fitting-only pretraining, transductive reconstruction of unlabeled inputs, and a supervised control. DistilGPT2 used serialized transactions with fitting-only categorical codes, numerical precision retained, and final nonpadding-token pooling. The four complete runs below use the aligned five folds.

| Model | Mean ROC-AUC | Pooled ROC-AUC | Mean AP |
| --- | ---: | ---: | ---: |
| Inductive transformer | 0.943774 | 0.943344 | 0.497106 |
| Transductive transformer | 0.943543 | 0.942894 | 0.497277 |
| Supervised transformer | 0.943486 | 0.943471 | 0.495111 |
| DistilGPT2 | 0.933325 | 0.931177 | 0.455413 |

All 60 blends with the rank ensemble reduced mean AUC, pooled AUC, and mean AP. A separate target-encoded neural comparison identified the additive Neural GLM Offset as the strongest contributor to the next blend. [Advanced experiments notebook](../04_advanced_experiments.ipynb) · [DistilGPT2 checkpoint and license](https://huggingface.co/distilbert/distilgpt2/tree/2290a62682d06624634c1f46a6ad5be0f47f38aa)

### Incremental supervised and latent results

Autoencoder error features were generated with inner-fold fitting. Scoring used an outer-fitting-only encoder and a separate legitimate calibration subset. On the 24,000-fitting/7,500-scoring screen, equal-budget all-row reconstruction reached 0.793783 AUC and 0.118680 AP. Isolation Forest reached 0.828491 AUC and 0.137141 AP. The incumbent caught 54 of 125 frauds within 75 alerts. Marginal rarity caught 21, the most among the anomaly alternatives. Adding reconstruction or latent features to supervised pairs failed to improve both AUC and AP on that screen. [Anomaly detection experiments](../04_advanced_experiments.ipynb)

<a id="22-minority-class-diffusion-augmentation"></a>

### Minority-class diffusion augmentation

The augmentation experiments compared weighting, random repeats, mixed-neighbor interpolation, and a Gaussian copula with two mixed-type diffusion generators. The fraud-only generator combines Gaussian denoising with multinomial corruption. The class-conditional version masks categories, fits balanced batches, and samples the fraud class. Each generator reserves one sixth of its fitting frauds for quality auditing. The scoring folds contain only original transactions. [TabDDPM](https://proceedings.mlr.press/v202/kotelnikov23a.html) · [TabSyn](https://arxiv.org/abs/2310.09656) · [TabDiff](https://arxiv.org/abs/2410.20626) · [CoDi](https://proceedings.mlr.press/v202/lee23i.html)

The tests included synthetic minority pools from 25% to 400% of the original fraud count. Some treatments downweighted generated rows. A 25% pool with weight 0.35 adds the same positive training weight as upweighting real frauds by 1.0875, allowing a weight-matched comparison. The generated inputs use real-only target encodings and scaling. Longer diffusion training improved some measures of synthetic fidelity. The best aligned diffusion blend reached **0.951205 mean ROC-AUC** and **0.533591 mean AP**. Its paired AUC-gain interval against the frozen model was [−0.000015, +0.000013]. A LightGBM class-weighting control reached 0.951208 AUC with lower AP and inconsistent fold gains. Neither met the selection criteria. [Augmentation experiments and controls](../04_advanced_experiments.ipynb)

## Alert budgets and limitations

For a fixed budget, rank transactions by within-fold percentiles and break ties in original file order. Review the first `ceil(b × 699,960)` rows for a budget fraction of `b`.

| Budget | Rows investigated | RealMLP frauds | Final frauds | Final capture | Final precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.1% | 700 | 681 | 682 | 5.83% | 97.43% |
| 0.5% | 3,500 | 2,956 | 2,988 | 25.56% | 85.37% |
| 1% | 7,000 | 4,622 | 4,665 | 39.91% | 66.64% |
| 2% | 14,000 | 6,434 | 6,468 | 55.33% | 46.20% |
| 5% | 34,998 | 8,516 | 8,514 | 72.84% | 24.33% |

At 1%, the final model captured 184 frauds that RealMLP missed and displaced 141 of its detections. Ranking gains can differ by budget. The project selected the final model using previously examined OOF results, so independent post-selection performance is unknown. The synthetic dataset lacks suitable chronology and customer identifiers for temporal or entity-based validation. Performance and calibration on operational traffic remain open questions. [Alert-budget comparison](../05_final_ensemble.ipynb)

### Interpretation of the portfolio figures

Prediction-space PCA displays variation in model scores. For the classification panels, sort the pooled final OOF scores, preserving original row order at ties. The first alert count that minimizes total errors is 4,913, with 1,119 false positives and 7,895 false negatives. The alert boundary splits a score tie, and the operating point was chosen retrospectively on the OOF labels. The precision–recall plot uses pooled AP. The progression plot uses mean fold AP. [Operating-point calculation](../05_final_ensemble.ipynb)

<a id="24-reproduction"></a>

## Reproduction

Use Python 3.12 and run `python -m pip install -r requirements.txt`. Extract the original competition CSVs into `data/raw/`. The data audit lists checksums and the input schema. Kaggle supplies the competition files under its access terms and CC BY 4.0, with source data credited to Udit Jain. [Data audit](data_audit.md#11-reproduction) · [Competition data and rules](https://www.kaggle.com/competitions/playground-series-s6e11/rules) · [Original dataset](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)

### Aligned prediction bank

Place the verified component pairs in `data/predictions/`. Each pair has an NPZ with `ids`, `test_ids`, `folds`, `oof`, and `test`, and a JSON receipt with hashes and the fold fingerprint. The OOF arrays preserve original training order. Each test array is already averaged across fits and preserves original test order.

| Required component | Basename | Optional refit |
| --- | --- | --- |
| Five-fold RealMLP | `realmlp` | 03, `TRAIN_REALMLP` |
| GLM with four-leaf LightGBM correction | `base_lightgbm` | 02, `TRAIN_STATISTICAL_COMPONENTS` |
| Multiscale GLM with four-leaf correction | `multiscale_lgb4` | 02, `TRAIN_STATISTICAL_COMPONENTS` |
| Multiscale GLM with seven-leaf correction | `multiscale_lgb7` | 02, `TRAIN_STATISTICAL_COMPONENTS` |
| Neural GLM Offset | `neural_glm_offset` | 03, `TRAIN_NEURAL_OFFSET` |
| Contextual GLM with CatBoost correction | `contextual_catboost` | 02, `TRAIN_STATISTICAL_COMPONENTS` |

### Optional refits

- **Statistical models.** Use the pinned CPU modeling dependencies. `TRAIN_STATISTICAL_COMPONENTS` writes fresh predictions to `data/predictions/refit/`, including the comparison-only `multiscale_glm`. `TRAIN_CLASSICAL_BASELINES` runs the demonstration baselines. [Statistical models notebook](../02_statistical_models.ipynb)
- **RealMLP.** Use a CUDA-enabled Python 3.12 environment. The verified runtime used PyTorch 2.11.0+cu130, PyTabKit 1.8.0, Lightning 2.6.6, TorchMetrics 1.9.0, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.9.1, and psutil 5.9.5. [Neural networks notebook](../03_neural_networks.ipynb)
- **Neural offset.** The historical runtime used PyTorch 2.15.0 with CUDA 13.2, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.9.1, and LightGBM 4.7.0. Use a separate CUDA environment. The optional language-model run in notebook 04 requires Transformers 4.57.6 and the pinned checkpoint. [Neural networks](../03_neural_networks.ipynb) · [Advanced experiments](../04_advanced_experiments.ipynb)

### Frozen export

Run notebook 05 with the historical bank and original CSVs in place. Enable `EXPORT_CANDIDATE` and choose a fresh output path. The historical bank reproduces the frozen CSV with SHA-256 `0fb3ce2d0bd652de1ea797aeb6ae4c34fc32d043d6a6051292a5b044e7a1a609`. A fresh refit can differ due to device, numeric libraries, or training nondeterminism. Evaluate refits separately with `PREDICTIONS = REFIT` and disable `VERIFY_FROZEN_CHECKSUM` only when exporting a new fit. [Final ensemble notebook](../05_final_ensemble.ipynb)
