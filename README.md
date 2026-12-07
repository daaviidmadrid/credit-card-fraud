# Predicting Credit Card Fraud

A notebook-based study of how statistical features, tabular neural networks, and ensembles rank suspicious transactions in Kaggle's credit card fraud competition.

## Overview

The synthetic dataset contains 699,960 labeled transactions and 299,984 test transactions. Each row has 24 predictors, including transaction amounts, recent activity, merchant and device context, and warning flags. The binary target, `is_fraud`, is positive in 11,689 training rows (1.67%). The competition measures how well a model ranks fraud above legitimate transactions using ROC-AUC. [Kaggle competition](https://www.kaggle.com/competitions/playground-series-s6e11) · [Data audit](docs/data_audit.md)

## Objectives

- Compare statistical and neural ranking models under severe class imbalance.
- Test fold-local numerical representations, categorical interactions, and multiscale risk estimates.
- Measure whether independently trained models catch different frauds at the same alert budget.
- Evaluate masked learning, anomaly scores, and minority augmentation against matched controls.

## Architecture

Fold-local risk encodings feed regularized generalized linear models (GLMs) and shallow tree corrections. RealMLP learns nonlinear representations of the transaction features, while a separate transformer learns a residual around a statistical model's logit. The ensemble combines those signals in three stages and then applies a fold-local low-risk ranking rule. [Technical methodology](docs/methodology.md#frozen-recipe-and-sensitivity)

<a href="https://daaviidmadrid.github.io/credit-card-fraud/docs/">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/ensemble-architecture.svg#still">
    <img src="docs/assets/ensemble-architecture.svg" alt="Animated tour of the frozen ensemble, from the five predictive components to the final risk ranking">
  </picture>
</a>

[Explore the interactive architecture →](https://daaviidmadrid.github.io/credit-card-fraud/docs/)

## Ensemble techniques

| Technique | Role in the project |
| --- | --- |
| Probability averaging | Average 16 independently initialized RealMLP members within each fold and average test probabilities across the five fold fits. The first hybrid combines RealMLP and a GLM–LightGBM correction at 80:20 before its merchant-risk adjustment. |
| Additive boosting | Train shallow LightGBM and CatBoost corrections against cross-fitted GLM margins so the tree models can capture interactions the GLM misses. |
| Rank blending | Combine the RealMLP hybrid and the four- and seven-leaf GLM–LightGBM models at 80:10:10. Use midpoint percentile ranks within each OOF fold and across the full test batch. |
| Logit blending | Give the Neural GLM Offset 15% in the first logit blend. In the second, give the contextual GLM with CatBoost correction 25% and the previous blend 75%. Both stages combine bounded scores in logit space. |
| Stacking diagnostics | Compare penalized rank-logit stackers and pairwise residual corrections on aligned OOF predictions. The frozen recipe uses fixed blend weights. |

The final ranking rule places transactions flagged by the fold-local low-risk rules below the remaining transactions while preserving order within both groups. A test transaction is demoted when all five fitting-fold rules agree. [Frozen blend and ranking rule](docs/methodology.md#frozen-recipe-and-sensitivity)

![Nominal weights of the final logit blend.](docs/assets/ensemble-composition.png)

*The final logit blend gives nominal coefficients of 63.75% to the rank ensemble, 11.25% to the neural offset, and 25% to the contextual correction before low-risk adjustment.*

<a id="evaluation-and-results"></a>

## Evaluation metrics

Evaluation uses five aligned stratified outer folds. Each out-of-fold (OOF) prediction comes from a fit that excluded that transaction. Target encodings and low-risk rules are learned in fitting partitions, and training margins for the offset models are cross-fitted.

| Metric | What it measures |
| --- | --- |
| ROC-AUC | How often a randomly selected fraud ranks above a legitimate transaction, with ties receiving half credit. This is the competition metric. |
| Average Precision (AP) | Precision across the recall range, weighted by the increments in recall. It highlights the quality of the ranking when positives are rare. |
| Precision and fraud capture at a fixed budget | Precision is the share of investigated transactions that are fraud. Capture is the share of all labeled frauds found within that investigation budget. |
| False positives and false negatives | The two types of error at a specified operating point. Their practical costs depend on the investigation policy. |

Mean values average the five fold metrics. Pooled values score a single ranking across all OOF rows. At a fixed **1% investigation budget**, the final blend found **4,665 of 11,689 frauds** in 7,000 alerts, for **39.91% capture** and **66.64% precision**. On the same budget, standalone RealMLP found 4,622. [Alert-budget calculation](docs/methodology.md#alert-budgets-and-limitations)

![Precision–recall and fraud capture as the investigation budget grows.](docs/assets/precision-recall-fraud-capture.png)

*The precision–recall curve uses pooled OOF predictions (AP 0.5334). The capture curve shows how recall changes as the high-risk queue grows.*

### Error and ranking analysis

![Class-conditional density over out-of-fold risk ranks.](docs/assets/risk-rank-density.png)

*Risk percentile moves from the whole population on the left toward the highest-scored transactions on the right, on a logarithmic scale.*

![Principal components of model predictions colored by fraud label and by alert decision.](docs/assets/prediction-space.png)

*The projection uses model scores. The left panel shows the observed fraud labels. The right panel shows alerts at the retrospectively selected OOF operating point that minimizes false positives plus false negatives.*

![False positives and false negatives at the illustrated operating point.](docs/assets/classification-errors.png)

*At that separate operating point, the first 4,913 ranked alerts produce 1,119 false positives and 7,895 false negatives. Original row order breaks the score tie at the alert boundary. [Operating-point calculation](docs/methodology.md#interpretation-of-the-portfolio-figures)*

## Final outcome

The frozen hybrid achieved **0.951206 mean ROC-AUC** and **0.533667 mean AP** on aligned folds. Its mean ROC-AUC improved by **0.000832** over standalone RealMLP and remained below the research target of **0.953299**. Diffusion augmentation was evaluated against matched controls and fell short of the ensemble selection criteria. [Aligned results and selection](docs/methodology.md#21-final-optimization) · [Augmentation experiments](docs/methodology.md#22-minority-class-diffusion-augmentation)

| Model | Mean ROC-AUC | Pooled ROC-AUC | Mean AP |
| --- | ---: | ---: | ---: |
| Five-fold RealMLP | 0.950374 | 0.950305 | 0.529201 |
| Rank ensemble | 0.951017 | 0.951017 | 0.532196 |
| Ensemble with neural correction | 0.951078 | 0.951049 | 0.532470 |
| **Final hybrid ensemble** | **0.951206** | **0.951206** | **0.533667** |

The official Kaggle submission used standalone five-fold RealMLP and earned **0.951600 public** and **0.947270 private** ROC-AUC. The hybrid was developed after the competition. Its local evaluation reused the OOF predictions that informed selection, so independent post-selection performance remains unknown. [Kaggle leaderboard](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard) · [Final ensemble notebook](05_final_ensemble.ipynb)

![Mean five-fold ROC-AUC and Average Precision across four stages.](docs/assets/model-progression.png)

*The horizontal scales are zoomed to show the differences between the aligned model comparisons.*

## Future improvements

1. **Validate the frozen ranking on independent data.** Freeze transforms, weights, and the low-risk rule before evaluation. Use chronological, account-aware splits if independently collected, labeled transactions with that metadata become available.
2. **Choose operating points against an investigation budget.** Compare precision, capture, and investigation cost over plausible alert budgets. Measure uncertainty around the gains before choosing a cutoff for a new population.
3. **Measure the value of each stage under shift.** Use paired ablations to test which components retain their contribution across time periods or merchant segments. Include a separate check on the low-risk demotion rule.
4. **Evaluate calibration for probability-based decisions.** Fit a calibration map on a separate validation partition, then evaluate calibration and the ranking on held-out data before using probability-based decisions.

## Reproducibility

Use Python 3.12 from the repository root.

```sh
python -m pip install -r requirements.txt
```

Sign in to Kaggle and accept the competition terms for dataset access. Download the original `train.csv`, `test.csv`, and `sample_submission.csv` into `data/raw/`. The notebooks verify the original file hashes before using them. [Competition data](https://www.kaggle.com/competitions/playground-series-s6e11/data) · [Data checksums](docs/data_audit.md#11-reproduction)

Open the notebooks from the repository root in order.

1. [Exploratory data analysis](01_exploratory_data_analysis.ipynb)
2. [Statistical models](02_statistical_models.ipynb)
3. [Neural networks](03_neural_networks.ipynb)
4. [Advanced experiments](04_advanced_experiments.ipynb)
5. [Final ensemble](05_final_ensemble.ipynb)

Training is opt-in. The final notebook can recompute metrics and regenerate the frozen CSV from a verified local prediction bank in `data/predictions/`. A fresh checkout contains the recorded tables. To reproduce the scored rows, restore the historical bank or refit the required components in the documented CPU and GPU environments. [Artifact layout and execution details](docs/methodology.md#24-reproduction)
