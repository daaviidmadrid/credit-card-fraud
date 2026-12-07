# Predicting Credit Card Fraud

A notebook-based study of how statistical features, tabular neural networks, and ensembles rank suspicious transactions in Kaggle's credit card fraud competition.

## Overview

The synthetic dataset contains 699,960 labeled transactions and 299,984 test transactions. Each row has 24 predictors, including transaction amounts, recent activity, merchant and device context, and warning flags. The binary target, `is_fraud`, is positive in 11,689 training rows (1.67%). The competition measures how well a model ranks fraud above legitimate transactions using ROC-AUC. [Kaggle competition](https://www.kaggle.com/competitions/playground-series-s6e11) · [Data audit](docs/data_audit.md)

## Objectives

- Compare statistical and neural ranking models under severe class imbalance.
- Test fold-local numerical representations, categorical interactions, and multiscale risk estimates.
- Measure whether independently trained models catch different frauds at the same alert budget.
- Evaluate masked learning, anomaly scores, and minority augmentation against matched controls.

## Methodology

The statistical models estimate smoothed fraud rates across numerical and categorical groups. An additive logistic model combines those estimates. Shallow boosted trees correct its margins. RealMLP learns nonlinear representations of the original and fold-local features. A second neural model learns a residual around the statistical margin.

The first blend combines five-fold RealMLP with a shallow LightGBM correction of the additive model. Its ranks then receive 80% weight alongside two multiscale GLM–LightGBM models at 10% each. Two successive logit blends add the neural correction at 15% and the contextual GLM with shallow CatBoost correction at 25%. A fold-local rule then demotes scores in empirically low-risk regions while preserving their internal order. [Technical methodology](docs/methodology.md#frozen-recipe-and-sensitivity)

![Nominal weights of the final logit blend.](docs/assets/ensemble-composition.png)

*The successive blends give nominal coefficients of 63.75%, 11.25%, and 25% before the low-risk adjustment.*

## Architecture

The ensemble ranks the RealMLP hybrid and two GLM–LightGBM models, then blends in the neural and contextual corrections in logit space. A fold-local rule adjusts the final ranking. The tree diagrams illustrate the four- and seven-leaf limits.

<a href="https://daaviidmadrid.github.io/credit-card-fraud/docs/">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/ensemble-architecture.svg#still">
    <img src="docs/assets/ensemble-architecture.svg" alt="Animated tour of the frozen ensemble, from the five predictive components to the final risk ranking">
  </picture>
</a>

[Explore the interactive architecture →](https://daaviidmadrid.github.io/credit-card-fraud/docs/)

## Evaluation and results

All rows in this table use the same stratified five outer folds. Each transaction is scored by a fit that excluded it. Learned encodings and low-risk rules use fitting partitions only. Mean Average Precision (AP) complements ROC-AUC by measuring performance near the top of the fraud ranking.

| Model | Mean ROC-AUC | Mean AP |
| --- | ---: | ---: |
| Five-fold RealMLP | 0.950374 | 0.529201 |
| Rank ensemble | 0.951017 | 0.532196 |
| Ensemble with neural correction | 0.951078 | 0.532470 |
| **Final hybrid ensemble** | **0.951206** | **0.533667** |

The final hybrid reached **0.951206 pooled out-of-fold ROC-AUC**, below the research target of 0.953299. The same out-of-fold predictions informed model selection, so independent post-selection performance is unknown. Diffusion augmentation did not meet the selection criteria. The competition submission used standalone five-fold RealMLP and earned **0.951600 public** and **0.947270 private** ROC-AUC. The final hybrid was developed after the competition. [Official result and local comparison](docs/methodology.md#21-final-optimization)

![Mean five-fold ROC-AUC and Average Precision across four stages.](docs/assets/model-progression.png)

*Mean fold metrics on zoomed axes. The smallest improvements remain sensitive to development selection.*

![Precision–recall and fraud capture as the investigation budget grows.](docs/assets/precision-recall-fraud-capture.png)

*The precision–recall curve uses pooled out-of-fold predictions (AP 0.5334). The capture curve shows the share of frauds found as the highest-risk investigation queue grows.*

![Class-conditional density over out-of-fold risk ranks.](docs/assets/risk-rank-density.png)

*Risk percentile moves from the whole population on the left toward the highest-scored transactions on the right, on a logarithmic scale.*

![Principal components of model predictions colored by fraud label and by alert decision.](docs/assets/prediction-space.png)

*The coordinates come from model scores. The left panel shows the observed fraud labels. The right panel shows alerts at the retrospectively selected OOF operating point that minimizes false positives plus false negatives.*

![False positives and false negatives at the illustrated operating point.](docs/assets/classification-errors.png)

*The first 4,913 ranked alerts produce 1,119 false positives and 7,895 false negatives. Original row order breaks the score tie at the alert boundary. [Operating-point calculation](docs/methodology.md#interpretation-of-the-portfolio-figures)*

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
