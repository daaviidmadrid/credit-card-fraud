# Technical methodology

The project evaluates independent models on synthetic credit card transactions. Standalone five-fold RealMLP earned the best submitted Kaggle score. The final local study adds statistical and neural corrections to improve the aligned out-of-fold ranking. [Exploratory analysis](../01_exploratory_data_analysis.ipynb) · [Statistical models](../02_statistical_models.ipynb) · [Neural networks](../03_neural_networks.ipynb) · [Advanced experiments](../04_advanced_experiments.ipynb) · [Final ensemble](../05_final_ensemble.ipynb)

[Validation](#14-validation-strategy) · [Neural models](#11-neural-tabular-models) · [Frozen recipe](#frozen-recipe-and-sensitivity) · [Augmentation](#22-minority-class-diffusion-augmentation) · [Reproduction](#24-reproduction)

## 1. Problem definition

Supervised learning uses examples with known outcomes. Here each transaction has
24 predictors and a binary label, `is_fraud`. Of 699,960 labeled transactions,
11,689 are frauds. Predicting every transaction as legitimate would give **98.33%
accuracy** while catching zero frauds.

ROC-AUC measures how often a random fraud is ranked above a random legitimate
transaction, with half credit for ties. A score of 0.5 represents the expected
ranking of a constant or random scorer. It evaluates ranking over all thresholds.
**Average Precision (AP)** summarizes how precision changes as recall increases,
weighting precision by the change in recall. It helps show how many frauds appear
near the top of the queue when positives are rare. The prevalence provides a
useful reference for a random ranking.

A calibrated probability near 0.8 would mean that around 80% of comparable cases
are fraud. A score of 0.8 from a percentile blend is a location on a ranking
scale. This project evaluates ranking and has no probability-calibration study.

## 2. Exploratory data analysis

- **Distributions.** Amount and account balance are strongly right-skewed. The
  EDA uses class-normalized histograms and labeled log-scale transformations to
  make the tails readable.
- **Associations.** CVV retries have the strongest numerical Spearman association
  with fraud (0.194), followed by merchant risk (0.111) and velocity (0.094).
  Fraud rises from 0.93% with zero retries to 41.73% with two. The three-retry
  group has only 25 rows, so its apparent rate decrease is uncertain.
- **Categorical and boolean signals.** Gift Cards and No Authentication are
  associated with higher observed fraud rates. IP country mismatch has
  16.50% fraud when true and 1.43% when false. These are descriptive associations.
- **Train/test checks.** The largest numerical Kolmogorov–Smirnov distance was
  0.0038, category total-variation distances were below 0.0024, and the test
  file contained no unseen categorical levels. Marginal similarity leaves
  room for joint or conditional shift.
- **Leakage.** History fields, risk scores, and the scam flag have limited
  prediction-time provenance. IDs identify rows. The dataset supplies neither
  customer identifiers nor dated chronology for entity or temporal validation.

In descriptive EDA the cell with at least two retries and the highest merchant-risk quartile shows approximately 64% fraud. The analysis suppresses cells with fewer than 200 rows. Model risk tables use fitting folds, their own grouping rules, and smoothing. The [dataset audit](data_audit.md)
records the schema, integrity checks, and data limitations.

## 3. Feature engineering

Interactions give a model access to combinations it would otherwise have to
infer. Two retries at merchant risk 60 give a product of 120. LightGBM receives
that product, CVV × velocity, risk × amount, two pairs of boolean flags, a
count of six risk flags, velocity × recent transaction count, and velocity and
recent-count ratios divided by nonnegative elapsed hours plus 0.1.

The value/digit model builds a **clean transaction** flag for zero retries,
zero prior disputes, and six false risk flags. It also uses clean × merchant
risk, clean × velocity, and merchant risk × velocity. Exact numeric values
and rounded tenth and hundredth digits become categorical tokens. For 12.34,
the two tokens are 3 and 4. The implementation rounds scaled values before
taking the last digit.

The statistical-risk model adds fractional parts and distances of scaled
values to integers. For 12.34, the fractional part is 0.34 and the
tenth-scale residual is about 0.4, the distance from 123.4 to 123.
It uses six continuous fields: amount, elapsed hours, distance, account
balance, velocity, and merchant risk. Frequency encoding maps each exact
value to $\log(1+\text{count})$ using fitting-row counts. An unseen value
gets zero. For example, four observed occurrences give $\log 5 \approx 1.61$.

The risk tables make conditional fraud estimates accessible to a linear model.
Merchant risk, velocity, amount, elapsed hours, and recent count use up to
24 quantile bins. Repeated edges collapse. Tables also use behavioral strata
from capped CVV retries, dispute presence, and the presence of any risk flag.
Interactions include merchant risk × velocity × behavior and selected digits
within behavior strata. The child rate borrows strength from a coarser parent.

$$
\hat p=\frac{k+\alpha p_0}{n+\alpha}
$$

Here $k$ counts frauds in the cell, $n$ counts all cell rows, $p_0$ is the
parent estimate (or fitting prevalence at the root), and $\alpha=80$ is the
smoothing strength. A cell with 2 frauds in 20 rows and parent rate 0.02 is
estimated at 0.036. A cell below **20 fitting rows** inherits the parent rate.
The model uses clipped log-odds of these rates plus low- and high-risk indicators.

The region features compare merchant-risk tails on a fixed two-point grid
within velocity quantile and behavioral strata. The low tail requires at
least 1,500 fitting rows, zero observed frauds, and a 95% Wilson upper bound
at most 0.25%. The high-tail screen requires at least 500 rows and a lower
bound of 10%. Its threshold is tightened inward by one grid increment.
Held-out low-risk regions still contained 13 frauds among 46,456 rows.
The indicator conveys evidence of lower risk and does not certify individual outcomes.

| Feature group | LightGBM | Value/digit logistic | XGBoost | Statistical-risk logistic |
| --- | --- | --- | --- | --- |
| Original 24 predictors | Yes | Yes | Yes | Yes |
| Risk and behavior products and ratios | Yes | Clean-state products | — | — |
| Exact value and digit target encodings | — | Yes | — | — |
| Fractional parts and rounding residuals | — | — | — | Yes |
| Fitting-fold repetition counts | — | — | — | Yes |
| Conditional rate and region features | — | — | — | Yes |

## 4. Data preprocessing

Standardization maps $x$ to $(x-\mu)/s$ using the fitting mean and standard
deviation. If the fitting mean is 50 and the standard deviation is 10, an amount
of 70 becomes 2. This gives regularized logistic coefficients more comparable
scales. One-hot encoding makes each category a separate binary feature. Unknown
categories give an all-zero vector in the statistical-risk model.

LightGBM uses fold-defined pandas categorical vocabularies and native category
splits. Unseen levels become missing. XGBoost takes numeric integer codes for the
five categorical predictors using order of first appearance in the fitting fold.
Unseen categories map to −1. Its threshold splits can depend on that code ordering.

The value/digit logistic model target-encodes the categories and numeric tokens.
Its five inner folds provide out-of-fold estimates for training rows, while
evaluation rows use maps fitted on all available fitting rows. Smoothing
strength is 20. Unseen tokens receive the fitting prevalence. Clipped
log-odds of these rates are standardized alongside the numeric inputs. The
statistical-risk table uses analogous cross-fitting with three inner folds.
Every selected model excludes the transaction ID and target from predictors.

## 5. Logistic Regression

A linear combination gives each feature a signed contribution. With intercept
−3, scaled amount 2 with coefficient 0.4, and a mismatch flag of 1 with
coefficient 1.2, the logit is −1.0. The sigmoid turns it into a model score
of about 0.269.

$$
z=\beta_0+\sum_j \beta_j x_j,\qquad
p=\sigma(z)=\frac{1}{1+e^{-z}},\qquad
z=\log\frac{p}{1-p}.
$$

Binary cross-entropy is $-y\log p-(1-y)\log(1-p)$. Minimizing its sum
maximizes the Bernoulli likelihood. L2 regularization adds a squared-coefficient
penalty. Smaller `C` gives stronger regularization in the scikit-learn
estimator. LIBLINEAR solves the regularized linear classification problem.
A positive coefficient increases model log-odds when other inputs are held
fixed. Correlated predictors and engineered rates complicate standalone
interpretation. A model linear in feature space can still learn a nonlinear
relationship in raw transaction space.

| Selected logistic model | Inputs | Solver and settings |
| --- | --- | --- |
| Value/digit | Standardized numeric inputs, clean interactions, cross-fitted category and digit log-odds, boolean passthrough | LIBLINEAR, L2, `C=0.1`, `max_iter=2000`, `tol=0.0001`, seed 42 |
| Statistical-risk | Standardized numeric inputs, repetition and precision features, rate log-odds and region flags, one-hot categories | LIBLINEAR, L2, `C=0.04`, `max_iter=1000`, default `tol=0.0001` |

## 6. Decision trees

A decision node splits rows using a threshold. A leaf returns a score or,
inside a boosted model, a correction to the current score. Depth measures
the number of splits along the longest path and constrains the number of
conditions a tree can combine.

```mermaid
flowchart LR
    accTitle: Illustrative fraud decision tree
    accDescr: A CVV retry split and then a merchant-risk split lead to three illustrative leaves.
    c{"CVV retries at least 1?"}
    c -->|No| l["Leaf A"]
    c -->|Yes| r{"Merchant risk at least 60?"}
    r -->|No| m["Leaf B"]
    r -->|Yes| h["Leaf C"]
```

This example is illustrative. It is not a fitted tree excerpt.

## 7. Gradient boosting

A boosting model adds a small tree at a time. Each step uses the errors of
the current model to locate useful corrections. With binary cross-entropy
on logits, the first derivative is $g_i=p_i-y_i$ and the second is
$h_i=p_i(1-p_i)$. Gradients give the direction of change. Hessians describe
curvature and help size Newton-style leaf updates.

$$
F_m(x)=F_{m-1}(x)+\eta h_m(x).
$$

$F_{m-1}$ is the current logit, $h_m$ is the new tree output, and $\eta$
is the learning rate. More estimators allow more corrections. Smaller
learning rates shrink each correction.

```mermaid
flowchart LR
    accTitle: Boosting loop
    accDescr: Gradient and Hessian statistics guide each correction tree, and the corrections add to the current logit.
    start["Initial logit"] --> grad["Compute gradients and Hessians"]
    grad --> tree["Fit a small correction tree"]
    tree --> sum["Add learning rate times tree output"]
    sum -->|Next round| grad
    sum -->|Final round| sigmoid["Sigmoid gives model score"]
```

## 8. LightGBM

LightGBM groups continuous values into histogram bins and accumulates
gradient statistics per bin. It grows the leaf with the best available gain,
subject to depth, leaf count, and minimum-data controls. It can split numeric
categories as groups using its native category handling.

| Setting | Selected value | Role |
| --- | ---: | --- |
| `objective` | `binary` | Binary logistic loss |
| `n_estimators` | 700 | Maximum number of boosting rounds |
| `learning_rate` | 0.03249240757038188 | Step shrinkage |
| `max_depth` / `num_leaves` | 4 / 8 | Bound interactions and size |
| `min_child_samples` | 42 | Minimum observations per leaf |
| `min_split_gain` | 0.21932565418109928 | Minimum gain to add a split |
| `max_bin` | 127 | Histogram resolution |
| `reg_alpha` / `reg_lambda` | 0.5393368765327208 / 9.462976444930579 | L1 and L2 on leaf values |
| `subsample` / `subsample_freq` | 0.9439434596635647 / 1 | Row sampling each iteration |
| `colsample_bytree` | 0.6733231466983891 | Column sampling per tree |

The estimator uses `random_state=42`, `n_jobs=4`, `verbosity=-1`,
`deterministic=True`, and `force_col_wise=True`. These are the fixed values
in the selected modeling implementation.

## 9. XGBoost

XGBoost uses first- and second-order loss statistics to choose splits and
leaf values. For example, with L2 penalty $\lambda$, a leaf can use
$-\sum_i g_i/(\sum_i h_i+\lambda)$ before learning-rate shrinkage.
`min_child_weight` requires a minimum sum of Hessians, which differs from
LightGBM's selected row-count constraint. The selected XGBoost uses histogram
splits and the default depth-wise growth policy, while LightGBM grows leaf-wise.

| Setting | Selected value |
| --- | ---: |
| `n_estimators` | 850 |
| `max_depth` | 6 |
| `learning_rate` | 0.055 |
| `min_child_weight` | 8 |
| `subsample` / `colsample_bytree` | 0.85 / 0.85 |
| `reg_lambda` | 4 |
| `tree_method` | `hist` |
| `objective` / `grow_policy` | Default `binary:logistic` / `depthwise` |

The CPU estimator uses four workers, seeds 1–3 in matched CV, and seed 42
for the reserved and full-data refits. It uses raw predictors and integer
category mappings. Its matched individual CV AUC was 0.944051, yet its
predictions helped the three-model logit blend.

## 10. CatBoost

CatBoost learns scores for categories using ordered, regularized statistics
and generally uses symmetric trees, with a common split per tree level.
It provided a useful contrast with the ordinary numeric and native-category
boosters. The original CatBoost achieved 0.943706 holdout AUC and 0.511388 AP.
Later the tuned LightGBM–CatBoost blend reached 0.945287 holdout AUC. The
subsequent LightGBM, value/digit logistic, and XGBoost blend reached 0.946884
with its frozen recipe. That blend is the inner stage of the independent-signal
ensemble.

## 11. Neural tabular models

An MLP applies a sequence of learned linear maps and nonlinear activations.
The forward pass produces scores. Backpropagation computes the gradients
through layers, and an optimizer changes weights to reduce the loss. A
categorical embedding learns a short vector per level. Periodic numerical
embeddings create learned sinusoidal responses to a scalar, giving later
layers finer control of local and repeating patterns.

```mermaid
flowchart LR
    accTitle: RealMLP features, members, and probability averages
    accDescr: Each fold fits 16 initialized networks with the same architecture. Post-softmax member probabilities are averaged within a fit, then test probabilities across folds.
    num["Numerical features"] --> emb["Robust scaling and learned periodic embeddings"]
    cat["Categorical features"] --> cats["One-hot encoding or five-dimensional embeddings"]
    emb --> parallel["16 independently initialized members"]
    cats --> parallel
    parallel --> member["Each member: 512 → 256 → 128, SiLU and dropout"]
    member --> softmax["16 fraud probabilities after softmax"]
    softmax --> mean["Mean member probability per row"]
    mean --> oof["Held-out rows: one fold's prediction"]
    mean --> test["Test rows: mean across fold models"]
```

The published notebook revision uses PyTabKit 1.8.0 and reports PyTorch 2.8.0+cu126. It builds
four decimal fields, integer-bin copies of numerical predictors, three
quantile discretizations, interaction categories, and five-fold
cross-fitted encodings of two interactions and elapsed time. It fits five
outer estimators with seed 42 and averages their test probabilities.
The logged pooled OOF AUC is **0.95030**. Kaggle metadata separately
reports a historical notebook best of **0.95160**. [Pinned RealMLP reference](https://www.kaggle.com/code/yekenot/ps-s6-e11-realmlp-pytabkit?scriptVersionId=373501095)

| Aspect | Matched GPU control | Earlier local CPU experiment |
| --- | --- | --- |
| Members and fold fits | 16 independently initialized members vectorized per fit, three matched folds | One member, three matched folds |
| Internal fitting | `n_cv=1`, `n_repeats=1`, `n_refit=0`, no validation labels passed to fitting | `n_cv=1`, `n_refit=1`, 15% inner validation |
| Width, batch and epochs | 512/256/128, batch 288, three epochs | 128/64, batch 1024, up to 20 epochs |
| Numerical embedding | Default `pbld`, 16/8, sigma 0.75, LR multiplier 0.1151 | `plr`, 8/4, default sigma 0.1 |
| Categoricals | One-hot threshold 16, embedding width 5, explicit numerical categories and cross-fitted TE | Threshold 16 and width 5, raw or added precision/frequency |
| Loss and activation | Cross-entropy with label smoothing 0.01 and `sqrt_cos`, parameterized SiLU in the MLP | Default smoothing 0.1, SiLU |
| Optimizer and schedule | Adam, LR 0.073 with flat 60% then cosine decay, squared-moment coefficient 0.988 | Adam, LR 0.08, default `coslog4`, squared-moment coefficient 0.95 |
| Regularization | Dropout 0.05 with `pow5`, weight decay 0.038 with `cos_log_15` | Dropout 0.1 and weight decay 0.02 with default schedules |

The source explicitly requests a GELU embedding activation. In PyTabKit 1.8.0,
`pbld` overrides it with a linear activation after the periodic layer,
with cosine bias and a dense connection. The source overrides bias initialization
with `neg-uniform-dynamic-2`, which offsets the fitting activation mean and
adds a scale-dependent negative random term. It retains the default weight
initialization `std`, NTK parameterization, Adam, and activation parameterization.
The first-layer learning-rate multiplier is 0.25 and front scaling is disabled.
The prediction code averages post-softmax probabilities, using distinct
deterministically derived seeds per member. Those members are separate from
outer folds or optional full-training refits. [PyTabKit v1.8.0](https://github.com/dholzmueller/pytabkit/tree/v1.8.0)

The published code fits unsupervised vocabularies and quantile bins before
splitting. It supplies the scored fold to the library, whose default
best-epoch checkpoint callback can restore a validation-selected checkpoint
even when early stopping is disabled. The independent GPU reproduction
protocol keeps the ensemble and three epochs, fits the transforms inside
each fold, and supplies an empty validation index to the estimator. This protects
the scored fold and changes the evaluation procedure. The measured CPU
variants reached 0.930224 and 0.929462 matched CV AUC.

### Matched GPU control

The saved Kaggle run used a **Tesla T4** and **PyTorch 2.11.0+cu130**.
The archived experiment source matches its recorded fingerprint.

| Fold | ROC-AUC | Average Precision | Fit seconds |
| --- | ---: | ---: | ---: |
| 1 | 0.949928 | 0.513441 | 61.4 |
| 2 | 0.945670 | 0.513618 | 60.0 |
| 3 | 0.948962 | 0.521813 | 60.3 |
| Mean | **0.948187** | **0.516291** | |

The uploaded archive matches the competition file checksums, exact frozen
selection IDs and fold assignments, and ordered test IDs. Its test predictions
equal the mean of the three checkpoint vectors. From 475,972 OOF predictions
and the original training labels, the recomputed pooled ROC-AUC was
**0.948159** and the fold ROC-AUC SD was **0.002233**. Fitting took
**181.75 seconds**. Each fold's ensemble ROC-AUC exceeded the best recorded
member by 0.0017–0.0019. The original checkpoints contain member metrics,
so only the averaged predictions permit metric recomputation.

### RealMLP blend and model diversity

RealMLP's mean within-fold Spearman correlation with the selected ensemble was
**0.941**. Across each fold's top 1% ranked rows, both models identified
2,846 frauds in common. RealMLP identified 269 additional frauds and the
classical ensemble identified 241 additional frauds. Statistical-risk logistic
regression showed the lowest mean correlation with RealMLP (**0.910**).

| Matched recipe | ROC-AUC | Fold SD | Mean AP | Gain vs. current |
| --- | ---: | ---: | ---: | ---: |
| Current ensemble | 0.948269 | 0.002205 | 0.513733 | 0.000000 |
| RealMLP | 0.948187 | 0.002233 | 0.516291 | -0.000083 |
| Current + RealMLP, 50:50 score average | 0.948951 | 0.002242 | 0.518479 | +0.000682 |
| Current + RealMLP, 50:50 rank | 0.949864 | 0.002162 | 0.521576 | +0.001595 |
| **Current + RealMLP, 60:40 logit** | **0.949911** | **0.002129** | **0.521807** | **+0.001641** |
| Direct five-model logit | 0.949913 | 0.002128 | 0.521894 | +0.001643 |
| Three-model logit + RealMLP, 50:50 logit | 0.949803 | 0.001972 | 0.521288 | +0.001534 |
| LightGBM + value/digit logistic + RealMLP, 25:25:50 logit | 0.949761 | 0.002053 | 0.521189 | +0.001492 |
| Statistical-risk logistic + RealMLP, 50:50 logit | 0.949509 | 0.002626 | 0.520347 | +0.001240 |

The 99-recipe search used only matched OOF predictions. The preliminary blend
reuses the current ranking and adds RealMLP in log-odds space. Both inputs are clipped to `[1e-6, 1 - 1e-6]` before the logit.
Fold gains were **+0.001376**, **+0.001330**, and **+0.002218**. The direct
five-model recipe reached a mean just 0.000002 higher. Its weights were
11.25% LightGBM, 17.0625% value/digit logistic, 9.1875% XGBoost, 12.5%
statistical-risk logistic, and 50% RealMLP. The three-model LightGBM/logistic/
RealMLP recipe was within 0.000150 of the preliminary blend and is the
closest tested option with three independently trained model families.

Selecting the top blend method and weight on two OOF folds and evaluating the
remaining fold yielded **+0.001573** mean gain. This checks weight sensitivity.
The base models' training sets overlap across folds, so it provides less
protection against selection bias than nested model training or the reserved
replay documented below.

The preliminary CSV preserves all 299,984 test IDs in source order. Its
RealMLP scores average three fits of about 317,315 rows each. The classical
scores come from full refits on all 699,960 labeled rows. The reserved replay
aligns the fitting rows for the frozen recipes. The five-fold comparison
uses 559,968 fitting rows per fold and a common split across model families.

### Frozen reserve replay

The later GPU control archive verified the audit and original holdout IDs,
fitting IDs, checkpoint hashes, and model fingerprint. The classical caches
aligned exactly with both partitions. Scores below use the previously frozen
recipes. No model or weight was tuned on the reserved labels.

| Recipe | Audit ROC-AUC | Audit AP | Holdout ROC-AUC | Holdout AP |
| --- | ---: | ---: | ---: | ---: |
| Current classical ensemble | 0.946382 | 0.509545 | 0.947021 | 0.525940 |
| A: 60% current ensemble, 40% RealMLP, logit | 0.948387 | 0.519158 | 0.948644 | 0.534949 |
| B: 25% LightGBM, 25% value/digit logistic, 50% RealMLP, logit | 0.948587 | 0.518785 | 0.948555 | 0.534376 |
| C: RealMLP control | **0.948789** | **0.520783** | **0.948813** | **0.536459** |

RealMLP alone improved audit and holdout ROC-AUC by 0.002407 and
0.001791. It led both frozen blends on these reserved partitions. Each
reserved partition uses a single refit. The reserve replay does not test
five-fold test averaging. Its archive stores ensemble scores and member
AUCs, and lacks the per-member prediction vectors needed to replay member AUCs.

### Follow-up neural runs

All six reconstructed ZIPs and their individual parts matched the supplied
SHA-256 manifest. The prediction replay verified dataset and checkpoint hashes,
GPU notebook fingerprints, exact fitting and scoring order, fold assignments,
and test IDs. The member averages matched the stored fold scores. The
independently recomputed member and ensemble metrics matched the exports.

| Matched configuration | ROC-AUC | Mean AP | Fold SD | Fit seconds |
| --- | ---: | ---: | ---: | ---: |
| Reference control | 0.948187 | 0.516291 | 0.002233 | 181.75 |
| Frequency and precision | 0.948290 | 0.517502 | 0.002391 | 166.17 |
| Statistical risk | 0.947799 | 0.514620 | 0.002294 | 182.63 |
| Risk and behavior | 0.947761 | 0.514719 | 0.002345 | 171.27 |
| 32 members | 0.948142 | 0.516960 | 0.002144 | 295.85 |
| Six epochs | 0.928207 | 0.454923 | 0.003385 | 303.50 |

The later runs used NumPy 2.1.3, pandas 2.3.3, and SciPy 1.16.3.
The earlier reference control used 2.5.4, 3.1.1, and 1.18.1, respectively.
The library differences limit attribution of small changes to feature groups
or member count. The 32-member run took 295.85 seconds and gained no mean AUC
over the earlier control. The six-epoch model lost AUC at each tested share,
even though it showed less overlap with the control.

Across the five three-epoch runs, the mean within-fold Spearman correlations
ranged from 0.9927 to 0.9983. Frequency and precision correlated 0.9966 with
the reference control. Summing the top 1% of each fold, the two found 3,038
frauds in common, with 85 unique to frequency and precision and 77 unique
to the control.

The bounded search evaluated 66 recipes, including equal averages, leave-one-out
comparisons, and nonnegative weights. A 50:50 probability average of the control
and frequency-and-precision RealMLP was strongest at **0.948366 ROC-AUC** and
**0.517425 AP**. Its fold gains over control were +0.000205, +0.000100, and
+0.000232. The same two predictors reached 0.948347 with ranks and 0.948351
with logits. The best six-epoch addition still lost 0.000781 mean AUC compared
with its corresponding recipe at the same normalized weights without it.

A 72-recipe development search compared the original control, the strongest
individual variant, and the neural average with the full classical hierarchy
and simplified three-model architecture. It tested probability, rank, and
logit blends at 30%, 40%, 50%, and 60% neural weight. The strongest
matched recipe kept **60% of the current classical hierarchy and 40% of the
frequency-and-precision RealMLP in logit space**. It reached **0.950004
ROC-AUC**, **0.522629 mean AP**, and fold SD **0.002178**. Its gains over
frozen A were +0.000121, +0.000017, and +0.000142. Using the two-RealMLP
average at the same weight scored 0.949989.

The strongest simplified recipe used 25% LightGBM, 25% value/digit logistic,
and 50% frequency-and-precision RealMLP in logit space. It reached 0.949875
ROC-AUC and 0.522098 mean AP. Selecting each weight recipe on two folds and
scoring the remaining fold gave a mean hierarchy gain of only +0.000004 over
frozen A. The shortlist used the same three folds, and the underlying fit
partitions overlap. This check describes weight sensitivity. It gives no
independent validation of the small gain above 0.95000.

### Aligned five-fold inference

The independent seed-42 run trained 16 RealMLP members per fold on 559,968
labeled rows per fit and took 463.40 fitting seconds in total. The aligned
699,960-row OOF replay reproduced **0.950374 mean ROC-AUC**, **0.950305 pooled
ROC-AUC**, and **0.529201 mean AP**. The pooled value is within 0.0000054 of
the published reference's 0.95030. Five-fold OOF is separate from the
matched three-fold comparison. The archived run was originally recorded in David Madrid León's Kaggle notebook `credit-card-fraud-v2`. [RealMLP implementation](../03_neural_networks.ipynb)

| Model or frozen recipe | Mean ROC-AUC | Fold SD | Mean AP |
| --- | ---: | ---: | ---: |
| Optimized LightGBM | 0.946458 | 0.003747 | 0.508053 |
| Value/digit logistic | 0.946443 | 0.003971 | 0.510416 |
| XGBoost | 0.945219 | 0.003556 | 0.501281 |
| Statistical-risk logistic | 0.945503 | 0.003641 | 0.505173 |
| Three-model logit | 0.948115 | 0.003709 | 0.517778 |
| Current classical hierarchy | 0.948308 | 0.003642 | 0.518511 |
| A: 60:40 current + RealMLP logit | 0.950043 | 0.003667 | 0.527410 |
| B: 25:25:50 LightGBM + value/digit logistic + RealMLP logit | 0.949997 | 0.003735 | 0.526869 |
| **C: Standalone RealMLP** | **0.950374** | **0.003816** | **0.529201** |

All 20 classical checkpoints and the five neural checkpoints used identical
OOF IDs and assignments. At inference, each model's test probabilities are
averaged across the five fits before blending. For OOF comparison, rank
transforms act separately within each fold. We reused the frozen A and B
weights. A trailed standalone RealMLP on four of the five folds, and B
trailed it on all five. Standalone RealMLP also led the earlier single-refit
audit and holdout replay. These results supported the choice of standalone
RealMLP for submission.

The RealMLP CSV is byte-identical to the verified archive export, and all
299,984 test IDs match the source order. A comparable five-fold run of the
frequency-and-precision variant would be required to assess the 50:50 neural
blend at this training scale. The matched weights were selected on the
smaller development folds. Full five-fold data give a protocol comparison
on all labeled rows, and the reserved single-refit scores remain separate.

### Targeted GPU follow-up

The historical follow-up used three epochs, 16 members, the later GPU
dependencies, and the development folds. It separates frequency and decimal
precision from the four cross-fitted risk features and two behavior products.
The earlier cent-grid indicators are constant on competition training data
and are omitted. Isolating frequency and precision under the same dependency environment supports attribution. The measured risk and behavior results provided little evidence for a larger combined run.

### Verified Kaggle result

Kaggle scored the standalone five-fold RealMLP submission **59114315** at
**0.951600 public ROC-AUC**, up **0.003550** from the independent-signal
ensemble's 0.948050. At 18:08 CET on 29 November 2026, the public leaderboard
listed the team at **1,181 of 3,575**. The public score is separate from the
five-fold mean and pooled OOF metrics. [Kaggle public leaderboard](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard)

## 12. Optimization

Parameters are learned during a fit. Hyperparameters control the fit.
LIBLINEAR optimizes the logistic loss and penalty. The tree learners choose
new splits and leaf corrections from gradient and Hessian statistics. The
RealMLP experiment uses Adam, which adapts step sizes using first and second
moments of gradients. The selected classical models use LIBLINEAR and
gradient-boosted trees.

Earlier searches used Optuna's Tree-structured Parzen Estimator (TPE).
TPE models where favorable and less favorable trials occur in the search
space and proposes values with a better estimated tradeoff. The search
varied depth, learning rate, estimator count, sampling, and penalties on
development folds. Median pruning reported mean AUC after completed folds
and could stop a weak trial. A shortlist was then checked on the full
development folds. [Earlier optimization code](https://github.com/daaviidmadrid/credit-card-fraud/blob/b0c341bab98a06a4dacc150dec6abeb1c57aae6a/notebooks/02_model_experiments.ipynb)

## 13. Regularization

Overfitting occurs when a learner captures patterns that are unstable on
new rows. L1 penalizes absolute coefficient magnitude and can drive a
coefficient to zero. L2 penalizes squared magnitude and shrinks large
coefficients smoothly, as shown in the sigmoid figure. Logistic penalties
apply to feature coefficients. Boosting penalties act on leaf values.

Depth and leaf limits reduce the number of modeled interactions. Leaf-size
and gain thresholds require evidence before accepting a split. Sampling
rows and columns makes single trees less dependent on particular observations
or predictors. Smoothing regularizes small rate-table cells toward a parent.
Dropout masks neural activations during training, and weight decay shrinks
neural weights. Early stopping uses an internal validation criterion to
limit training when performance ceases to improve.

## 14. Validation strategy

```mermaid
flowchart TD
    accTitle: Competition validation partitions
    accDescr: Three-fold selection occurs inside the development partition. The audit and original holdout evaluate frozen recipes.
    all["699,960 labeled rows"] --> dev["559,968 development rows"]
    all --> hold["139,992 original holdout rows"]
    dev --> sel["475,972 selection rows"]
    dev --> aud["83,996 reserved audit rows"]
    sel --> cv["Three stratified outer folds"]
    cv --> train["Cross-fit encoders and train on two folds"]
    train --> oof["Predict the third fold and align scores by ID"]
    oof --> frozen["Freeze recipe"]
    frozen --> aud
    frozen --> hold
    test["299,984 unlabeled test rows"] --> pred["Predict after full labeled refit"]
```

Stratification preserves the rare fraud proportion in each split. The original
80:20 split uses seed 42, the reserve inside development uses seed 61, and
selection folds use seed 11. Every selection row receives a prediction from
a fit that excluded its label and predictors. Inner supervised features for
training rows exclude each row's own label. The independent signal blend was
also checked with seed 97. Signed stacking used nested inner prediction
generation before scoring each outer fold. The audit trains on selection
rows, and the original holdout trains on the full development partition.

The audit and original holdout have prior project exposure. Repeated searches
on the same selection folds can favor chance results. The alternate split
changes the partitions within the same dataset and is a stability check,
not an independent external replication.

## 15. Ensemble learning

Complementary models make different ranking errors. Blending can improve
ordering when one model recognizes risks another model misses. For two
models scoring one transaction at 0.10 and 0.60, an equal probability average
is 0.35. An equal logit average gives
$\sigma((\operatorname{logit}(.10)+\operatorname{logit}(.60))/2)\approx 0.290$.
For rank averaging, if the two models place a transaction at ranks 2 and 4
among four rows, midpoint percentiles are 0.375 and 0.875. Their equal average
is 0.625. Ties receive the average rank.

The independent-signal ensemble uses clipped component probabilities
(epsilon $10^{-6}$)
for the logit arithmetic. Let $p_L,p_V,p_X,p_S$ denote the four model scores,
$\ell(p)=\log(p/(1-p))$, and $R$ denote average-tie midpoint percentile ranks.
Then

$$
q=\sigma(0.30\,\ell(p_L)+0.455\,\ell(p_V)+0.245\,\ell(p_X)),\qquad
s=0.75\,R(q)+0.25\,R(p_S).
$$

For $n$ rows, $R(p_i)=(\operatorname{rank}(p_i)-0.5)/n$.
Ranks are computed separately within each OOF evaluation fold and across
the complete test batch at inference. Shared transaction order is checked
before combining. ROC-AUC is invariant to strictly increasing transforms of
a final score. Applying such transforms to individual components before
averaging can change the final ranking, which motivates measuring blend methods.

Rank extrapolation adds a bounded correction in the direction of a ranking
difference. Signed ensembles can learn negative weights. Stacking trains
a second model on OOF inputs with an additional evaluation boundary. The
best nested signed logistic stack had positive coefficients. Bounded
interpolation added just 0.000020 CV AUC over the simpler rank blend, below
the complexity threshold. The classical reference uses the fixed formula above.

### Classical and neural-classical architectures

```mermaid
flowchart LR
    accTitle: Independent-signal classical ensemble
    accDescr: LightGBM, value and digit logistic regression, and XGBoost combine by logits. Their rank and the statistical-risk logistic rank combine at 75 and 25 percent.
    lgb["Optimized LightGBM"] -->|"30%"| logits["Weighted logit mean"]
    value["Value and digit Logistic Regression"] -->|"45.5%"| logits
    xgb["XGBoost"] -->|"24.5%"| logits
    logits --> a["Percentile ranks"]
    risk["Statistical-risk Logistic Regression"] --> b["Percentile ranks"]
    a -->|"75%"| final["Weighted rank score"]
    b -->|"25%"| final
```

Candidate A takes a logit average of 60% of this classical rank score and
40% standalone RealMLP. Candidate B applies logit weights of 25% LightGBM,
25% value/digit logistic, and 50% standalone RealMLP. The best matched
three-fold recipe substituted frequency-and-precision RealMLP in candidate A.
The submitted RealMLP keeps the numerical and categorical encoders and
averages probabilities across its members and folds. In the aligned
five-fold replay, neither heterogeneous recipe improved mean ROC-AUC or
Average Precision over standalone RealMLP.

## 16. Experimental results

The logistic baseline reached **0.940388** original-holdout AUC. Original
LightGBM reached **0.944623**, and the tuned LightGBM–CatBoost blend reached
**0.945287**. Earlier ablations showed sensitivity to merchant risk,
velocity, and the scam flag. Those effects demonstrate that the features
are predictive in this dataset. The logistic baseline scored 0.942560 publicly. The original LightGBM reached 0.945680, and the three-model logit blend reached 0.947940.

| Matched experiment | CV ROC-AUC | Audit ROC-AUC | Original holdout ROC-AUC | Holdout AP |
| --- | ---: | ---: | ---: | ---: |
| Three-model logit blend | 0.948024 | 0.946266 | 0.946884 | 0.524886 |
| Independent signal rank blend | **0.948269** | **0.946382** | **0.947021** | **0.525940** |

The latter is submission **59016676** with **0.948050 public ROC-AUC**.
Risk tables helped the statistical logistic model. The gain from the final
blend was small but positive on matched CV, the alternate split, and both
reserved comparisons. Historical trial details are preserved in the
[signal-discovery revision](https://github.com/daaviidmadrid/credit-card-fraud/blob/ea716a196869beb93e2f3cf3c307a6e0862d3ac8/notebooks/02_model_experiments.ipynb).

### Original-data transfer

The CC0 source file contains 20,000 rows with the same 24 predictors,
a different ID field, 339 frauds (1.695%), and no missing values or
duplicated rows. The overlap audit found zero exact 24-predictor matches
and zero matches after coarsening six continuous variables, across selection,
audit, original holdout, and competition test. This checks observable matches
under two definitions. The files still have related synthetic provenance.

The source median amount is 57.51 versus 27.25 in competition training
(KS gap 0.3831). Account balance and distance have KS gaps of 0.1880
and 0.1593. Categories share their vocabularies, but merchant category TV
distance is 0.1347. The tested decimal fields align to cents in both datasets,
while amount aligns to tenths more often in the source (9.81% vs 8.12%).
Conditional fraud rates differ: among transactions with CVV retries, the
source has 186 frauds of 3,342 (5.57%), versus 5,699 of 57,872 (9.85%) in
competition training. [Original dataset and license](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)

| Logistic transfer diagnostic | Matched CV ROC-AUC |
| --- | ---: |
| Competition only | 0.942976 |
| Original only | 0.933529 |
| Pooled fitting sources | 0.942451 |
| Pooled with source loss weight 0.25 | 0.942901 |

All variants scored identical competition validation rows. The source loss
weight changes the logistic loss. Preprocessing fits on the combined fitting pool in each pooled variant. All fixed 20% rank additions to the selected
ensemble scored below its 0.948269 baseline. The selected pipeline therefore
continues to train exclusively on competition data.

### Competitive-modeling research

The 29 November 2026 public snapshot put rank 100 at **0.95794**, with 15
teams at that displayed score. Our **0.951600** was rank 1,181 of 3,575.
The displayed gap was **0.006340**. Kaggle's competition API listed the
deadline as **30 November at 23:59 UTC**, or **1 December at 00:59 in Madrid**.
At the 18:24 Madrid snapshot, about 30 hours 35 minutes remained.
[Kaggle leaderboard](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard) ·
[Kaggle timeline](https://www.kaggle.com/competitions/playground-series-s6e11/overview/timeline)

#### Public evidence and provenance

| Reference | Training or validation evidence | Public score provenance |
| --- | --- | --- |
| Shallow-Tree Stack, historical v34 and later attribution | Fits shallow trees, RealMLP and GLMs on five seed-42 stratified folds with fold-local encodings and digit keys. The wider analysis attaches TabPFN, digit CNN, language-model and other prediction banks. Some historical tuning uses fold 0. | The author's history attributes **0.95502** to 95% of another participant's 0.95504 file and 5% of the stack. The **0.95299** variant also includes external banks. |
| Distance to Fraud Support | Estimates a lower merchant-risk boundary among known frauds, stratifies by velocity and clean regimes, and applies a ranking penalty. The author's separate V1 five-fold experiment improved from 0.9503961 to 0.9504195. | The reported **0.95754** adjusts an external **0.95753** submission. |
| Foundation models on two T4s | The author reports **0.94853** OOF AUC for independently inferred TabPFN-3.5 and **0.94601** for TabICLv2. The context search used fold 0, and the large-pool comparison attaches public banks. | Those OOF scores are component diagnostics. |
| Digit-sequence CNN | The inspected notebook has no external prediction sources. It learns a compact per-transaction digit model on five stratified folds. The author reports **0.94541 pooled OOF AUC** for two seeds. | The cited score is local OOF. |

The stack's language-model discussion serializes each transaction with the
label token first, learned column identifiers, and GPT-2 tokens for its values.
It also reports an OOF test of GPT-2 number-token keys. The public stack
credits attached language-model predictions separately from its own shallow
tree and linear members. The headline scores are author-reported and tied
to the described files and versions. The independently implemented experiments below use only
competition data, project predictions, and the official general-purpose
TabPFN-2 checkpoint. [Shallow-Tree Stack](https://www.kaggle.com/code/alexchilton/credit-card-fraud-lb-0-9550-shallow-tree-stack) ·
[Distance to Fraud Support](https://www.kaggle.com/code/avazaku/s6e11-distance-to-fraud-support) ·
[Digit CNN reference](https://www.kaggle.com/code/sameershaikh27/s6e11-fraud-digit-sequence-cnn-member)

#### Tabular foundation models

TabPFN predicts from labeled context rows using fixed transformer weights.
A context is sampled from the outer fitting partition. The local pilot used
two independent 750-row contexts with a fixed 15% fraud share, one estimator
per context, and probability averaging. Cached context inference avoids
recomputing the same context for each scoring block. Fraud enrichment changes
the training prior, so the reported probabilities should be interpreted as
ranking scores.

**Built with PriorLabs-TabPFN.** Package **10.3.0** is Apache-2.0. The pilot
used the ungated original `tabpfn-v2-classifier.ckpt` file at revision
`275f19d2add9c2c0de38f9ebaded3856599fa2e7`. It is a general-purpose checkpoint
predating S6E11. The separately licensed weights use Prior Labs License 1.1
with attribution obligations. The original TabPFN-2 package limits support
10,000 context rows and 500 features. The TabPFN-3.5 family advertises up to
one million rows. The 3.5 and 3.5-Fast checkpoints are
`tabpfn-v3.5-20260909.safetensors` and
`tabpfn-v3.5-fast-20260909.safetensors`. They use gated non-commercial terms.
Those checkpoints were excluded from the experiment set. The v2 probe used local
inference. Any competition use requires checking the applicable Kaggle and
checkpoint terms. [Package release](https://github.com/PriorLabs/TabPFN/releases/tag/v10.3.0) ·
[Checkpoint terms](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/275f19d2add9c2c0de38f9ebaded3856599fa2e7/LICENSE.txt) ·
[TabPFN model limits](https://docs.priorlabs.ai/models)

TabPFN-2 scored **0.931525 AUC / 0.498966 AP** on 4,000 rows and 67 frauds
from the first matched validation fold. The cached RealMLP scored
**0.940177 / 0.526505** on those same rows. Local CPU fitting and inference
took **44.76 seconds**. This is a feasibility sample. It supplies no
competition-scale OOF score or T4 throughput measurement. Davut Kurşun's historical Kaggle benchmark, *S6E11 TFMs on 2xT4 — Do They Add to the Stack?*, reports **1.6 minutes** for a 50,000-row TabPFN-3.5 context
scoring about 140,000 rows on one fold, and about **40 minutes** at 350,000
context rows. The cited 350,000-row run used about 10.5 GB VRAM. Chunked
and cached inference makes a 299,984-row test batch possible to benchmark.
Context size, fraud coverage, and the number of folds all affect the cost.
Fold-local retrieval and fine-tuning would be separate experiments.

TabM **0.0.3** is Apache-2.0 and shares weights across a parameter-efficient
ensemble of MLPs. Its backbone is closer to RealMLP than a tabular
foundation model or digit CNN. A reference TabM member reportedly scored
0.94708 OOF. TabICLv2's cited component scored 0.94601. The code release
2.2.0 is BSD-3-Clause. The TabM and TabICL runtime, weights and memory
requirements were not tested locally. The project prioritized the measured
TabPFN-2 and digit experiments. [TabM release](https://github.com/yandex-research/tabm/releases/tag/v0.0.3) ·
[TabICL release](https://github.com/soda-inria/tabicl/releases/tag/v2.2.0)

#### Neighbors and positional digits

The distance screen robust-scales merchant risk, velocity, log amount, and
log elapsed time using the fitting rows. An exact KD tree queries each class
separately. The global representation uses L2. The conditional representation
uses L1 within CVV, dispute, and warning-flag regimes, with a global fallback
for small class groups. Cross-fitting excludes the scoring row and its label
when building the supervised training features. A standalone score compares
mean eight-neighbor distances,
$s(x)=\log(\max(d_0(x),\epsilon))-\log(\max(d_1(x),\epsilon))$.

| Matched CPU experiment | Mean ROC-AUC | Mean AP |
| --- | ---: | ---: |
| Global L2 distance ratio | 0.784798 | 0.076497 |
| Risk-regime L1 distance ratio | 0.901433 | 0.293659 |
| Distance logistic | 0.904374 | 0.304634 |
| Distance shallow tree | 0.903172 | 0.301613 |
| Raw shallow tree | 0.931927 | 0.431654 |
| Raw and distance shallow tree | 0.928405 | 0.418747 |
| Fixed support correction to RealMLP | 0.948192 | 0.516290 |
| Digit CNN, 64,000 fitting rows | 0.921837 | 0.386005 |
| Digit CNN, full matched fitting rows | 0.942960 | 0.488627 |
| Existing value/digit logistic | 0.946152 | 0.503602 |
| Existing matched RealMLP | 0.948187 | 0.516291 |
| **80:20 RealMLP and full digit CNN, rank** | **0.949057** | **0.518888** |

The distance and raw-plus-distance scores did not consistently improve RealMLP
in the fixed 80:20 rank screen. The separate support correction estimated the
lower fraud boundary on each fitting fold and applied a prespecified bounded
logit penalty. Its mean gain was 0.000005, with one fold losing AUC.

The digit model decomposes $z=\operatorname{round}(100|x|)$ into ten
positions, with digit $\lfloor z/10^j\rfloor\bmod 10$ at position $j$.
Six columns share two 16-channel convolutions. Learned position embeddings
preserve ordering, and each field's mean and max activations feed the head
alongside scaled magnitudes and categorical embeddings.

```mermaid
flowchart LR
    digits["Ten digit positions per field"] --> conv["Shared embeddings and two convolutions"]
    conv --> pool["Mean and max per field"]
    numeric["Scaled magnitudes"] --> head["128/64 prediction head"]
    cats["Categorical embeddings"] --> head
    pool --> head
    head --> fraud["Fraud probability"]
```

The full matched digit model used three epochs, AdamW at 0.001 and batch
size 1,024. It ran in about 67 seconds on two CPU threads. The fixed 80:20
rank blend improved all three folds by +0.001315, +0.000973, and +0.000322.
The 64,000-row pilot lost to the control. Training-row count mattered for
this recipe. Mean within-fold Spearman was **0.8879** with RealMLP. Across
the top 1% of each matched fold, the models found 2,725 frauds in common,
with 269 unique to the CNN and 390 unique to RealMLP.

#### Isolated stacking and aligned inference

Meta-models fit on the 475,972-row matched OOF development table. Inputs were
the clipped logits of RealMLP and value/digit logistic, absolute logit
disagreement, merchant risk, and CVV retries. The two reserved caches were
opened after fitting all fixed recipes. Their labels were used for scoring.
OOF training and reserve prediction use different base fit sizes, and the
reserves have prior project exposure.

| Recipe | Audit ROC-AUC / AP | Original holdout ROC-AUC / AP |
| --- | --- | --- |
| Standalone RealMLP | 0.948789 / 0.520783 | 0.948813 / 0.536459 |
| 80:20 probability | 0.948821 / 0.521050 | 0.948840 / 0.536588 |
| 80:20 rank | 0.948866 / 0.520641 | 0.948833 / 0.536050 |
| 80:20 logit | 0.948872 / 0.521010 | 0.948868 / 0.536445 |
| Logistic stack | 0.948570 / 0.519367 | 0.948561 / 0.534981 |
| Ridge stack | 0.938313 / 0.431552 | 0.938484 / 0.431606 |
| Shallow-tree stack | 0.947903 / 0.496545 | 0.947871 / 0.515016 |

The fixed 80:20 RealMLP and value/digit logistic logit blend scored
**0.950394** on aligned five-fold OOF versus **0.950374** for RealMLP,
with lower AP and AUC gains on three folds. The new digit CNN uses a
separate fixed 80:20 rank recipe, selected from development before checking
the aligned cache.

| Aligned five-fold recipe | Mean ROC-AUC | Pooled ROC-AUC | Mean AP | Fold SD |
| --- | ---: | ---: | ---: | ---: |
| Submitted RealMLP | 0.950374 | 0.950305 | 0.529201 | 0.003816 |
| Digit CNN | 0.943043 | 0.941147 | 0.495733 | 0.003959 |
| 80:20 RealMLP and digit CNN, rank | 0.950161 | 0.950161 | 0.527815 | 0.003797 |
| 80:20 RealMLP and value/digit logistic, logit | 0.950394 | 0.950332 | 0.529106 | 0.003802 |

The three-fold digit gain reversed at the submitted training scale. The fixed
blend lost AUC on **all five** aligned folds, ranging from -0.000081 to
-0.000318. Mean Spearman rose to 0.9241. Digit fitting and scoring took about
195 seconds on two CPU threads. The aligned AUC and AP gate did not pass,
so the new blend remains a research result. Standalone five-fold RealMLP
remains the selected model.

The CPU digit run used PyTorch 2.9.1+cpu. The TabPFN probe used TabPFN 10.3.0, joblib 1.5.2, and skrub 0.10.0.

#### TabM and targeted RealMLP experiments

The submitted RealMLP scored **0.951600** on the public leaderboard. The
29 November snapshot placed the top-100 cutoff near **0.957940**, a gap of
**0.006340**. The aligned RealMLP reference remains 0.950374 mean fold ROC-AUC,
0.950305 pooled OOF ROC-AUC, and 0.529201 mean AP.

TabM v0.0.3 is the latest tagged implementation in the official Apache-2.0
repository as of 29 November. Its members share weights and use separate
multiplicative adapters. The pilot uses 16 members, two width-512 blocks,
ReLU, 0.1 dropout, 48-bin piecewise-linear numerical embeddings with width
16, and one-hot categories with an unknown code. AdamW uses learning rate
0.002 and weight decay 0.0003 as in the official example. The benchmark fixes
five epochs and batch size 512. It averages positive-class probabilities
across members. Compare original inputs with the archived RealMLP
representation, including inner-fold target encoding. Both configurations
were exercised on a small CPU fixture. Competition-scale timing, memory,
diversity and performance require the manual GPU runs.
[Official implementation and example](https://github.com/yandex-research/tabm/tree/v0.0.3) ·
[PyPI release](https://pypi.org/project/tabm/0.0.3/)

The RealMLP control preserves the archived trainer, 16 members, 512/256/128
hidden layers, three epochs, batch size 288, learning rate 0.073, Adam,
dropout 0.05, weight decay 0.038, label smoothing 0.01, and PBLD embeddings.
PyTabKit schedules use fractional training progress. The old six-epoch
experiment extended the high-rate phase of `flat_anneal` from about 1.8
to 3.6 epochs and stretched the dropout, weight-decay and label-smoothing
schedules. This explains the change in the schedule trajectory. Its role in
the AUC decline remains a hypothesis. The handoff records observed learning
rates at each optimizer update, fitted training loss by epoch and peak CUDA
allocation. No outer scoring labels are passed to the trainer.
[PyTabKit 1.8.0](https://pypi.org/project/pytabkit/1.8.0/)

Run the same-environment control first. Screen TabM raw and RealMLP inputs,
then RealMLP learning rates 0.050 and 0.100. The schedule, batch size, PBLD,
regularization and compact-network selectors each change one control
setting. Use the second matched fold to check initial rankings before
committing to another full run. The lowest-rate probe (0.035) is useful if
0.050 improves stability. Batch 576 at a fixed learning rate tests a regime
with about half as many optimizer updates. No reduced-member result is used
for promotion. Archived T4 RealMLP fitting took about 182 seconds across
three folds and 463 seconds across five folds. Measure TabM fit time,
inference time and peak allocation on the first fold before budgeting the
remaining work.

Compare matched predictions using mean and pooled ROC-AUC, average
precision, fold changes, Spearman correlation and unique frauds in the top
2%. Scan bounded probability, per-fold rank and logit weights only on
complete matched OOF. Promote stable improvements to exact aligned
five-fold assignments after freezing the recipe. Report the five-fold
scores separately. Previously examined reserved labels and non-nested OOF
search can still bias model selection.

The optional TabPFN-2 probe uses the exact 4,000 validation IDs from the
CPU screen and two separate 750-row contexts. Its CPU ROC-AUC/AP was
0.931525/0.498966 versus 0.940177/0.526505 for the matched RealMLP subset
with 67 fraud cases. Measure time, peak GPU allocation and context
sensitivity before considering a larger experiment. The pinned weights are
ungated under the Prior Labs License 1.1, which requires attribution
(**Built with PriorLabs-TabPFN**). Competition eligibility is unconfirmed.
[Checkpoint license](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/275f19d2add9c2c0de38f9ebaded3856599fa2e7/LICENSE.txt)

#### Class-conditional density screen

On the 475,972 development rows, median merchant risk was 34.0 for
legitimate transactions and 45.9 for fraud. Median velocity was 18.5 and
26.6, respectively. Those fields separated the classes more at the coarse
quantile scale (Jensen–Shannon divergence 0.156 and 0.114 bits) than at the
cent-digit scale (0.001 and 0.005 bits). All six examined continuous fields
lay on hundredth-unit grids. Cent digits separated classes most clearly in
the elapsed-time field (0.013 bits), while authentication method (0.101)
and merchant category (0.057) showed class-dependent category frequencies.
Unequal class counts limit how directly distinct-value counts can be
compared. These patterns identify differences in the sample, without
establishing how the synthetic data was generated.

The screen fit 17 marginal log likelihood ratios, four conditional ratios
for CVV retries and dispute status, and one 8 × 8 merchant-risk/velocity
joint ratio. Pooled priors regularize rare counts and regime tables back off
to marginals. Three inner splits build supervised training features from
disjoint references. Each outer scoring fold is transformed only using
its fitting rows. The models use density features alone to assess the signal.

| Matched experiment | Mean ROC-AUC | Mean AP | 80:20 RealMLP rank blend ROC-AUC |
| --- | ---: | ---: | ---: |
| Archived RealMLP | 0.948187 | 0.516291 | 0.948187 |
| Marginal density logistic regression | 0.858221 | 0.156934 | 0.942015 |
| Joint and conditional density logistic regression | 0.858170 | 0.157213 | 0.941968 |
| Shallow density tree | 0.871304 | 0.207457 | 0.943152 |

All fixed blends decreased AUC on all three folds. The matched density
screen took about 3.6 seconds per fold with a four-thread OpenMP limit.
Density augmentation inside RealMLP or TabM remains a lower-priority ablation until
a same-feature control supports a direct comparison.
[Statistical models](../02_statistical_models.ipynb)

#### Aligned five-fold learning-rate and epoch trials

Eight RealMLP trials shared the reference's exact 699,960 labeled rows,
five stratified folds (seed 42), feature representation and 16 members per
fold. Only the learning rate and epoch count changed. All eight archives
matched the source fingerprints, archived settings and dependency versions,
official CSV hashes, ordered training and test IDs, and 40 recorded
checkpoint hashes. Each compact OOF vector exactly matched its fold
checkpoints. Each 299,984-row test vector equaled the five-fold average.
The compact trial exports contain averaged predictions, so their
individual-member averaging cannot be independently reconstructed.

| Configuration | Mean fold ROC-AUC | Pooled OOF ROC-AUC | Mean AP | Mean fold Spearman vs. reference |
| --- | ---: | ---: | ---: | ---: |
| Original RealMLP | 0.950374 | 0.950305 | 0.529201 | 1.000000 |
| LR 0.100, 3 epochs | 0.950295 | 0.950220 | 0.528484 | 0.998721 |
| LR 0.125, 3 epochs | 0.950148 | 0.950071 | 0.527438 | 0.997593 |
| LR 0.100, 2 epochs | 0.950108 | 0.950018 | 0.527623 | 0.996668 |
| LR 0.150, 3 epochs | 0.950102 | 0.950030 | 0.526750 | 0.996652 |
| LR 0.073, 4 epochs | 0.950096 | 0.950028 | 0.528602 | 0.996686 |
| LR 0.175, 3 epochs | 0.949976 | 0.949916 | 0.526172 | 0.995950 |
| LR 0.150, 2 epochs | 0.949793 | 0.949702 | 0.525568 | 0.994241 |
| LR 0.050, 4 epochs | 0.948367 | 0.948297 | 0.522207 | 0.982822 |

All eight trials lost mean AUC and AP. LR 0.100 over three epochs was
closest and improved only fold 5. LR 0.150 over three epochs was worse on
all five aligned folds. Its reported matched three-fold score, 0.949575
against a same-run control of 0.948203, establishes a useful contrast in
outcomes. The matched artifacts were outside this upload. At batch 288
the same implementation processes about 1,101 updates per epoch for
317,315 fitting rows, versus the measured 1,944 with 559,968 fitting rows.
The five-fold logs record 3,888, 5,832, and 7,776 total updates for two,
three, and four epochs, with about 60% at the starting rate. Fitting-set
composition and optimizer budget both change across protocols, so the
observed reversal cannot be attributed to either in isolation. The measured
trial fitting times on a T4 were 324–325 seconds for two epochs, 446–449
seconds for three, and 569–575 seconds for four across all five folds. Peak
allocated GPU memory was about 1.476 GiB.

| Trial AUC gain in millionths | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR 0.100, 3 epochs | -206.4 | -102.2 | -30.6 | -194.6 | +134.3 |
| LR 0.125, 3 epochs | -423.2 | -241.8 | -222.3 | -304.4 | +61.7 |
| LR 0.100, 2 epochs | -404.7 | -193.5 | -329.3 | -362.5 | -40.2 |
| LR 0.150, 3 epochs | -444.6 | -264.6 | -259.3 | -377.4 | -13.8 |
| LR 0.073, 4 epochs | -171.0 | -246.9 | -281.0 | -304.4 | -388.4 |
| LR 0.175, 3 epochs | -609.2 | -447.6 | -378.4 | -518.2 | -39.7 |
| LR 0.150, 2 epochs | -874.7 | -556.6 | -535.4 | -614.3 | -327.2 |
| LR 0.050, 4 epochs | -1813.4 | -1926.6 | -1760.0 | -1795.9 | -2740.5 |

The blend grid used 1,068 recipes across probability, fold-local rank and
logit averaging. It tested equal weights and nonnegative reference weights
of 50–90%, with at most two alternatives in the compact recipes. The
regularized objective subtracts a multiple of the squared distance to
100% reference from mean fold AUC. In the leave-one-fold-out diagnostic
each recipe is selected on four folds and scored on the fifth. The base
fits overlap fold partitions and the OOF rows have prior selection
exposure, so the diagnostic is weaker than fully nested validation.

| Selected recipe | Mean fold ROC-AUC | Pooled OOF ROC-AUC | Mean AP |
| --- | ---: | ---: | ---: |
| Equal probability, all nine | 0.950350 | 0.950278 | 0.528916 |
| Equal rank, all nine | 0.950357 | 0.950357 | 0.528786 |
| Equal logit, all nine | 0.950363 | 0.950291 | 0.528863 |
| 60% reference, 5% per trial, logit | 0.950392 | 0.950322 | 0.529156 |
| 80% reference, 20% LR 0.150 × 3, logit | 0.950385 | 0.950316 | 0.529006 |
| 50% reference, 25% LR 0.150 × 3, 25% LR 0.073 × 4, probability | 0.950403 | 0.950335 | 0.529249 |
| Same triple, rank | 0.950405 | 0.950405 | 0.529179 |
| Same triple, logit | 0.950406 | 0.950339 | 0.529223 |

The logit triple gained **0.000032** mean AUC and 0.000021 mean AP. Its best
two-model comparator gained about 0.000010 AUC and lost AP. The weakest and
least correlated trial, LR 0.050 over four epochs, did not improve the
reference-anchored pair. Fold-local rank normalization alone changes the
reference pooled AUC from 0.950305 to 0.950374. Compare the rank triple's
0.950405 pooled AUC to that rank-normalized reference.

| Fold | Reference ROC-AUC | Logit triple ROC-AUC | Gain |
| --- | ---: | ---: | ---: |
| 1 | 0.949865 | 0.949884 | +0.000019 |
| 2 | 0.951224 | 0.951273 | +0.000049 |
| 3 | 0.955561 | 0.955588 | +0.000027 |
| 4 | 0.950358 | 0.950349 | -0.000008 |
| 5 | 0.944865 | 0.944937 | +0.000072 |

| Penalty coefficient | Mean leave-one-fold-out AUC gain | Improved folds | Standalone selected |
| ---: | ---: | ---: | ---: |
| 0 | +0.000026 | 3/5 | 0/5 |
| 0.0001 | +0.000015 | 5/5 | 0/5 |
| 0.0003 | +0.000001 | 4/5 | 0/5 |
| 0.001 | -0.000000 | 0/5 | 5/5 |

The 0.0001 penalty selected an 80:10:10 version of the logit triple on the
full OOF set (0.950394 mean AUC, 0.950326 pooled AUC, 0.529238 AP). Its
leave-one-fold-out variants gained on all five folds, by 0.000015 on average.

Standalone five-fold RealMLP remains selected at **0.951600 public ROC-AUC**.
The small, post-selection gain did not justify a new submission file.

Prioritize an aligned official TabM run for architectural diversity.
Next, test the exact RealMLP recipe with a new learner seed (43) and a
predeclared 50:50 probability blend. Keep the outer folds and preprocessing
seeds fixed. The earlier frequency/precision model gained only 0.000103
matched AUC, so an aligned replay of that single feature variant ranks
behind TabM and the seed test. If another RealMLP tuning slot is warranted,
change one setting per run. Start with PBLD output width 12, frequency
initialization 0.50, or an earlier-decay schedule at LR 0.073. Test just
one nearby learning rate such as 0.085 if a later slot remains. To isolate
training duration from the schedule, compare runs with matched update
budgets or schedule transitions specified in absolute optimizer updates.
Five-fold selection results and public leaderboard scores measure
different things. No leaderboard feedback enters the search.

#### Aligned frequency and precision ablations

The new presets reproduce the verified historical feature block on the
reference five-fold assignments. The original signals are exact-value
log frequencies of amount and elapsed hours, rounded fractional parts of
account balance and merchant risk, and two hundredth-grid indicators.
The frequency tables use fitting rows only, with zero for unseen values.
Fractions and indicators are computed independently per row. Both grid
indicators are constant in the verified training file. The test file has
one off-grid amount and zero off-grid elapsed times. The handoff retains
both indicators to preserve historical preprocessing exactly.

Run `realmlp_frequency_precision`, then `realmlp_frequency_only` and
`realmlp_precision_only` under `reference_five_fold` and `all_folds`.
The presets use LR 0.073, three epochs, 16 members, and the original fit
settings. Feature names, values, and order were replayed against the
archived feature code. The patch preserves the original control and
legacy implementation fingerprint. A feature-specific fingerprint signs
the new feature code. Both use the existing compact OOF and test archive
and fold-resume path. The aligned GPU outcomes remain pending.

The analysis prespecifies one 50:50 probability blend with an independent
RealMLP seed. For raw TabM it evaluates probability, rank, and logit
averages at weights of 10–50% for TabM in ten-point steps. Report fold AUC
and AP deltas and mean and per-fold Spearman. The top 1% of each fold
provides an equal alert budget for counting frauds found by one model or
both. The evidence for a useful blend comes from ranking performance and
fold stability. Diversity counts help explain the result. The replay
verifies complete fold metadata and uses no leaderboard labels or scores.
[Neural networks](../03_neural_networks.ipynb)

#### Categorical and decimal interactions on aligned folds

An independently trained shallow LightGBM screen tested seven shrunk
categorical and magnitude-bin interaction log-odds features and three
decimal features conditioned on coarse magnitude and a categorical
feature. The pair tables shrink toward their parent group, which
shrinks toward the overall fitting prior. Ordinal bin boundaries and
categories are learned on fitting rows. Inner three-fold cross-fitting
builds the supervised training inputs. Outer scoring rows use fitting
data only.

| Aligned diagnostic | Mean ROC-AUC | Mean AP | 90:10 RealMLP logit blend AUC | Blend AP |
| --- | ---: | ---: | ---: | ---: |
| Reference RealMLP | 0.950374 | 0.529201 | 0.950374 | 0.529201 |
| Raw shallow LightGBM | 0.945624 | 0.496698 | 0.950419 | 0.529036 |
| Add categorical and magnitude-bin interactions | 0.945747 | 0.493904 | 0.950447 | 0.528944 |
| Also add conditional cent-digit interactions | 0.945594 | 0.494094 | 0.950426 | 0.528962 |

Holding the classifier fixed, the categorical and magnitude features
gained 0.000122 AUC over raw inputs and lost 0.002795 mean AP. The fixed
blend gained 0.000072 AUC over RealMLP, with gains on four folds and lower
AP. Adding conditional cents decreased mean AUC. These results show a
small reproducible interaction signal and provide no practical reason to
promote the blend. The search for stronger independent predictors
prioritizes the official TabM and independent-seed experiments already
in progress.
[Statistical models](../02_statistical_models.ipynb)

## 17. Independent additive models and ensemble assessment

The post-competition study uses the 699,960 labeled transactions in
source-file order and the original five stratified folds. The recovered
RealMLP artifacts give 0.950374 mean AUC, 0.950305 pooled OOF AUC and
0.529201 mean AP. The authenticated Kaggle records show 0.951600 public
and 0.947270 private AUC for submission 59114315. The final private
leaderboard places the team 1,474th, and the final public download shows
1,263rd. The figures come from competition-period results. Later research
has local validation and validated CSVs.

The independent implementation takes methodological inspiration from the
written second-place description. Its headline 0.953299 CV is a research
target. The description leaves some architecture and validation details
unspecified, including which AUC aggregation the headline uses. Every
competition-specific prediction used here was generated locally or
recovered from our own verified model runs.
[Reference write-up](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/2nd-place-solution)

### Exact values, digits and smoothing

For a token with $s_v$ frauds and $n_v$ observations, a training
table estimates $p_v=(s_v+\alpha p_0)/(n_v+\alpha)$, where $p_0$ is
the fraud rate in the fitting partition. A token seen once as fraud at
$p_0=0.0167$ and $\alpha=20$ yields about 0.064, while an unseen token
returns 0.0167. The GLM consumes clipped log-odds and optional
log frequencies. The experiment registry compares five, 20, and 100
pseudo-observations, a multi-smoothing representation, and raw rates.

Exact keys preserve the numeric input before converting it for model
training. The digit representation extracts integer units, integer tens,
tenths, hundredths, and two-position suffixes from six decimal variables.
It avoids rounding carry at values such as 12.999. The separate
hierarchical trial smooths the count toward a larger magnitude bin and
adds piecewise-linear basis functions at fitting-fold quantiles. The
sparse alternative hashes categorical and binned numeric pairs into
bounded categorical columns without using target labels.

Training representations use three inner stratified folds. A scored row
uses tables fitted without that row. The GLM correction uses an
additional split inside each inner GLM's fitting rows, so supervised
inputs to that GLM have the same protection. Outer scoring and test
features use the full outer-fitting tables.

### Additive logistic and boosting models

The GLM estimates a log-odds margin $z(x)$. Logistic cross-entropy is
$\log(1+\exp(z))-yz$, which directly accommodates a raw-score offset.
A shallow booster learns a correction $h(x)$, and inference uses
$\sigma(z(x)+h(x))$. With a base margin of −2.0 and correction 0.3,
the final probability is about 0.154. LightGBM's prediction returns the
tree contribution when fit with `init_score`, so inference adds the GLM
margin explicitly. XGBoost returns the supplied `DMatrix` base margin
with its tree predictions. The inference code supplies it once and
applies a single sigmoid. Tests compare against omitted and duplicated
offsets. A margin-as-feature tree and label-free independent blends
provide comparators.

The learning curves use 100, 220, and 360 boosting rounds for two-,
three-, and four-leaf trees. Each curve shares one fit per fold. One
bagged four-leaf recipe changes the learning rate, leaf support, feature
fraction, and subsampling together as a separate benchmark. The L2
controls use batch logistic optimization. The initial L1 and elastic-net
stochastic recipes are optimization diagnostics. A bounded nonnegative
split of the coefficients supplies an independent batch sparse-GLM
check on the screened fold.

### Prediction bank, rank stacks and model admission

Prediction artifacts carry data and fold fingerprints, model settings and
dependency versions, exact row IDs, metrics, and SHA-256 checksums.
Per-fold OOF arrays are checked against the aggregate, and archived test
vectors are verified against their five-fold mean. Checkpoint totals,
distinct model configurations, and stack dimensions are reported separately.

Ranks use the midpoint of the tied ranks inside a scoring partition,
measured independently per model. The same transform is used for
isolated assessment. Ranking within folds can change pooled AUC without
changing the individual fold AUCs. Report both, with the transformation
identified. A family-aware logistic stack rescales each column in a
family of size $m$ by $1/\sqrt{m}$, equivalent to weighting squared
coefficients of that family by $m$ in the original coordinates.
Identical columns are collapsed. Conventional L2, rank correlations above
0.995, and group means provide distinct comparators.

The forward procedure begins with a reference, screens single additions,
and tests pairs from a fixed shortlist of five. Each step assigns 20%
of mass to an addition, or divides it equally between two additions. Its
copy control replaces the candidates with the nearest selected outputs
at the same weight. The 10% version gives a second predefined setting.
The primary screen needs a mean AUC gain of 0.00001 against the copy,
at least four positive folds out of five, a positive 2.5th-percentile
bootstrap bound, and positive gain against the second copy. The isolated
three-fold inner bank requires three positive folds. Continue until no
addition qualifies or the 40-model ceiling is reached.

The paired bootstrap resamples positives and negatives separately in
each fold and reuses the same resampled observations for both scores.
Tie-aware weighted AUC is recomputed 399 times. This estimates uncertainty
conditional on the existing fits and labels. It does not include
retraining variation or adjust for repeated model search. Aligned OOF
meta-fold replay is exploratory because underlying base fitting sets
overlap. In the isolated evaluation, the fifth outer fold is excluded from
all inner base and meta fits. It remains a historically explored fold.

### Neural feasibility and reproducible inference

The transformer uses fitting-only numeric scales and categorical
vocabularies. Feature identity embeddings are added to scalar and
category representations. During pretraining the network replaces
selected tokens with a learned mask and reconstructs numeric features
with Huber loss and categorical features with cross-entropy. The
inductive experiment sees only fitting inputs. The transductive protocol
can see unlabeled scoring inputs and reports separately. Fine-tuning uses
a binary classification head with the same held-out labels isolated
until scoring. The pilot has 6,000 fit and 4,000 scoring rows.

| CPU neural feasibility run | ROC-AUC | AP |
| --- | ---: | ---: |
| Transformer without pretraining | 0.885602 | 0.287564 |
| Inductive masked pretraining | 0.875679 | 0.272211 |
| Transductive masked pretraining | 0.862985 | 0.271786 |
| DistilGPT2 plain text, frozen backbone | 0.696046 | 0.091784 |

The text pilot used 256 fitting rows with 48 frauds and 512 scoring rows.
It tests the serialization and classification path rather than full-scale
performance. The text layouts support plain value sequences, named
fields, and position-exposed numerical digits. DistilGPT2 is an
Apache-2.0 general-purpose checkpoint at a pinned revision. The reference
GPU configuration fine-tunes the last transformer block and classifier.
[Checkpoint and license](https://huggingface.co/distilbert/distilgpt2/tree/2290a62682d06624634c1f46a6ad5be0f47f38aa)

The two GPU experiments used separate runtime configurations. Their fold archives are
checksummed, split into pieces up to 26 MiB, and updated after each completed
fold. The status and metrics CSVs are cumulative per session. Resume
rebuilds the verified ZIP from its manifest or reads the intact ZIP and
restores the original fold checkpoints. Neither the new GPU runs nor
missing historical TabM outputs are reported as measured results.

### Predefined low-risk ranking rule

Merchant risk below 12.8 is a published prior hypothesis. The verified
training file contains 11,613 qualifying rows and zero observed frauds.
The test file contains 4,980 qualifying rows. A one-sided binomial 95%
upper bound is about 0.0258% under an independent Bernoulli model. The
observations support a low-risk ranking policy, without settling the
true fraud probability of the region.

Placing qualifying rows below the rest while preserving both within-group
orders improves RealMLP on all five aligned folds. Its mean AUC moves
from 0.950374 to 0.950423, pooled AUC from 0.950305 to 0.950354 and mean
AP from 0.529201 to 0.529216. The paired AUC difference interval is
approximately [0.000041, 0.000056]. The held-out fold scores use the
same published threshold. Scores after the transformation support
prioritization and should be interpreted as rankings.

### Measured aligned and isolated comparisons

The CPU bank contains 30 aligned configurations from 23 outer estimator
fits per fold, including EBM and hashed-pair logistic. Three additional
inner GLM fits per fold generate independent correction margins. Counts
exclude restarted work and the isolated assessment. Different tree-count
checkpoints share one fit. The verified bank adds 13 historical configurations
and uses 19 columns in the exploratory stack. Summed primary
estimator durations for the core grid were about 19.2 minutes,
excluding shared transformations, shared inner GLMs, EBM, hashing and inference.
Individual records include feature widths, timings, fold metrics and hashes.

| Aligned CPU configuration | Mean ROC-AUC | Pooled OOF ROC-AUC | Mean AP |
| --- | ---: | ---: | ---: |
| catboost encoded | 0.947640 | 0.947605 | 0.519290 |
| LightGBM, GLM margin as feature | 0.948631 | 0.948340 | 0.509159 |
| glm category | 0.941273 | 0.941244 | 0.486391 |
| L2 GLM with exact and digit encodings | 0.948269 | 0.947798 | 0.517667 |
| glm combined a100 | 0.948113 | 0.947618 | 0.516571 |
| glm combined a5 | 0.948170 | 0.947754 | 0.517136 |
| glm combined multi | 0.948206 | 0.947616 | 0.517203 |
| glm combined rates | 0.945921 | 0.945423 | 0.506956 |
| glm digits | 0.944226 | 0.944201 | 0.500096 |
| glm elastic | 0.773953 | 0.636634 | 0.095491 |
| glm exact | 0.947340 | 0.946893 | 0.513588 |
| glm l1 | 0.081701 | 0.108456 | 0.008644 |
| glm raw | 0.927230 | 0.927198 | 0.424479 |
| glm tight | 0.948166 | 0.947751 | 0.517002 |
| lgbm category | 0.946035 | 0.945990 | 0.502908 |
| lgbm encoded | 0.948353 | 0.948331 | 0.512976 |
| offset2 100 | 0.948388 | 0.948214 | 0.518732 |
| offset2 220 | 0.948561 | 0.948389 | 0.519872 |
| offset2 360 | 0.948674 | 0.948498 | 0.520628 |
| offset3 100 | 0.948687 | 0.948422 | 0.520800 |
| offset3 220 | 0.948917 | 0.948629 | 0.522599 |
| offset3 360 | 0.949010 | 0.948728 | 0.523669 |
| offset4 100 | 0.948812 | 0.948408 | 0.521833 |
| offset4 220 | 0.948985 | 0.948565 | 0.523472 |
| LightGBM GLM offset, four leaves × 360 rounds | 0.949056 | 0.948608 | 0.524248 |
| offset4 sampled 250 | 0.948970 | 0.948858 | 0.522557 |
| LightGBM GLM offset, bagged four-leaf × 500 rounds | 0.949095 | 0.948950 | 0.523841 |
| XGBoost GLM offset | 0.948885 | 0.942556 | 0.522358 |
| Explainable Boosting Machine | 0.946044 | 0.946018 | 0.507657 |
| Hashed-pair logistic | 0.942759 | 0.942737 | 0.492332 |

The strongest offset, **LightGBM GLM offset, bagged four-leaf × 500 rounds**, improves the combined L2 GLM
by **0.000826** mean AUC on identical folds. The benchmark changes
both model complexity and shrinkage in the bagged recipe. The hierarchical
basis and sparse GLM screen used fold 1. The nonlinear offset reached
0.948136, below the simpler four-leaf offset at 0.948361. The L1 and
elastic-net batch fits reached 0.947062 and 0.947111. The screen was stopped
after that fold. The initial stochastic fits were materially weaker and
are recorded as optimization failures. The XGBoost offset reached 0.948885
mean AUC and 0.942556 pooled AUC. The discrepancy shows the importance of
reporting the fold and pooled comparisons separately.

| Aligned OOF blend diagnostic | Mean ROC-AUC | Pooled OOF ROC-AUC | Mean AP |
| --- | ---: | ---: | ---: |
| 80:20 logit | 0.950678 | 0.950650 | 0.530707 |
| 80:20 probability | 0.950707 | 0.950681 | 0.530750 |
| 80:20 rank | 0.950656 | 0.950655 | 0.530689 |
| Rank stack, correlation | 0.949395 | 0.949336 | 0.523760 |
| Rank stack, family | 0.949458 | 0.949398 | 0.524319 |
| Rank stack, l2 | 0.949782 | 0.949717 | 0.525714 |
| Rank stack, summaries | 0.949453 | 0.949393 | 0.524298 |
| Pairwise selection | 0.950659 | 0.950658 | 0.530756 |
| Rank stackers at 50:50 | 0.950424 | 0.950425 | 0.529234 |
| Rank stackers at 65:35 | 0.950216 | 0.950215 | 0.528137 |
| Rank stackers at 80:20 | 0.949938 | 0.949938 | 0.526714 |

The aligned forward search applied copy-control checks to 7 promising
additions or pairs. Of these, 1 reached paired bootstrap and
1 passed all admission gates. The final forward weights were
offset4_360 10%, offset4_sampled_500 10%, realmlp 80%. The pair search and meta-fold rank results share historical
development data. They are exploratory comparisons.

The three-seed average reached 0.950659 mean AUC.

The following comparison removes outer fold 5 from all fits and weight
selection. It uses a fixed CPU subset and 383.3
seconds of inner-bank fitting. The inner search checked 1 candidate
additions against copies. The 65:35 blend's paired 95% AUC difference interval
against the four-leaf offset was [-0.000082, +0.000778].

| Isolated fold 5 | ROC-AUC | AP |
| --- | ---: | ---: |
| 65 35 rank | 0.943870 | 0.506680 |
| catboost encoded | 0.942095 | 0.503798 |
| L2 GLM with exact and digit encodings | 0.943123 | 0.499523 |
| group summary rank stack | 0.943760 | 0.505293 |
| grouped rank stack | 0.943760 | 0.505297 |
| lgbm encoded | 0.942506 | 0.496283 |
| offset3 220 | 0.943693 | 0.505362 |
| LightGBM GLM offset, four leaves × 360 rounds | 0.943517 | 0.507934 |
| pairwise | 0.943791 | 0.508351 |
| rank 65 35 low risk | 0.944003 | 0.506718 |
| ungrouped rank stack | 0.943849 | 0.505988 |

The predefined rule's paired fold AUC gains are
+0.000045, +0.000038, +0.000045, +0.000045, +0.000069. The frozen hybrid confirmation below determines
which ranking candidate to retain. Private
post-competition AUC remains unevaluated. On 4 December 2026, the
authenticated competition metadata reported submissions enabled and 100
available. Whether a late submission receives public and private scores
could not be verified without a new submission.

The same 4,000 scoring rows used in the transformer pilot gave EBM
**0.942014 AUC / 0.484834 AP**
and raw TabM **0.933870 / 0.423821**.
EBM's aligned scores are in the main table. TabM's small run does not
establish aligned five-fold performance. On the common 512 GPT scoring
rows, structured text reached 0.745969 AUC and 0.056506 AP,
and digit text reached 0.694941 AUC and 0.160270 AP. The GPT
pilot supports the training path but offers weak predictive evidence.
[Statistical models](../02_statistical_models.ipynb) · [Neural networks](../03_neural_networks.ipynb)

### Frozen hybrid confirmation

The 80:20 probability blend was frozen after aligned screening and before
scoring the two historical reserves. The CPU offset model was refit on the
exact fitting IDs used by the archived RealMLP single-refits, 475,972 for
the audit and 559,968 for the original holdout. The fixed acceptance gate
required positive AUC and AP changes on both reserves and a positive
lower bound on the paired mean AUC confidence interval. The reserve
partitions have prior exposure and fit sizes differ from the final
five-fold test ensemble.

| Reserve | Recipe | ROC-AUC | AP |
| --- | --- | ---: | ---: |
| Audit | 80:20 RealMLP and bagged GLM offset | 0.949231 | 0.522675 |
| Audit | 80:20 RealMLP and bagged GLM offset, with fixed low-risk demotion | 0.949301 | 0.522700 |
| Audit | reference | 0.948789 | 0.520783 |
| Audit | RealMLP with fixed low-risk demotion | 0.948848 | 0.520800 |
| Holdout | 80:20 RealMLP and bagged GLM offset | 0.949181 | 0.537996 |
| Holdout | 80:20 RealMLP and bagged GLM offset, with fixed low-risk demotion | 0.949233 | 0.538004 |
| Holdout | reference | 0.948813 | 0.536459 |
| Holdout | RealMLP with fixed low-risk demotion | 0.948861 | 0.536466 |

The hybrid improvement over unadjusted RealMLP had a paired 95% interval
of [+0.000197, +0.000608]. Comparing the two
risk-adjusted recipes gave [+0.000206,
+0.000615]. The selected local candidate is
**80:20 RealMLP and bagged GLM offset, with fixed low-risk demotion** at **0.950764** mean
ROC-AUC, **0.950738** pooled ROC-AUC and
**0.530772** mean AP. Its mean AUC remains
**0.002535** below the research target. The exploratory rank
triple and 65:35 stack are documented separately.
[Validation strategy](#14-validation-strategy)

## 18. Multiscale additive models and neural follow-up

### Numerical representation and GLM optimization

All six decimal predictors fit a signed thousandth-unit grid within a
floating-point tolerance of $10^{-6}$ in scaled units. The labeled values
also fit a cent grid. One test amount requires the finer grid.
Integer arithmetic preserves that value and prevents decimal carry when
extracting digits. The exact and rounded decimal keys retain the sign on this dataset.
An unseen value gets the fitting prior and zero log frequency.

The feature ladder adds signed integral and decimal scales, positional
and multi-position digits, log-magnitude bins, and nine selected
category and conditional interactions. Counts and smoothed fraud rates use
only fitting rows. The strongest 297-column design uses log odds at
smoothing strengths 5, 35 and 125, exact-value frequencies, standardized
columns clipped at twelve standard deviations, and stronger effective L2
penalties on interaction and frequency families. The joint contrast
between the 123- and 297-column designs includes smoothing and family
penalties.

| Aligned GLM representation | Mean ROC-AUC | Pooled ROC-AUC | Mean AP |
| --- | ---: | ---: | ---: |
| Historical GLM | 0.948269 | 0.947798 | 0.517667 |
| Original columns, 3 inner folds, controlled | 0.948304 | 0.948093 | 0.517899 |
| Original columns, 5 inner folds | 0.948356 | 0.948182 | 0.518356 |
| Original columns, two repeats of 3 inner folds | 0.948297 | 0.947488 | 0.518185 |
| Magnitude features alone above controlled baseline | 0.949858 | 0.949678 | 0.525288 |
| Interactions alone above controlled baseline | 0.949113 | 0.948920 | 0.523588 |
| Magnitude and interaction features, single smoothing | 0.950095 | 0.949928 | 0.528074 |
| Multiple log-odds scales and family penalties | **0.950307** | **0.950140** | **0.529029** |
| Single smoothed raw rates | 0.947381 | 0.947262 | 0.517986 |
| Sparse frequent one-hot effects, capped L-BFGS | 0.947357 | 0.945655 | 0.516760 |
| Leave-one-out for keys with at least 128 other fitting rows | 0.915672 | 0.911719 | 0.367294 |

Increasing inner fitting size with five folds moved AUC by +0.000053
under the controlled baseline. The new feature groups accounted for
a substantially larger gain. The sparse run hit 200 iterations in
all five folds, so the negative result applies to this fit budget.
The leave-one-out diagnostic fell back to cross-fitting on rare keys.
A synthetic check confirmed the exact encoding is invariant to its
row's label. Even so, the resulting model lost substantial AUC on
every fold. Within-token differences created by row exclusion can be
unrepresentative of the full fitting-table values seen at inference.

A separate 50,000-fit/25,000-score optimization diagnostic found
standardized magnitudes up to 26.21. The original stochastic elastic
net reached 0.908274 AUC and hit its iteration cap with a coefficient
norm of 43.21. Clipping alone reached 0.920198. Clipping and a constant
step of 0.003 reached 0.939103 with a norm of 1.46. SAGA reached
0.939197 with L1 in 48 iterations and 0.939028 with elastic net in 97
iterations. The old stochastic L1 reached 0.091596 on this sample.
These controls show that optimization can account for a large part of
the earlier failure. Solver results from this sample are separate from
the aligned full dataset measurements.

### Additive boosting

Each outer-fitting row receives a GLM margin learned without that row.
The residual trees fit against those margins. At scoring time LightGBM
adds its raw correction to the outer-trained GLM once. XGBoost uses
the GLM as an explicit base margin. CatBoost includes the supplied
inference Pool baseline in its raw score. A deterministic fixture
verified the latter behavior to $1.2\times10^{-7}$.

The first-fold screen compared shallow capacity, sampling, regularization,
an independent seed, GLM probabilities or logits as input features, and
an independent tree model. With the single-smoothing GLM at 0.949056 AUC,
the seven-leaf offset reached 0.949557. A fitting-only selection of
correction size and rounds selected seven leaves and 180 rounds and
reached 0.949563. XGBoost and CatBoost offsets
reached 0.949545 and 0.949516. Joint calibration of the two margins
reached 0.949084. It estimates the stage weights and intercept together
while the learned coefficients and trees remain fixed.

The ten-leaf correction reduced fitting log loss from 0.043617 at 100
rounds to 0.039465 at 850 rounds. Outer AUC peaked at 0.949515 among
the recorded checkpoints and fell to 0.949056. These outer learning
curves provide overfitting diagnostics. The fitting-only selection
used a separate 180,000-row fit and 45,000-row tuning partition.

| Aligned offset on the multiscale GLM | Mean ROC-AUC | Pooled ROC-AUC | Mean AP |
| --- | ---: | ---: | ---: |
| Historical four-leaf sampled offset | 0.949095 | 0.948950 | 0.523841 |
| LightGBM, four leaves | 0.950462 | 0.950437 | 0.531100 |
| LightGBM, seven leaves | 0.950477 | 0.950488 | 0.531150 |
| LightGBM, four leaves on raw correction features | 0.950440 | 0.950264 | 0.529846 |
| CatBoost, depth three | **0.950502** | **0.950521** | **0.531332** |

The promoted four models share 123 correction features where applicable
and reuse the verified outer GLM margins. They required 20 correction
fits and 15 inner GLM fits for five folds. Shared feature and margin
preparation averaged 38.4 seconds per fold. Correction fitting ranged
from 10.5 seconds per fold for the 23-column raw LightGBM to 31.2 seconds
for four-leaf LightGBM with encoded inputs. This run and the six-configuration
GLM ladder used a four-vCPU CPU environment. The 297-column GLM averaged
13.6 seconds per fit, and the sparse L-BFGS fit averaged 49.1 seconds.

### Frozen replacement on historical reserves

The seven-leaf LightGBM replacement was fixed before scoring the
reserves. Both comparisons use an 80:20 probability blend with the
same RealMLP predictions, partition IDs and low-risk threshold. The
older bagged offset was refit as the copy control.

| Historical reserve | Incumbent ROC-AUC / AP | Seven-leaf replacement ROC-AUC / AP |
| --- | ---: | ---: |
| Audit | 0.949301 / 0.522700 | 0.949426 / 0.523007 |
| Original holdout | 0.949233 / 0.538004 | 0.949409 / 0.538441 |

The paired mean AUC difference interval was
**[−0.000037, +0.000314]** at 95%. Both point estimates and AP improved.
The interval includes zero, and this result did not pass the frozen
replacement gate. Both reserves have prior exposure and use single-refit
neural predictions.

### Prediction-bank reassessment

The earlier bank contained 43 audited prediction columns, including
derived summaries and controls, with 19 used in its exploratory stack.
The multiscale runs add ten complete fitted configurations. The compact
reassessment uses six of their columns and three existing reference or
control columns. All ten new configurations passed exact OOF and test
ID, registry, checksum and per-fold aggregation checks. Partial screens,
weak GLMs, and log-only recoveries stay outside the compact stack.

| Aligned comparison | Mean ROC-AUC | Pooled ROC-AUC | Mean AP |
| --- | ---: | ---: | ---: |
| Frozen 80:20 blend and low-risk rule | 0.950764 | 0.950738 | 0.530772 |
| Seven-leaf replacement, probability | 0.950908 | 0.950870 | 0.531575 |
| Seven-leaf replacement, logit | 0.950871 | 0.950831 | 0.531514 |
| Seven-leaf replacement, rank | 0.950848 | 0.950847 | 0.531402 |
| Ungrouped L2 rank stack | 0.950926 | 0.950862 | 0.532300 |
| Family rank stack, best mean across fixed penalties | 0.950972 | 0.950894 | 0.532405 |
| Rank stack over family means | 0.950971 | 0.950902 | 0.532399 |
| Fixed rank pair | 0.951017 | 0.951017 | 0.532196 |
| Exploratory 65:35 combination of rank pair and family stack | 0.951060 | 0.951060 | 0.532522 |

Compared with its historical GLM copy, the standalone multiscale
GLM improved mean AUC by +0.002038 with a paired 95% interval
[+0.001624, +0.002513]. The best standalone correction,
depth-three CatBoost, improved the older standalone offset by
+0.001408 [+0.001059, +0.001810].

The seven-leaf probability blend improved all five folds by
0.000193, 0.000081, 0.000142, 0.000225 and 0.000079 AUC. The
paired 95% interval against replacing the same 20% weight with the
older offset was [+0.000060, +0.000242]. The logit sensitivity
comparison also improved, by +0.000139. CatBoost and four-leaf
LightGBM passed the aligned replacement gates as well. The other
three replacements had intervals spanning zero.

The fixed rank pair gives 80% weight to the frozen blend and 10%
each to the four- and seven-leaf corrections. The forward
procedure admitted that pair and rejected further additions.
Its paired 95% gain interval was [+0.000188, +0.000319] against
retaining the incumbent at the same weights. The combined stack
used the family model at C = 0.1. The group model's mean AUC changed
by less than 0.000004 across C = 0.025 to 5. Family averages gave
similar results. These controls suggest that base quality mattered
more than adjusting group regularization. The new base rankings are
highly correlated with RealMLP, at about 0.976 to 0.979.

The fitted meta-fold scores and forward selection use extensively
explored aligned folds with overlapping base fits. Their intervals
condition on the existing predictions. The seven-leaf replacement
has a format-validated exploratory CSV. The historical candidate
and its reproduction recipe remain preserved.

### Fixed rank pair on historical reserves

The rank pair's 80:10:10 weights and three inputs were fixed from the
aligned comparison before replay. Both LightGBM corrections share a
multiscale GLM refit inside each reserve's fitting partition. The exact
archived RealMLP and older offset provide the incumbent score.

| Historical reserve | Incumbent ROC-AUC / AP | Fixed rank pair ROC-AUC / AP |
| --- | ---: | ---: |
| Audit | 0.949301 / 0.522700 | 0.949576 / 0.523724 |
| Original holdout | 0.949233 / 0.538004 | 0.949575 / 0.539255 |

The paired mean AUC gain was +0.000308, with a 95% interval of
**[+0.000159, +0.000437]**. The unchanged weights improved both
metrics on both historical reserves and passed the gate. The aligned
result remains **0.002282** short of the 0.953299 research target.
The reserve partitions have prior exposure and the readout uses a
single-refit protocol. All four test probability inputs used to build
the candidate come from the averaged aligned five-fold predictions.
The rank transform is applied once to each component over all test
rows. The resulting CSV is kept separately from earlier candidates.

### Recovered GPU experiment records

Saved Kaggle notebook outputs contain five fold records per configuration
with row counts, durations, metrics and prediction checksum strings.
The means below were recomputed from those records. Pooled scores are
logged values. The prediction archives could not be recovered, which
prevents independent scoring on labels and admission to the prediction
bank.

| Recovered configuration | Mean ROC-AUC | Logged pooled ROC-AUC | Mean AP |
| --- | ---: | ---: | ---: |
| Frequency and precision | 0.9504285 | 0.950360 | 0.530037 |
| Frequency only | 0.950428 | 0.950356 | 0.529834 |
| PBLD frequency scale 0.50 | 0.950389 | 0.950319 | 0.529246 |
| PBLD output width 12 | 0.950363 | 0.950280 | 0.529282 |
| Precision only | 0.950342 | 0.950267 | 0.529372 |
| Independent seed 43 | 0.950330 | 0.950278 | 0.528970 |
| Learning rate 0.085 | 0.950299 | 0.950228 | 0.528836 |
| Learning rate 0.060 | 0.950261 | 0.950179 | 0.529231 |
| TabM raw | 0.942666 | 0.941265 | 0.491887 |

The original RealMLP measured 0.950374 mean AUC on the aligned folds.
The gain in the frequency runs is small. Frequency and precision and the
independent seed remain the highest-priority recovery targets because the
former improved logged AP and the latter enables a clean diversity test.

### Neural feasibility

The original small transformer pilot was sensitive to the numerical
representation. With the improved scaling and training recipe, the
controlled CPU comparison used 6,000 fitting and 4,000 scoring rows
with 67 frauds. The quantile representation remained weaker. Inductive
pretraining reduced both reconstruction losses, but neither pretraining
protocol improved both classification metrics over the numeric skip
control.

| CPU transformer | ROC-AUC | AP |
| --- | ---: | ---: |
| Supervised, scalar | 0.918334 | 0.369773 |
| Supervised, scalar and skip | 0.917977 | 0.385902 |
| Inductive reconstruction, scalar and skip | 0.915939 | 0.366183 |
| Transductive reconstruction, scalar and skip | 0.920102 | 0.330661 |
| Supervised, quantile embedding | 0.892657 | 0.221597 |

On 4,000 rows, compact GPT serialization averaged 58.73 tokens and
maxed at 61. Plain, structured and digit representations averaged
62.86, 163.63 and 172.62 tokens. None exceeded the 384-token limit.
The revised model uses an effective batch size of 96 at its default
settings and averages gradients over the actual accumulated batch.
An end-to-end CPU smoke fit verified optimization and inference with
the generic checkpoint. Competition-scale GPU performance is pending.

[Statistical models](../02_statistical_models.ipynb) · [Neural networks](../03_neural_networks.ipynb)

## 19. Local neural experiments and target-encoded models

### Masked and language-model protocols

The masked transformer gives each field a feature identity and uses a classification token with mean pooling and a numerical skip. Continuous values use fitting-only robust scales, an inverse hyperbolic sine transform, and optional low-scale quantile embeddings. Inductive pretraining reconstructs fitting rows only. The transductive protocol reconstructs unlabeled scoring and test features as well. Fitted feature transformations remain outer-fold local. The feasibility screen used 36,000 fitting and 6,000 validation rows.

DistilGPT2 serializes ordered fields with deterministic, fitting-only category codes while retaining numerical precision. The classifier pools the last nonpadding token and rejects inputs above the configured sequence limit. Frozen-backbone, last-two-block, and full fine-tuning were considered. The feasibility comparison used 20,000 fitting rows and the same 6,000 validation IDs as the masked experiment. The generic pretrained checkpoint is identified by its immutable revision and a verified weights hash. [DistilGPT2 checkpoint and license](https://huggingface.co/distilbert/distilgpt2/tree/2290a62682d06624634c1f46a6ad5be0f47f38aa)

### Verified complete neural runs

The four complete RTX 3060 Laptop runs were rescored against the
competition labels. All 20 fold checkpoints passed checksum, ordered ID,
configuration fingerprint and fold checks. The OOF arrays matched the
fold checkpoints, and each test array matched its five-fold mean.
Four pilot archives stayed outside the aligned comparison.

| Model | Mean ROC-AUC | Pooled ROC-AUC | Mean AP |
| --- | ---: | ---: | ---: |
| Inductive transformer | 0.943774 | 0.943344 | 0.497106 |
| Transductive transformer | 0.943543 | 0.942894 | 0.497277 |
| Supervised transformer | 0.943486 | 0.943471 | 0.495111 |
| DistilGPT2 | 0.933325 | 0.931177 | 0.455413 |

The fixed rank pair found 4,671 frauds within 7,000 alerts. The standalone
inductive transformer found 290 additional frauds within the same budget
and displaced 517 incumbent detections. DistilGPT2 had the lowest OOF
Spearman correlation with the incumbent (0.826585) and the largest
standalone detection loss at this budget (596 fewer frauds).

All 60 blends lost mean AUC, pooled AUC and mean AP. The closest,
a 1% inductive-transformer rank blend, reached 0.951010741 mean AUC and
improved two folds. No blend reached the paired-bootstrap gate. The
best top-1% alert change was six additional net frauds from a 2.5%
supervised-transformer logit blend, which gained 19 and displaced 13.
The fixed rank pair remains selected.

The inductive gain over supervised fitting is +0.000287 mean AUC.
It is still 0.005626 short of the published 0.949400 methodological
reference. Capacity, token representation and training duration may
contribute to the gap. Decreasing fitting loss at epoch eight leaves
the validation optimum unknown. The transductive protocol reports
its use of unlabeled scoring inputs separately.

### Measured target-encoded CPU screen

A fixed subset of the aligned first fold used 6,000 fitting and 4,000
scoring rows, including 67 scoring frauds. A stratified split inside
the fitting rows selected training duration by AUC. The selected
duration was then refit from scratch before scoring.

| Variant | ROC-AUC | AP | Selected epochs |
| --- | ---: | ---: | ---: |
| A. Scalar-skip supervised control | 0.916520 | 0.379761 | 4 |
| B. Quantile embeddings | 0.900938 | 0.318207 | 8 |
| C. Fused multiscale statistical features | 0.922519 | 0.333458 | 2 |
| D. Cross-fitted GLM logit as an input | 0.916633 | 0.365374 | 2 |
| E. Fixed GLM margin plus neural correction | **0.933141** | **0.413600** | 5 |
| F. Multiscale features and GLM conditioning with an offset | 0.930500 | 0.406963 | 2 |
| G. Multiscale residual MLP | 0.914505 | 0.355268 | 1 |
| Fitting-only GLM without neural correction | 0.932291 | 0.409109 | — |

The strongest neural screen improved over the GLM by +0.000850 AUC
and +0.004490 AP. Almost all of the gain over the raw transformer was
already present in the GLM. The 67 frauds make these comparisons
sensitive to a small number of transactions. Full aligned results
are needed for admission.

The GLM margins used for neural fitting are cross-fitted and their
supervised inputs are constructed in an additional inner split. The
raw transformer representation fuses with the statistical branch
after pooling. The additive heads start at zero and add one learned
correction to the unchanged GLM margin. Raw-feature pretraining
receives only numerical, bucket and category tensors. Reconstruction
and classification losses are recorded independently. The larger
architecture presets and pretraining remain pending at competition scale.

### Hierarchical CPU follow-up

The new design shrinks eight selected fine-key rates toward coarser
priors estimated from the remaining observations in their parent cells.
Its columns express the log-odds contrast against that parent.
All rates come from fitting-only counts.

| Configuration | Mean ROC-AUC | Pooled ROC-AUC | Mean AP |
| --- | ---: | ---: | ---: |
| Previous multiscale GLM | 0.950307 | 0.950140 | 0.529029 |
| Multiscale GLM with hierarchical contrasts | 0.950299 | 0.950155 | 0.528946 |
| Hierarchical GLM with five-leaf LightGBM correction | 0.950178 | 0.949492 | 0.529292 |
| Previous best standalone CatBoost offset | 0.950502 | 0.950521 | 0.531332 |

The hierarchical GLM and its correction used approximately 157 and
491 seconds of fold fitting and scoring, respectively. Neither improved
on the strongest existing recipe in mean AUC. The multiscale GLM remains
the primary margin for the neural follow-up. A full corrected tree
margin inside the neural model would require an additional exclusion
layer and has yet to demonstrate incremental value.

### Compact causal language model feasibility

On the same CPU screen, compact BPE averaged 58.73 tokens per row.
Adding explicit field IDs in BPE increased this to 106.73, structured
text required 163.63, and the reversible decimal-token format required
84.04. A two-layer randomly initialized causal classifier reached
0.771243 AUC with compact BPE and 0.677801 with decimal tokens. Decimal
tokens gave higher AP, 0.140380 versus 0.078848. The different vocabulary
sizes changed the parameter counts, and the scores leave both small
models below the tabular controls. The reported four-hour DistilGPT2
run warrants aligned complementarity evaluation before another full fit.

[Neural networks](../03_neural_networks.ipynb) · [Advanced experiments](../04_advanced_experiments.ipynb)

## 20. Target-encoded neural integration and anomaly detection

### Aligned target-encoded predictions

Four five-fold RTX 3060 exports passed manifest, configuration,
checkpoint, ordered ID and aggregation verification. Each export contains
699,960 indexed OOF scores and 299,984 test scores. Cumulative metrics
matched the independently rescored folds, and all fits recorded batch
size 512.

| Model | Mean ROC-AUC | Pooled ROC-AUC | Mean AP |
| --- | ---: | ---: | ---: |
| Fixed rank-pair incumbent | 0.951017 | 0.951017 | 0.532196 |
| C. Multiscale | 0.949258 | 0.948808 | 0.524221 |
| D. GLM input | 0.950239 | 0.948683 | 0.528077 |
| E. Neural GLM offset | 0.950350 | 0.950102 | 0.529259 |
| F. GLM conditioning | 0.950238 | 0.949994 | 0.528824 |
| Reconstructed matching GLM | 0.950307 | 0.950140 | 0.529029 |

E improved the exact matching GLM by +0.000043 mean AUC across four
folds and +0.000230 AP. The paired mean-AUC interval
[−0.000004, +0.000087] includes zero. F lowered mean AUC by 0.000068
and mean AP by 0.000204. Percentile normalization within each fold
raised D's pooled AUC from 0.948683 to 0.950239 while preserving
within-fold AUC and AP. It changes cross-fold ranking and provides
no evidence of probability calibration.

D had the lowest OOF rank correlation with the incumbent (0.967314).
E and F had Spearman correlations of 0.998567 on OOF and 0.999449
on test. At 7,000 alerts, the incumbent detected 4,671 frauds. C
gained 225 and displaced 290. D gained 190 and displaced 224. E
gained 167 and displaced 202. F gained 185 and displaced 226.

The four models produced 60 single-neural trials in probability,
rank and logit space, with 21 passing the aligned copy-control and
bootstrap gate. The strongest was **85% incumbent and 15% E in logit
space**, scoring 0.951078 mean AUC, 0.951049 pooled AUC and 0.532470
mean AP. It improved four folds with a paired gain interval of
[+0.000004, +0.000102]. The best equal-share joint addition used
90% incumbent, 5% E and 5% F in logit space and reached 0.951068.
None of the 12 direct rank replacements of the existing tree share
matched the incumbent. The D/E/F meta-stack reached 0.950993.

These are selected results from previously examined OOF labels.
The E recipe needs a fixed-weight reserve replay before selection.
The 0.951017 incumbent and all candidate checksums remain preserved.
The validated rank-pair gap to the 0.953299 target remains 0.002282.

### Initial anomaly-detection screen

The supervised and standalone comparisons used the same 24,000 fitting
and 7,500 scoring rows, with 125 scored frauds. The compact autoencoder
uses Huber reconstruction for robustly scaled numerical features,
binary cross-entropy for flags, and categorical cross-entropy normalized
by vocabulary size. The overall error gives equal weight to the three
groups. Fitting-only early selection and a held-out legitimate
calibration subset keep the reference distributions separate from
training and scoring. The all-row control samples the same number
of fitting rows as the legitimate-only control.

| Standalone score | ROC-AUC | AP | Frauds in 75 alerts |
| --- | ---: | ---: | ---: |
| Legitimate-only reconstruction | 0.750358 | 0.085851 | 11 |
| Equal-budget all-row reconstruction | 0.793783 | 0.118680 | 17 |
| Legitimate-only denoising | 0.760220 | 0.086510 | 12 |
| PCA reconstruction | 0.756891 | 0.093800 | 15 |
| Isolation Forest | 0.828491 | 0.137141 | 17 |
| Marginal rarity | 0.808725 | 0.126377 | 21 |
| Incumbent on these scoring IDs | — | — | 54 |

The all-row decoder outperformed the legitimate-only decoder on this
subset. The reconstruction scores also flagged legitimate rarity.
Of the 64 legitimate cases in the legitimate-only autoencoder's top
75, 53 were in the top decile of marginal rarity among legitimate rows.
The legitimate-only error's median percentile was 0.865 among frauds
and 0.635 among frauds outside the incumbent's top 75. The numerical
and categorical error groups and individual features were rescored
independently. The largest individual feature AP came from
`cvv_retry_count` reconstruction error at 0.129317.

### Incremental supervised and latent results

Every supervised fitting row receives reconstruction features from an
inner-fold autoencoder that excluded it. Scoring features come from an
outer-fitting-only model. The inputs include group and feature errors,
tail errors, legitimate-reference percentiles and a latent-distance
percentile. They contain no target-encoded inputs to the autoencoder.

| Matched supervised pair | Control AUC / AP | With errors AUC / AP |
| --- | ---: | ---: |
| Raw LightGBM | 0.925633 / 0.379358 | 0.922748 / 0.381025 |
| Multiscale GLM | 0.934425 / 0.487781 | 0.934882 / 0.475645 |
| GLM-offset boosting | 0.925706 / 0.444738 | 0.928194 / 0.426310 |
| Residual MLP | 0.920923 / 0.401360 | 0.903333 / 0.390131 |

The offset's +0.002488 AUC change had a paired interval of
[−0.007185, +0.011772] and a −0.018427 AP change. A smaller
14,000-fit/5,000-score development subset also produced a positive
offset AUC change and a negative AP change. Both subsets use the first
outer fold and can overlap.

The latent comparison uses a single encoder trained in a separate
fitting subset from the classifier. The raw control reached
0.924677 AUC / 0.463441 AP. Latents alone gave 0.794322 / 0.113542.
Raw plus latents gave 0.925065 / 0.459545, and raw plus reconstruction
errors gave 0.923117 / 0.435264. No measured pair increased both AUC
and AP on the larger screen. These screens offer limited support for
a variational autoencoder or a full five-fold anomaly run.

[Advanced experiments](../04_advanced_experiments.ipynb)

## 21. Final optimization

### Competition evidence

The final private leaderboard recorded **0.950190** for first place. A
verifiable write-up for the winner was unavailable in the competition material
reviewed. The second-place write-up reported **0.953299** local AUC for its
primary stack, alongside **0.953740 public** and **0.950030 private**. That
stack combined own and shared predictions. A follow-up added three public
columns, improving private AUC to **0.950060**. The write-up reports the same
stratified five-fold split with seed 42 and original row order. The prediction
banks and evaluation procedures differ. [Official leaderboard](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard) ·
[Second-place solution](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/2nd-place-solution)

| Source | Relevant method | Independent adaptation |
| --- | --- | --- |
| [Fourth place](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/763785) | Wide own-model rank-logit stack, target-first transformers, and residual categorical interactions | Shrunk pairwise GLM residuals after removing corresponding marginal effects, evaluated at bounded weights |
| [Sixth place](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/763863) | Long transformer training with a target-anywhere objective and a wide prediction bank | The prior compact language-model trial used a different capacity and training budget. A full retrain would require GPU resources. |
| [Seventh place](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/763685) | Logistic stacking on rank logits across own and shared models | A small penalized rank-logit diagnostic on our own aligned predictions |
| [Tenth place](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/763673) | Fit the meta-model only on higher-risk rows | Compared all rows with a fixed 60th-percentile fitting gate |
| [Wide LM analysis](https://www.kaggle.com/code/evgendvorkin/s6e11-deep-eda-wide-lm-stack-oof-0-952766) | Contextual encodings, additive residual boosting, and zero-observed-fraud regions | Fit context-specific shrinkage, a shallow CatBoost correction, and three fitting-only low-risk rules |

Some notebook scores near **0.958** came from large chains of public
predictions. All local predictions used for the final candidate come from
independently fitted models trained on the verified competition files.
[Public rank-chain example](https://www.kaggle.com/code/areebbb/s6e11-fraud-by-a-hair-pairwise-ranks-0-95801) ·
[96th-place postmortem on cross-fold leakage and selection](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/764817)

### Aligned development comparison

| Model or diagnostic | Mean ROC-AUC | Pooled ROC-AUC | Mean AP |
| --- | ---: | ---: | ---: |
| Fixed rank pair | 0.951017 | 0.951017 | 0.532196 |
| Fixed rank pair + 15% neural GLM offset in logit space | 0.951078 | 0.951049 | 0.532470 |
| Contextual GLM | 0.950565 | 0.950401 | 0.531394 |
| Contextual GLM + shallow CatBoost offset | 0.950601 | 0.950598 | 0.531564 |
| **Final local ensemble** | **0.951206** | **0.951206** | **0.533667** |

The contextual GLM adds 18 sets of parent and child encodings, including
merchant risk with authentication and velocity with warning indicators. Each
fine-grained estimate shrinks toward the matching parent estimate. The model
sees its log odds, its contrast with the parent, and the support count. The
CatBoost correction trains on honest inner-fold margins. The Wide LM author
reported **0.950629** OOF AUC for an independently trained GLM with a boosting
offset, alongside **0.952766** OOF AUC for a larger stack that used shared
predictions. [Wide LM results](https://www.kaggle.com/code/evgendvorkin/s6e11-deep-eda-wide-lm-stack-oof-0-952766)

Pairwise residual corrections and compact rank-logit stackers were evaluated
as diagnostics.
The all-row and high-risk stackers achieved **0.951071** and **0.951102**
mean ROC-AUC, respectively. The best bounded pairwise residual correction
reached **0.951093**. The previously fitted bank reached **0.951139** with a
20% rank addition from a four-leaf LightGBM offset and low-risk demotion.
Adding the new contextual CatBoost score in logit space reached **0.951176**
before demotion. The base-model training sets overlap across folds.

### Frozen recipe and sensitivity

The historical rank pair assigns 80% to the RealMLP and additive model
pipeline, with 10% each to two multiscale boosted offsets. The final
ensemble first logit-blends this pair with 15% neural GLM offset. It then
combines 75% of that score and 25% of the contextual CatBoost correction in
logit space. Test scores are blended after averaging each model's five fold
predictions. The historical rank pair computes test percentiles across the
complete test file.

Each outer fitting set learns a minimum observed fraud risk, a low-risk and
low-velocity rectangle, and a minimum risk among clean low-velocity frauds
with sufficient support. Across the 699,960 held-out predictions, these
regions covered 37,992 transactions with zero observed frauds. Test demotion
requires agreement from all five rules and preserves score order within both
regions. These findings describe the synthetic data's observed support.

The frozen recipe improved all five folds against the provisional logit blend.
Its paired 95% resampling interval for the mean AUC gain was **[+0.000049,
+0.000198]**. Selection based on four existing folds chose the same recipe
each time. This replay measures sensitivity on shared base-model fits. The
resampling interval conditions on the fitted models and the fixed recipe.
Repeated development selection adds uncertainty beyond that interval. The
selected candidate is **0.002093** below the research target.
[Final ensemble notebook](../05_final_ensemble.ipynb) · [Reproduction](#24-reproduction)

## 22. Minority-class diffusion augmentation

This experiment tests whether synthetic fraud improves classification on the
competition's 699,960 labeled transactions. Fraud prevalence is 1.67%.
All comparisons use the existing five stratified outer folds. The target is
improvement on real held-out transactions over matched fitting controls and
the frozen ensemble.

### Methods

TabDDPM combines Gaussian and multinomial diffusion for mixed tables. TabSyn
first learns a mixed-type latent representation with a variational autoencoder.
TabDiff uses feature-dependent continuous-time diffusion and a transformer.
CoDi conditions separate numerical and categorical processes on each other.
Published minority-oversampling work motivates testing generation against
class weighting and conventional oversampling. We implemented two compact
CPU models and used the cited work as methodological reference.
[TabDDPM](https://proceedings.mlr.press/v202/kotelnikov23a.html) ·
[TabSyn](https://arxiv.org/abs/2310.09656) ·
[TabDiff](https://arxiv.org/abs/2410.20626) ·
[CoDi](https://proceedings.mlr.press/v202/lee23i.html) ·
[Diffusion oversampling](https://doi.org/10.2139/ssrn.4673719)

| Method | Numerical process | Categorical and boolean process | Fitting data |
| --- | --- | --- | --- |
| Fraud-only | Gaussian denoising with an empirical normal-score transform | Uniform multinomial corruption and posterior sampling | Fitting-partition frauds |
| Class-conditional | Gaussian denoising with an empirical normal-score transform | Absorbing-mask corruption and iterative unmasking | Fitting-partition frauds and a fixed sample of up to 45,000 legitimate rows |

Both denoisers are 128-wide residual MLPs with timestep and class embeddings,
trained with AdamW, batches of 384, and a 64-step cosine schedule. The fold
seed is 642 plus the zero-based fold index. The shorter fit uses 550
updates, the longer fit uses 1,100, and the sampler uses 24 reverse updates.
Conditional training balances the two classes within its batches and generates
only with the fraud condition. Estimated numerical values are mapped to
observed fraud values, preserving integer and decimal support. Discrete
values and selected pairwise domains are checked against the generator's
fitting data. Row IDs are excluded. Domain checks establish empirical
consistency on those fields.

#### Isolation and controls

Each outer fold uses a separate generator. One sixth of its fitting frauds
are reserved for quality auditing and excluded from generator training. The
supervised models use all original fitting rows and any permitted synthetic
rows. Validation and inference use original rows. Synthetic scenarios use
25%, 50%, 100%, 200%, and 400% of the original fitting fraud count, with lower
weights tested at 100% and 25%. A 25% pool with weight 0.35 adds the same
positive mass as weighting the real positives by 1.0875.

The controls use unaugmented data, class weighting, random minority
duplication, mixed-neighbor interpolation, and an authentication-stratified
Gaussian copula. Mixed-neighbor interpolation uses continuous interpolation
and the selected donor's observed joint discrete tuple.
[SMOTENC methodology](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html)

LightGBM, CatBoost, multiscale GLM, and a shallow GLM correction use matched
classifier settings within each family. Multiscale target tables and scaling
use the original fitting rows. The synthetic training rows are assigned to
inner folds for transformation with comparable real-only support. The shallow
correction uses nested, cross-fitted GLM margins for the original fitting rows.
Probability candidates use intercept correction for the effective positive
weight. This prior adjustment does not establish probability calibration under
changes in the generated class-conditional distribution.

### Synthetic quality

These measurements use real frauds held out within outer fold 0's fitting
partition. Discriminator AUC measures separability between held-out real fraud
and generated fraud, using up to 3,000 generated rows. Near-neighbor frequency uses the 1st percentile of the
held-out real-to-fitting distance distribution as its cutoff. Rare-pair
coverage counts discrete combinations that appeared at least twice and in
at most 1% of the audit frauds. No outer-validation rows enter these checks.

| Generator | Discriminator AUC | Scaled Wasserstein distance | Discrete total variation | Correlation error | Rare-pair coverage | Near-copy fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed-neighbor interpolation | 0.578 | 0.070 | 0.021 | 0.021 | 99.3% | 99.8% |
| Authentication-stratified copula | 0.738 | 0.033 | 0.021 | 0.020 | 99.1% | 13.1% |
| Fraud-only diffusion | 0.805 | 0.364 | 0.058 | 0.065 | 98.2% | 1.1% |
| Conditional diffusion | 0.756 | 0.281 | 0.033 | 0.074 | 99.7% | 0.5% |
| Longer fraud-only diffusion | 0.708 | 0.156 | 0.049 | 0.074 | 97.6% | 1.8% |
| Longer conditional diffusion | 0.705 | 0.152 | 0.026 | 0.123 | 99.3% | 1.3% |
| Distance-filtered conditional diffusion | 0.735 | 0.244 | 0.033 | 0.068 | 98.7% | 0.0% |
| Conditional diffusion with asinh transform | 0.843 | 0.248 | 0.031 | 0.068 | 99.2% | 0.6% |

There were no exact diffusion matches to the fitting rows or repeated full
rows in the checked diffusion pools. Mixed-neighbor interpolation reproduced
approximately 0.10% of fitting rows exactly. Empirical discrete constraints
rejected 0.15–0.75% of generated diffusion draws. All retained continuous
values use observed numerical support. Longer conditional training improved the
marginals and discriminator AUC while increasing numerical correlation error.
Across six fractional fields, mean total variation of integer, cent and
sub-cent proportions ranged from 0.0034 to 0.0080 for the diffusion variants.
The initial conditional generator shifted velocity precision proportions by
0.0261, which shows that staying on the observed grid can still change its use.
Distance filtering reduced near copies without improving held-out LightGBM
ROC-AUC. The full audit receipts also record per-field distances, conditional
means by authentication method, and the ratio of real and generated neighbor
distances.

Across all five fitting audits, the longer fraud-only and conditional
generators had mean discriminator AUCs of **0.735** and **0.718**, respectively.
Their near-copy rates averaged **1.04%** and **0.80%**, and rare-pair coverage
averaged **96.5%** and **99.0%**. Neither matched a full fitting row exactly.

### Fold 0 screening

| Added fraud | Fraud-only ROC-AUC | Conditional ROC-AUC | Fraud-only AP | Conditional AP |
| --- | ---: | ---: | ---: | ---: |
| 25% | 0.943123 | 0.943167 | 0.479726 | 0.482392 |
| 50% | 0.941508 | 0.942351 | 0.475893 | 0.476740 |
| 100% | 0.939460 | 0.939930 | 0.466572 | 0.469869 |
| 200% | 0.936895 | 0.937798 | 0.455750 | 0.460284 |
| 400% | 0.933477 | 0.934780 | 0.434670 | 0.444676 |
| 100% with weight 0.35 | 0.942043 | 0.943266 | 0.481926 | 0.482543 |

Unaugmented LightGBM scored **0.943942** ROC-AUC and **0.484430** AP. At the
100% control level, weighting scored **0.943919 / 0.486738**, random repeats
**0.943691 / 0.485171**, mixed-neighbor interpolation **0.942938 / 0.483428**,
and the copula **0.942133 / 0.483859**.

| Refinement at 25%, weight 0.35 | ROC-AUC | AP |
| --- | ---: | ---: |
| Longer fraud-only | 0.944260 | 0.486900 |
| Longer conditional | 0.944023 | 0.485828 |
| Conditional with distance filtering | 0.943811 | 0.485206 |
| Conditional with asinh | 0.943882 | 0.486426 |

The unweighted dose-response and the separability audit point to distribution
mismatch as a plausible contributor. The modest refined gains supported
five-fold scoring with matched controls and existing statistical feature
engineering. Latent diffusion and cross-fitted difficult-fraud targeting were
left out of this bounded CPU study.

The 128-wide fraud-only generator's verified checkpoint was sampled with 12,
24, and 40 steps. LightGBM ROC-AUC was **0.943930**, **0.944260**, and
**0.943921**, respectively. The 96-wide variant with 1,100 updates and 24
reverse steps scored **0.944130** ROC-AUC and **0.486917** AP. The 128-wide
24-step setting retained the highest screening AUC.

### Aligned results

| Classifier | Training treatment | Mean ROC-AUC | Pooled ROC-AUC | Mean AP | Δ mean AUC vs unaugmented |
| --- | --- | ---: | ---: | ---: | ---: |
| LightGBM | Unaugmented | 0.945918 | 0.945869 | 0.498206 | +0.000000 |
| LightGBM | Class weighting (2× positive weight) | 0.946111 | 0.946060 | 0.499961 | +0.000192 |
| LightGBM | Class weighting (1.0875× positive weight) | 0.946027 | 0.945967 | 0.499136 | +0.000108 |
| LightGBM | Random repeats (25%, weight 0.35) | 0.945944 | 0.945892 | 0.499598 | +0.000026 |
| LightGBM | Longer conditional diffusion (25%, weight 0.35) | 0.945845 | 0.945785 | 0.499647 | -0.000074 |
| LightGBM | Longer fraud-only diffusion (25%, weight 0.35) | 0.945720 | 0.945670 | 0.498758 | -0.000198 |
| CatBoost | Unaugmented | 0.945477 | 0.945435 | 0.508100 | +0.000000 |
| CatBoost | Longer conditional diffusion (25%, weight 0.35) | 0.945541 | 0.945494 | 0.508659 | +0.000064 |
| Multiscale GLM | Unaugmented | 0.950307 | 0.950140 | 0.529029 | +0.000000 |
| Multiscale GLM | Class weighting (1.0875× positive weight) | 0.950310 | 0.950155 | 0.529055 | +0.000004 |
| Multiscale GLM | Mixed-neighbor interpolation (25%, weight 0.35) | 0.950131 | 0.949935 | 0.528392 | -0.000176 |
| Multiscale GLM | Conditional diffusion (25%, weight 0.35) | 0.950117 | 0.949894 | 0.527532 | -0.000189 |
| Multiscale GLM + shallow offset | Unaugmented | 0.950407 | 0.950212 | 0.530996 | +0.000000 |
| Multiscale GLM + shallow offset | Class weighting (1.0875× positive weight) | 0.950347 | 0.950151 | 0.530878 | -0.000060 |
| Multiscale GLM + shallow offset | Longer fraud-only diffusion (25%, weight 0.35) | 0.950289 | 0.950104 | 0.531090 | -0.000118 |

#### Ensemble comparison

The review screened 158 recipes, including probability, rank, and
logit additions, pairs of augmented models, risk-band blends, and replacement
of the contextual component. The incumbent retains its frozen baseline
configuration during these comparisons. Its exported scores are a ranking,
so blends containing probabilities do not represent calibrated probabilities.

| Best recipe within method | Mean ROC-AUC | Pooled ROC-AUC | Mean AP | Δ mean AUC |
| --- | ---: | ---: | ---: | ---: |
| Frozen incumbent | 0.951206 | 0.951206 | 0.533667 | — |
| Probability (2.5%) with Multiscale GLM + shallow offset Longer fraud-only diffusion (25%, weight 0.35) | 0.951202 | 0.951202 | 0.533547 | -0.000004 |
| Rank (2.5%) with LightGBM Class weighting (1.0875× positive weight) | 0.951206 | 0.951206 | 0.533545 | +0.000001 |
| Logit (2.5%) with LightGBM Class weighting (2× positive weight) | 0.951208 | 0.951207 | 0.533559 | +0.000003 |
| Contextual component replacement (25.0%) with Multiscale GLM + shallow offset Class weighting (1.0875× positive weight) | 0.951098 | 0.951098 | 0.532917 | -0.000108 |
| Within risk bands (15.0%) with LightGBM Class weighting (1.0875× positive weight) | 0.951147 | 0.951147 | 0.532708 | -0.000058 |

The highest screened recipe used a 2.5% logit contribution from LightGBM
trained with double fraud weight. It improved three of five folds against
the incumbent, with a paired 95% AUC-gain interval of
**[-0.000012, +0.000018]**. Its mean AUC gain over the matched unaugmented
blend was **+0.000003**. Its mean AP fell by **0.000107** versus the incumbent.
Promotion required mean AUC gain of at least 0.000010, four improving folds,
no mean AP loss, positive paired intervals versus both incumbent and unaugmented
copy, and improvement over the available weight-matched control.

The best diffusion blend used a 2.5% logit contribution from LightGBM with
longer conditional diffusion. It reached **0.951205 mean ROC-AUC**,
**0.951203 pooled ROC-AUC**, and **0.533591 mean AP**. Its paired 95% AUC-gain
interval was **[-0.000015, +0.000013]**. The matched unaugmented blend also
had slightly better mean ROC-AUC.

| Outer fold | Incumbent ROC-AUC | Highest-screened ROC-AUC | ROC-AUC gain | Incumbent AP | Highest-screened AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.950472 | 0.950437 | -0.000035 | 0.522030 | 0.521920 |
| 1 | 0.951849 | 0.951883 | +0.000035 | 0.536870 | 0.536785 |
| 2 | 0.956214 | 0.956207 | -0.000007 | 0.555076 | 0.554894 |
| 3 | 0.951406 | 0.951412 | +0.000006 | 0.537914 | 0.537808 |
| 4 | 0.946087 | 0.946102 | +0.000015 | 0.516443 | 0.516390 |

Selecting each recipe with one fold omitted yielded **0.951190**
mean AUC with a paired interval of **[-3.09 × 10⁻⁵, -3.08 × 10⁻⁷]**
for the gain. This is a sensitivity check on already fitted models and reused
OOF predictions. The ensemble search has no independent post-selection estimate.

#### Fraud detection overlap

The table compares the highest-screened blend against the incumbent at the same
investigation budget. Scores are ordered by within-fold percentiles. Ties use
original row order.

| Alert budget | Incumbent frauds | Challenged frauds | Additional | Missed | Net | Challenger precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1% | 682 | 682 | 3 | 3 | +0 | 97.43% |
| 0.5% | 2,988 | 2,987 | 15 | 16 | -1 | 85.34% |
| 1.0% | 4,665 | 4,661 | 16 | 20 | -4 | 66.59% |
| 2.0% | 6,468 | 6,466 | 10 | 12 | -2 | 46.19% |
| 5.0% | 8,514 | 8,516 | 11 | 9 | +2 | 24.33% |

At 1%, the best diffusion blend caught 22 frauds the incumbent missed and
missed 24 that the incumbent found. It therefore added two false positives
and two false negatives at that budget. Across 0.1%, 0.5%, 1%, 2%, and 5%
budgets, its net changes were 0, -4, -2, -2, and +5 frauds, respectively.

The frozen ensemble remains selected at **0.951206** mean ROC-AUC and
**0.533667** mean AP, **0.002093** below the research target in mean aligned
ROC-AUC.

## 23. Limitations

- Rare positives make rankings and especially small-group rates noisy.
- Synthetic generation may encode conditions that differ from operational
  fraud. The prediction-time provenance of history and risk features remains
  unverified. A deployment would need temporal or entity validation and a
  threshold study against operational costs.
- Selection CV and both reserved splits have prior exposure. Blend selection
  is generally non-nested, apart from the nested stacking experiment.
- RealMLP has verified matched CV, single-refit reserved, and five-fold
  results. The learning-rate and epoch trials have aligned five-fold
  evidence. Some other variants have only matched-CV evidence.
- Kaggle scores are reported for the original submitted models. The final
  local ensemble has no official post-deadline score. Performance on real
  traffic remains unknown.
- Final percentile scores support ranking. Calibration and treatment
  decisions require separate evidence.

## 24. Reproduction

### Data and dependencies

Use Python 3.12 and install the notebook dependencies with `python -m pip install -r requirements.txt`. Extract `train.csv`, `test.csv`, and `sample_submission.csv` from Kaggle into `data/raw/`. The feature schema, dataset checksums, and class distribution are recorded in the audit. The competition files derive from Credit Card Fraud Detection 2026 by Udit Jain. Kaggle supplies them subject to its competition data terms and CC BY 4.0. Preserve attribution if reusing the dataset and follow the competition's access terms. The original source has separate CC0 terms and was used for a transfer diagnostic only. [Data audit](data_audit.md#11-reproduction) · [Competition data and rules](https://www.kaggle.com/competitions/playground-series-s6e11/rules) · [Original dataset and license](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)

### Aligned prediction bank

Run the notebooks from the repository root. Notebook 02 builds the statistical components. Notebook 03 builds RealMLP and the neural offset. Notebook 04 covers separate experiments, and notebook 05 evaluates the frozen combination. The notebooks load tagged definitions from earlier notebooks without executing training or display cells.

The local prediction bank in `data/predictions/` contains these independently trained component pairs. Restore it from the historical artifacts or create a new bank with the training flags.

| Component | Basename | Refit |
| --- | --- | --- |
| Five-fold RealMLP | `realmlp` | 03, `TRAIN_REALMLP` |
| GLM with four-leaf LightGBM correction | `base_lightgbm` | 02, `TRAIN_STATISTICAL_COMPONENTS` |
| Standalone multiscale GLM | `multiscale_glm` | 02, `TRAIN_STATISTICAL_COMPONENTS` |
| Multiscale GLM with four-leaf LightGBM correction | `multiscale_lgb4` | 02, `TRAIN_STATISTICAL_COMPONENTS` |
| Multiscale GLM with seven-leaf LightGBM correction | `multiscale_lgb7` | 02, `TRAIN_STATISTICAL_COMPONENTS` |
| Neural GLM Offset | `neural_glm_offset` | 03, `TRAIN_NEURAL_OFFSET` |
| Contextual GLM with CatBoost correction | `contextual_catboost` | 02, `TRAIN_STATISTICAL_COMPONENTS` |

Each pair consists of a compressed NPZ with `ids`, `test_ids`, `folds`, `oof`, and `test`, and an adjacent JSON receipt with the NPZ and dataset hashes and the fold fingerprint. The standalone multiscale GLM is useful for comparison. The other six pairs are required for the frozen export. The OOF arrays preserve original training order and outer folds. Each test array is already averaged across fits in original test order. The repository excludes prediction archives, submitted CSVs, generated data, and model weights.

### Optional refits

- **Statistical fits.** Use the pinned CPU modeling dependencies. Enable `TRAIN_STATISTICAL_COMPONENTS` in notebook 02 to build the components from scratch. `TRAIN_CLASSICAL_BASELINES` separately enables the demonstration baselines. These switches write fresh files in `data/predictions/refit/`.
- **RealMLP.** Use a CUDA-enabled Python 3.12 environment and the same five outer folds. The verified runtime reported NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.9.1, PyTorch 2.11.0+cu130, Lightning 2.6.6, TorchMetrics 1.9.0, PyTabKit 1.8.0, and psutil 5.9.5. Enable only `TRAIN_REALMLP` in notebook 03. The recorded recipe uses 16 members per fold, 512/256/128 hidden widths, Adam, learning rate 0.073, batch size 288, and three epochs. The notebook keeps the original parameter dictionary, fold-local feature encoders, and two levels of probability averaging.
- **Neural GLM Offset.** In a separate CUDA environment, use the historical versions where available. The fit reported PyTorch 2.15.0 with CUDA 13.2, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.9.1, and LightGBM 4.7.0. Enable only `TRAIN_NEURAL_OFFSET` in notebook 03 and keep its selected batch size of 512. The base fitting margins are cross-fitted, so each training row's offset comes from a fit excluding that row. The neural correction learns around those margins.
- **Advanced experiments.** Notebook 04 displays recorded metrics by default. Its optional CPU and GPU screens start from the verified split and keep generated rows in memory. The language-model run also requires Transformers 4.57.6 and network access to the pinned generic checkpoint, or a verified local copy.

A fresh refit can differ due to device, numeric libraries, or training nondeterminism. Optional cells regenerate the fold predictions from scratch. Historical checkpoint archives remain available locally and are used for byte-exact replay through the bank. Compare refit metrics separately before replacing any artifact or treating it as historical evidence.

### Frozen export

Open notebook 05 with the historical bank and original CSVs in place. Run all cells for aligned evaluation. Set `EXPORT_CANDIDATE = True` and choose a new output path for the validated submission CSV. With the verified historical bank, the notebook reproduces `fraud_final_candidate.csv` byte-for-byte, with SHA-256 `0fb3ce2d0bd652de1ea797aeb6ae4c34fc32d043d6a6051292a5b044e7a1a609`. For a separate new fit, set `PREDICTIONS = REFIT`, choose a fresh CSV path, and disable `VERIFY_FROZEN_CHECKSUM` after reviewing the comparison. [Frozen ensemble notebook](../05_final_ensemble.ipynb)

### Fixed alert budgets

For a fixed budget, rank transactions by within-fold percentiles and break ties in original file order. Review the first `ceil(b × 699,960)` rows for a budget fraction of `b`. This yields a paired development comparison even when raw model scores use different scales.

| Budget | Rows investigated | RealMLP frauds | Final frauds | Final capture | Final precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.1% | 700 | 681 | 682 | 5.83% | 97.43% |
| 0.5% | 3,500 | 2,956 | 2,988 | 25.56% | 85.37% |
| 1% | 7,000 | 4,622 | 4,665 | 39.91% | 66.64% |
| 2% | 14,000 | 6,434 | 6,468 | 55.33% | 46.20% |
| 5% | 34,998 | 8,516 | 8,514 | 72.84% | 24.33% |

At 1%, the final model captured 184 frauds that RealMLP missed and displaced 141 of its detections. The contextual GLM with CatBoost alone captured 315 additional frauds and displaced 270. Its full-sample Spearman correlation with RealMLP's fold percentiles was 0.9763. The final ensemble was selected on ROC-AUC and AP across the ranking. The measured gains at particular budgets can differ. These estimates come from retrospective synthetic-data evaluation. [Alert-budget comparison](../05_final_ensemble.ipynb)

### Interpretation of the portfolio figures

Prediction-space PCA displays variation in model scores. Its two panels share coordinates and differ in color labels. To reproduce the classification operating point, sort all archived final OOF scores from highest to lowest, retain original row order for ties, and choose the first alert count that minimizes false positives plus false negatives. The minimum occurs at 4,913 alerts with 1,119 false positives and 7,895 false negatives. The boundary splits a score tie, so a scalar cutoff alone cannot reproduce those counts. The operating point was chosen retrospectively on the OOF labels. [Operating-point calculation](../05_final_ensemble.ipynb)

An earlier exploratory projection used original predictor values. Its first two principal components explained 9.56% and 6.83% of transformed predictor variance. On a shared 3,500-row reference sample, 10-neighbor trustworthiness was 0.681 for PCA and 0.852–0.863 for UMAP. The two UMAP seeds shared a mean 10-neighbor Jaccard similarity of 0.107. These values describe that separate feature-space exploration.

The risk-rank and fraud-capture figures show rankings over a range of cutoffs. The precision–recall panel uses pooled AP. The progression table and plot use the mean of five fold AP values. The blend coefficients describe two successive logit combinations before low-risk adjustment and do not estimate individual feature effects. [Portfolio figures](../README.md#evaluation-and-results)
