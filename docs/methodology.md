# Technical methodology

This guide follows the selected fraud-ranking model from the raw data to its
public result. The [modeling notebook](../notebooks/02_model_experiments.ipynb)
contains the executable experiments, and the [EDA notebook](../notebooks/01_eda.ipynb)
contains the full distribution analysis. The selected ensemble has four
classical models. Neural and external-data experiments are reported separately.

## 1. Problem definition

Supervised learning uses examples with known outcomes. Here each transaction has
24 predictors and a binary label, `is_fraud`. Of 699,960 labeled transactions,
11,689 are frauds. Predicting every transaction as legitimate would give **98.33%
accuracy** while catching zero frauds.

![The training set has 688,271 legitimate transactions and 11,689 frauds, or 1.67% fraud.](assets/class-balance.svg)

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

![Observed fraud rates increase with retries and merchant risk. The cell for two or more retries and the highest risk quartile has about 64% fraud.](assets/conditional-risk.svg)

The heatmap uses the full labeled competition file for descriptive EDA. Cells
with fewer than 200 rows are suppressed. Model risk tables have their own
fitting folds, grouping rules, and smoothing. The [dataset audit](../reports/data_audit.md)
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

![Illustrative sigmoid rises from near zero to near one, alongside an absolute-value L1 penalty and a smooth squared L2 penalty.](assets/logistic-and-penalties.svg)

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
with its frozen recipe. That blend is the inner stage of the current ensemble.

## 11. Neural tabular models

An MLP applies a sequence of learned linear maps and nonlinear activations.
The forward pass produces scores. Backpropagation computes the gradients
through layers, and an optimizer changes weights to reduce the loss. A
categorical embedding learns a short vector per level. Periodic numerical
embeddings create learned sinusoidal responses to a scalar, giving later
layers finer control of local and repeating patterns.

```mermaid
flowchart LR
    accTitle: Public RealMLP architecture
    accDescr: Numerical and categorical encoders feed 16 MLP members, whose probabilities are averaged.
    num["Numerical features"] --> emb["Robust preprocessing and periodic embeddings"]
    cat["Categorical features"] --> cats["One-hot encoding or learned embeddings"]
    emb --> layers["Hidden layers 512, 256, 128 with SiLU and dropout"]
    cats --> layers
    layers --> members["16 members per fitting fold"]
    members --> mean["Mean of member probabilities"]
```

The diagram shows the published RealMLP configuration. The exact notebook
revision uses PyTabKit 1.8.0 and reports PyTorch 2.8.0+cu126. It builds
four decimal fields, integer-bin copies of numerical predictors, three
quantile discretizations, interaction categories, and five-fold
cross-fitted encodings of two interactions and elapsed time. It fits five
outer estimators with seed 42 and averages their test probabilities.
The logged pooled OOF AUC is **0.95030**. Kaggle metadata separately
reports a historical notebook best of **0.95160**. [Pinned RealMLP reference](https://www.kaggle.com/code/yekenot/ps-s6-e11-realmlp-pytabkit?scriptVersionId=373501095)

| Aspect | Published configuration | Earlier local CPU experiment |
| --- | --- | --- |
| Members and fold fits | 16 independently initialized members vectorized per fit, five outer folds | One member, three matched folds |
| Internal fitting | Defaults `n_cv=1`, `n_repeats=1`, `n_refit=0`, explicit outer validation supplied | `n_cv=1`, `n_refit=1`, 15% inner validation |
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
the scored fold and changes the evaluation procedure. The faithful-size GPU
run remains pending. The measured CPU variants reached 0.930224 and 0.929462
matched CV AUC and are excluded from the selected ensemble.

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

The selected model uses clipped component probabilities (epsilon $10^{-6}$)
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
the complexity threshold. The selected pipeline uses the fixed formula above.

## 16. Experimental results

The logistic baseline reached **0.940388** original-holdout AUC. Original
LightGBM reached **0.944623**, and the tuned LightGBM–CatBoost blend reached
**0.945287**. Earlier ablations showed sensitivity to merchant risk,
velocity, and the scam flag. Those effects demonstrate that the features
are predictive in this dataset. The original LightGBM's public score was
0.945680, and the subsequent three-model logit blend reached 0.947940.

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
weight changes the logistic loss; preprocessing fits on the combined fitting
pool in each pooled variant. All fixed 20% rank additions to the selected
ensemble scored below its 0.948269 baseline. The selected pipeline therefore
continues to train exclusively on competition data.

The optional comparison reads the CSV from
`data/external/original_fraud/credit_card_fraud_2026.csv`. The notebook
checks the file's SHA-256 before training. The separately licensed file is
available through Kaggle's dataset command.

```sh
uv run --no-sync kaggle datasets download \
  uditjain13/credit-card-fraud-detection-2026 \
  -f credit_card_fraud_2026.csv -p data/external/original_fraud
```

## 17. Limitations and future work

- Rare positives make rankings and especially small-group rates noisy.
- Synthetic generation may encode conditions that differ from operational
  fraud. The prediction-time provenance of history and risk features remains
  unverified. A deployment would need temporal or entity validation and a
  threshold study against operational costs.
- Selection CV and both reserved splits have prior exposure. Blend selection
  is generally non-nested, apart from the nested stacking experiment.
- The local environment was CPU-only. Competition-scale GPU results and
  neural pretraining with source data remain unmeasured.
- Public scores are leaderboard snapshots. Private scores and performance
  on new real-world traffic remain unknown.
- Final percentile scores support ranking. Calibration and treatment
  decisions require separate evidence.

Figure sources can be regenerated with
`uv run --no-sync python scripts/render_methodology_figures.py`
after the locked notebook setup and verified competition acquisition.
