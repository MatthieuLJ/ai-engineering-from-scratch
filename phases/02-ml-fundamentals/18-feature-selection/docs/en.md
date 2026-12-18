# Feature Selection

> More features is not better. The right features is better.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 2, Lessons [01](../../01-what-is-machine-learning/docs/en.md)-[09](../../09-model-evaluation/docs/en.md), [08](../../08-feature-engineering/docs/en.md) (feature engineering)
**Time:** ~75 minutes

## Learning Objectives

- Implement filter methods (variance threshold, mutual information), a wrapper method (RFE), and embedded methods (L1, tree importance) from scratch, then add forward selection in the exercises
- Explain why mutual information captures nonlinear feature-target relationships that correlation misses
- Compare L1 regularization (embedded selection) with RFE (wrapper selection) and evaluate their computational tradeoffs
- Build a feature selection pipeline that combines multiple methods and demonstrate improved generalization on held-out data

## The Problem

You have 500 features. Your model trains slowly, overfits constantly, and nobody can explain what it learned. You add more features hoping to improve performance. It gets worse.

This is the curse of dimensionality in action. As the number of features grows, the volume of the feature space explodes. Data points become sparse. Distances between points converge. The model needs exponentially more data to find real patterns. Noise features drown out signal features. Overfitting becomes the default.

Feature selection is the antidote. Strip away the noise. Remove the redundancy. Keep the features that carry actual information about the target. The result: faster training, better generalization, and models you can actually explain.

The goal is not to use all available information. It is to use the right information.

## The Concept

In [Lesson 8](../../08-feature-engineering/docs/en.md) you engineered numerical, categorical, and text features from raw data. Once you have candidate features, feature selection prunes noisy and redundant columns so models train faster and generalize better.

### Three Categories of Feature Selection

Every feature selection method falls into one of three categories:

```mermaid
flowchart TD
    A[Feature Selection Methods] --> B[Filter Methods]
    A --> C[Wrapper Methods]
    A --> D[Embedded Methods]

    B --> B1["Variance Threshold"]
    B --> B2["Mutual Information"]
    B --> B3["Chi-squared Test"]
    B --> B4["Correlation Filtering"]

    C --> C1["Recursive Feature Elimination"]
    C --> C2["Forward Selection"]
    C --> C3["Backward Elimination"]

    D --> D1["L1 / Lasso Regularization"]
    D --> D2["Tree-based Importance"]
    D --> D3["Elastic Net"]
```

**Filter methods** score each feature independently using a statistical measure. They do not use a model. Fast, but they miss feature interactions.

**Wrapper methods** train a model to evaluate feature subsets. They use model performance as the score. Better results, but expensive because they retrain the model many times.

**Embedded methods** select features as part of model training. L1 regularization drives weights to zero. Decision trees split on the most useful features. Selection happens during fitting, not as a separate step.

### Variance Threshold

The simplest filter. If a feature barely varies across samples, it carries almost no information.

Consider a feature that is 0.0 for 999 out of 1000 samples. Its variance is near zero. No model can use it to distinguish between classes. Remove it.

```math
\text{variance}(x) = \text{mean}\bigl((x - \text{mean}(x))^2\bigr)
```

Set a threshold (e.g., 0.01). Drop every feature with variance below it. This removes constant or near-constant features without looking at the target variable at all.

When to use it: as a preprocessing step before other methods. It catches obviously useless features at near-zero cost.

Limitation: a feature can have high variance and still be pure noise. Variance threshold is necessary but not sufficient.

### Mutual Information

Recall from [Phase 1 Lesson 9](../../../01-math-foundations/09-information-theory/docs/en.md) that mutual information measures how much knowing feature $X$ reduces uncertainty about target $Y$:

```math
I(X; Y) = \sum_x \sum_y p(x, y) \cdot \log \frac{p(x, y)}{p(x) \cdot p(y)}
```

If $X$ and $Y$ are independent, $p(x, y) = p(x) \cdot p(y)$, so $I(X; Y) = 0$. Unlike Pearson correlation, mutual information captures nonlinear dependencies. For example, on four points $x = [-2, -1, 1, 2]$ with $y = x^2 = [4, 1, 1, 4]$, linear correlation is exactly $r = 0$, yet knowing $x$ determines $y$ completely, giving $I(X; Y) = \ln 2 \approx 0.693$.

For continuous features, discretize into bins first (histogram-based estimation, e.g. $\sqrt{n}$ bins or Sturges' rule $1 + \log_2 n$).

### Recursive Feature Elimination (RFE)

RFE is a wrapper method. It uses a model's own feature importance to iteratively prune:

1. Train the model with all features
2. Rank features by importance (coefficients for linear models, impurity reduction for trees)
3. Remove the least important feature(s)
4. Repeat until the desired number of features remains

```mermaid
flowchart TD
    A["Start: All N Features"] --> B["Train Model"]
    B --> C["Rank Feature Importances"]
    C --> D["Remove Least Important"]
    D --> E{"Features == Target Count?"}
    E -->|No| B
    E -->|Yes| F["Return Selected Features"]
```

RFE considers feature interactions because the model sees all remaining features together. Removing one feature changes the importance of others. This makes it more thorough than filter methods.

The cost: you train the model $N - \text{target}$ times. With 500 features and a target of 10, that is 490 training runs. For expensive models, this is slow. You can speed it up by removing multiple features per step (e.g., remove the bottom 10% each round).

### L1 (Lasso) Regularization

L1 regularization adds the absolute value of weights to the loss function:

```math
\text{loss} = \text{prediction\_error} + \alpha \cdot \sum \lvert w_i \rvert
```

The alpha parameter controls how aggressively features are pruned. Higher alpha means more weights go to exactly zero.

Why exactly zero? As you saw in [Phase 1 Lesson 14](../../../01-math-foundations/14-norms-and-distances/docs/en.md), the L1 diamond constraint has sharp corners on the axes where weights are zero, whereas L2's circular ball shrinks weights without zeroing them. Because $|w_i|$ is not differentiable at zero, we optimize L1 with **proximal gradient descent (soft-thresholding)**: after each gradient step, pull every weight toward zero by $\eta \alpha$ via $\text{sign}(w) \cdot \max(|w| - \eta \alpha, 0)$, snapping small weights to exact `0`.

This is embedded feature selection: the model learns during training which features to ignore. Features with zero weight are effectively removed.

Advantages: single training run, handles correlated features (picks one and zeros the others), built into most linear model implementations.

Limitation: only works for linear models. Cannot capture nonlinear feature importance.

### Tree-Based Feature Importance

Decision trees and their ensembles (random forests, gradient boosting) naturally rank features. Every split reduces impurity (Gini or entropy for classification, variance for regression). Features that produce larger impurity reductions are more important.

For a random forest with $T$ trees:

```math
\text{importance}(\text{feature}_j) = \frac{1}{T} \sum_{\text{all trees}} \; \sum_{\text{all nodes splitting on } \text{feature}_j} (\text{n\_samples} \cdot \text{impurity\_decrease})
```

This gives a normalized importance score for each feature. It handles nonlinear relationships and feature interactions automatically.

Caution: tree-based importance is biased toward features with many unique values (high cardinality). A random ID column will appear important because it perfectly splits every sample. Use permutation importance as a sanity check.

### Permutation Importance

A model-agnostic method:

1. Train the model and record baseline performance on validation data
2. For each feature: shuffle its values randomly, measure the drop in performance
3. The bigger the drop, the more important the feature

If shuffling a feature does not hurt performance, the model does not depend on it. If performance collapses, that feature is critical.

Permutation importance avoids the cardinality bias of tree-based importance. But it is slow: one full evaluation per feature, repeated multiple times for stability.

### Comparison Table

| Method | Type | Speed | Nonlinear | Feature Interactions |
|--------|------|-------|-----------|---------------------|
| Variance threshold | Filter | Very fast | No | No |
| Mutual information | Filter | Fast | Yes | No |
| Correlation filter | Filter | Fast | No | No |
| RFE | Wrapper | Slow | Depends on model | Yes |
| L1 / Lasso | Embedded | Fast | No (linear) | No |
| Tree importance | Embedded | Medium | Yes | Yes |
| Permutation importance | Model-agnostic | Slow | Yes | Yes |

### Decision Flowchart

```mermaid
flowchart TD
    A[Start: Feature Selection] --> B{How many features?}
    B -->|"< 50"| C["Start with variance threshold + mutual information"]
    B -->|"50-500"| D["Variance threshold, then L1 or tree importance"]
    B -->|"> 500"| E["Variance threshold, then mutual info filter, then RFE on survivors"]

    C --> F{Using linear model?}
    D --> F
    E --> F

    F -->|Yes| G["L1 regularization for final selection"]
    F -->|No - trees| H["Tree importance + permutation importance"]
    F -->|No - other| I["RFE with your model"]

    G --> J[Validate: compare selected vs all features]
    H --> J
    I --> J

    J --> K{Performance improved?}
    K -->|Yes| L["Ship with selected features"]
    K -->|No| M["Try different method or keep all features"]
```

```figure
f3-feature-prune
```

## Build It

The complete runnable benchmark (`500` samples, `20` features: `5` informative, `5` correlated copies, `10` pure noise) lives in `code/feature_selection.py`. Below are the four selection cores.

### Step 1: Filter Methods (Variance Threshold & Mutual Information)

```python
import numpy as np

def variance_threshold(X, threshold=0.01):
    variances = np.var(X, axis=0)
    return variances > threshold, variances

def mutual_information(X, y, n_bins=10):
    n, d = X.shape
    y_vals, y_counts = np.unique(y, return_counts=True)
    p_y = y_counts / n
    scores = np.zeros(d)
    for f in range(d):
        edges = np.linspace(X[:, f].min(), X[:, f].max(), n_bins + 1)
        xb = np.digitize(X[:, f], edges[1:-1])
        x_vals, x_counts = np.unique(xb, return_counts=True)
        p_x = dict(zip(x_vals, x_counts / n))
        for xv in x_vals:
            for yi, yv in enumerate(y_vals):
                p_xy = np.mean((xb == xv) & (y == yv))
                if p_xy > 0:
                    scores[f] += p_xy * np.log(p_xy / (p_x[xv] * p_y[yi]))
    return scores
```

### Step 2: Wrapper Method (Recursive Feature Elimination)

RFE repeatedly fits logistic regression (`simple_logistic_importance` in `code/feature_selection.py`) and drops the smallest `|w|` until `n_features_to_select` remain:

```python
def rfe(X, y, n_features_to_select=5):
    remaining = list(range(X.shape[1]))
    rankings = np.ones(X.shape[1], dtype=int)
    rank = X.shape[1]
    while len(remaining) > n_features_to_select:
        w, _ = simple_logistic_importance(X[:, remaining], y)
        least = int(np.argmin(np.abs(w)))
        rankings[remaining.pop(least)] = rank
        rank -= 1
    return rankings == 1, rankings
```

### Step 3: Embedded Methods (L1 Soft-Thresholding & Tree Importance)

L1 applies soft-thresholding after each gradient update; tree importance accumulates `best_gain * len(y)` at every split across a forest (using the decision-tree builder from [Lesson 4](../../04-decision-trees/docs/en.md) in `code/feature_selection.py`):

```python
def soft_threshold(w, thresh):
    return np.sign(w) * np.maximum(np.abs(w) - thresh, 0.0)

# Inside l1_feature_selection gradient loop:
w -= lr * (X.T @ (pred - y)) / len(y)
w = soft_threshold(w, lr * alpha)          # snaps weak weights to exact 0

# Inside _build_tree_importance after choosing (best_feature, best_gain):
importances[best_feature] += best_gain * len(y)
```

### Expected Output

Run `python code/feature_selection.py` to compare all five methods on the 20-feature benchmark:

```text
METHOD AGREEMENT (out of 4 methods: MI, RFE, L1, Tree)
  info_0, info_1, info_3, corr_0: 4/4 methods agreed
  info_4: 3/4  |  info_2: 2/4
  noise_0 .. noise_9: 0/4 methods selected ANY noise feature

ACCURACY COMPARISON (held-out test set)
  All 20 features:  0.9400
  Info only (5):    0.9600
  RFE top-5:        0.9600
  L1 selected (8):  0.9800
```

Dropping the 10 noise features lifts test accuracy from `94%` to `96–98%` while cutting model size by more than half.

## Use It

With scikit-learn, feature selection is built into the pipeline:

```python
from sklearn.feature_selection import (
    VarianceThreshold,
    mutual_info_classif,
    RFE,
    SelectFromModel,
)
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.ensemble import RandomForestClassifier

vt = VarianceThreshold(threshold=0.01)
X_filtered = vt.fit_transform(X)

mi_scores = mutual_info_classif(X, y)
top_k = np.argsort(mi_scores)[-10:]

rfe_selector = RFE(LogisticRegression(), n_features_to_select=10)
rfe_selector.fit(X, y)
X_rfe = rfe_selector.transform(X)

lasso_selector = SelectFromModel(Lasso(alpha=0.01))
lasso_selector.fit(X, y)
X_lasso = lasso_selector.transform(X)

rf = RandomForestClassifier(n_estimators=100)
rf.fit(X, y)
importances = rf.feature_importances_
```

The from-scratch implementations show exactly what happens inside each method. Variance threshold is just computing `var(X, axis=0)` and applying a mask. Mutual information is counting joint and marginal frequencies in a contingency table. RFE is a loop that trains, ranks, and prunes. L1 is gradient descent with a soft-thresholding step. Tree importance accumulates impurity reductions across splits. No magic -- just statistics and loops.

The sklearn versions add robustness (e.g., mutual_info_classif uses k-NN density estimation instead of binning), speed (C implementations), and pipeline integration.

## Ship It

This lesson produces:
- `outputs/skill-feature-selector.md` -- a quick reference decision tree for choosing the right feature selection method

## Exercises

1. **Forward selection**: implement the opposite of RFE. Start with zero features. At each step, add the feature that improves model performance the most. Stop when adding features no longer helps. Compare the selected features against RFE results. Which is faster? Which gives better results?

2. **Stability selection**: run L1 feature selection 50 times, each time on a random 80% subsample of the data, with slightly different alpha values. Count how often each feature is selected. Features selected in > 80% of runs are "stable." Compare stable features against single-run L1 selection. Which is more reliable?

3. **Multicollinearity detection**: compute the correlation matrix for all features. Implement a function that, given a correlation threshold (e.g., 0.9), removes one feature from each highly-correlated pair (keeping the one with higher mutual information with the target). Test on the synthetic dataset and verify it removes the redundant correlated features.

4. **Feature selection pipeline**: chain variance threshold, mutual information filter, and RFE into a single pipeline. First remove near-zero-variance features, then keep the top 50% by mutual information, then run RFE on the survivors. Compare this pipeline against running RFE alone on all features. Is the pipeline faster? Is it equally accurate?

5. **Permutation importance from scratch**: implement permutation importance. For each feature, shuffle its values 10 times, measure the average drop in F1 score. Compare the ranking against tree-based importance. Find cases where they disagree and explain why (hint: correlated features).

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Filter method | "Score features independently" | A feature selection approach that ranks features using a statistical measure without training a model, evaluating each feature in isolation |
| Wrapper method | "Use the model to pick features" | A feature selection approach that evaluates feature subsets by training a model and using its performance as the selection criterion |
| Embedded method | "The model selects features during training" | Feature selection that happens as part of model fitting, such as L1 regularization driving weights to zero |
| Mutual information | "How much one variable tells you about another" | A measure of the reduction in uncertainty about $Y$ given knowledge of $X$, capturing both linear and nonlinear dependencies |
| Recursive Feature Elimination | "Train, rank, prune, repeat" | An iterative wrapper method that trains a model, removes the least important feature(s), and repeats until a target count is reached |
| L1 / Lasso regularization | "Penalty that kills features" | Adding the sum of absolute weight values to the loss function, which drives unimportant feature weights to exactly zero |
| Variance threshold | "Remove constant features" | Dropping features whose variance across samples falls below a specified threshold, filtering out features that carry no information |
| Feature importance | "Which features matter most" | A score indicating how much each feature contributes to model predictions, computed from split gains (trees) or coefficient magnitudes (linear) |
| Permutation importance | "Shuffle and measure the damage" | Evaluating feature importance by randomly shuffling each feature's values and measuring the resulting drop in model performance |
| Curse of dimensionality | "Too many features, not enough data" | The phenomenon where adding features increases the volume of the feature space exponentially, making data sparse and distances meaningless |

## Further Reading

- [An Introduction to Variable and Feature Selection (Guyon & Elisseeff, 2003)](https://jmlr.org/papers/v3/guyon03a.html) -- the foundational survey on feature selection methods, still widely referenced
- [scikit-learn Feature Selection Guide](https://scikit-learn.org/stable/modules/feature_selection.html) -- practical reference for filter, wrapper, and embedded methods with code examples
- [Stability Selection (Meinshausen & Buhlmann, 2010)](https://arxiv.org/abs/0809.2932) -- combines subsampling with feature selection for robust, reproducible results
- [Beware Default Random Forest Importances (Strobl et al., 2007)](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-8-25) -- demonstrates the cardinality bias in tree-based importance and proposes conditional importance as an alternative
