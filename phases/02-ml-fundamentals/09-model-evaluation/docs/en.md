# Model Evaluation

> A model is only as good as the way you measure it.

**Type:** Build
**Languages:** Python, Julia
**Prerequisites:** Phase 1 (Probability & Distributions, Statistics for ML), Phase 2 Lessons [1](../../01-what-is-machine-learning/docs/en.md)-[8](../../08-feature-engineering/docs/en.md)
**Time:** ~90 minutes

## Learning Objectives

- Implement K-fold and stratified K-fold cross-validation from scratch and explain why stratification matters for imbalanced data
- Compute precision, recall, F1, AUC-ROC, and regression metrics (MSE, RMSE, MAE, R-squared) from scratch
- Interpret learning curves to diagnose whether a model suffers from high bias or high variance
- Identify common evaluation mistakes including data leakage, wrong metric selection, and test set contamination

## The Problem

You trained a model. It gets 95% accuracy on your data. Is it good?

Maybe. Maybe not. If 95% of your data belongs to one class, a model that always predicts that class gets 95% accuracy while being completely useless. If you evaluated on the same data you trained on, the 95% number is meaningless because the model just memorized the answers. If your dataset has a time component and you randomly shuffled before splitting, your model might be using future data to predict the past.

Model evaluation is where most ML projects go wrong. The wrong metric makes a bad model look good. The wrong split lets a model cheat. The wrong comparison makes you pick the worse model. Getting evaluation right is not optional. It is the difference between a model that works in production and one that fails the moment it sees real data.

## The Concept

### Train, Validation, Test

```mermaid
flowchart LR
    A[Full Dataset] --> B[Train Set 60-70%]
    A --> C[Validation Set 15-20%]
    A --> D[Test Set 15-20%]
    B --> E[Fit Model]
    E --> C
    C --> F[Tune Hyperparameters]
    F --> E
    F --> G[Final Model]
    G --> D
    D --> H[Report Performance]
```

Three splits, three purposes:

- **Training set**: the model learns from this data. It sees these examples during training.
- **Validation set**: used to tune hyperparameters and select between models. The model never trains on this data, but your decisions are influenced by it.
- **Test set**: touched exactly once, at the very end, to report final performance. If you look at test performance and then go back to change your model, it is no longer a test set. It has become a second validation set.

The test set is your hold-out guarantee that the reported performance reflects how the model will do on truly unseen data.

### K-Fold Cross-Validation

With small datasets, a single train/validation split wastes data and gives noisy estimates. K-fold cross-validation uses all the data for both training and validation:

```mermaid
flowchart TB
    subgraph Fold1["Fold 1"]
        direction LR
        V1["Val"] --- T1a["Train"] --- T1b["Train"] --- T1c["Train"] --- T1d["Train"]
    end
    subgraph Fold2["Fold 2"]
        direction LR
        T2a["Train"] --- V2["Val"] --- T2b["Train"] --- T2c["Train"] --- T2d["Train"]
    end
    subgraph Fold3["Fold 3"]
        direction LR
        T3a["Train"] --- T3b["Train"] --- V3["Val"] --- T3c["Train"] --- T3d["Train"]
    end
    subgraph Fold4["Fold 4"]
        direction LR
        T4a["Train"] --- T4b["Train"] --- T4c["Train"] --- V4["Val"] --- T4d["Train"]
    end
    subgraph Fold5["Fold 5"]
        direction LR
        T5a["Train"] --- T5b["Train"] --- T5c["Train"] --- T5d["Train"] --- V5["Val"]
    end
    Fold1 --> R["Average scores"]
    Fold2 --> R
    Fold3 --> R
    Fold4 --> R
    Fold5 --> R
```

1. Split data into $K$ equal-sized folds
2. For each fold, train on $K-1$ folds and validate on the remaining fold
3. Average the $K$ validation scores

$K=5$ or $K=10$ are standard choices. Every data point gets used for validation exactly once. The average score is a more stable estimate than any single split.

**Stratified K-fold**: preserves the class distribution in each fold. If your dataset is 70% class A and 30% class B, each fold will have roughly the same ratio. This is important for imbalanced datasets where a random split might put all minority samples in one fold.

```figure
k-fold-cv
```

### Classification Metrics

In [Lesson 3](../../03-logistic-regression/docs/en.md) you built the confusion matrix, precision, recall, and F1 score. Here we add **AUC-ROC** (Area Under the Receiver Operating Characteristic curve) so you can evaluate ranking quality across *all* thresholds at once:

- **Precision** $= TP / (TP + FP)$, **Recall (TPR)** $= TP / (TP + FN)$, **FPR** $= FP / (FP + TN)$, **F1** $= 2PR / (P + R)$.
- **AUC-ROC** plots TPR against FPR as the threshold sweeps from 1 down to 0. Equivalently, AUC-ROC is the probability that the model scores a random positive higher than a random negative (`0.5` = random, `1.0` = perfect).

Trace a 4-point ranking to see AUC-ROC by hand. Suppose two positives score `[0.9, 0.4]` and two negatives score `[0.6, 0.2]`:
- Out of `2 × 2 = 4` positive-negative pairs, the model ranks `(0.9 > 0.6)`, `(0.9 > 0.2)`, and `(0.4 > 0.2)` correctly, and gets `(0.4 < 0.6)` wrong.
- Three of four pairs are ordered correctly, so **AUC-ROC = `3 / 4 = 0.75`**.

For extreme class imbalance (e.g., 1% fraud), AUC-ROC can still look optimistic because TN is huge; [Lesson 17](../../17-imbalanced-data/docs/en.md) introduces AUPRC and MCC for those cases.

### Regression Metrics

- **MSE** (Mean Squared Error) = $\text{mean}((y_{\text{true}} - y_{\text{pred}})^2)$. Penalizes large errors quadratically. Sensitive to outliers.
- **RMSE** (Root Mean Squared Error) = $\sqrt{\text{MSE}}$. Same units as the target variable. Easier to interpret than MSE.
- **MAE** (Mean Absolute Error) = $\text{mean}(\lvert y_{\text{true}} - y_{\text{pred}} \rvert)$. Treats all errors linearly. More robust to outliers than MSE.
- **R-squared** = $1 - SS_{\text{res}} / SS_{\text{tot}}$, where $SS_{\text{res}} = \sum (y_{\text{true}} - y_{\text{pred}})^2$ and $SS_{\text{tot}} = \sum (y_{\text{true}} - y_{\text{mean}})^2$. Fraction of variance explained by the model. $R^2 = 1.0$ is perfect. $R^2 = 0.0$ means the model is no better than always predicting the mean. $R^2$ can be negative if the model is worse than the mean.

### Learning & Validation Curves (Preview)

Plotting training and validation scores against training-set size (**learning curves**) or hyperparameter complexity (**validation curves**) reveals whether a model suffers from high bias (both curves stuck low) or high variance (large train-validation gap). [Lesson 10](../../10-bias-variance/docs/en.md) covers these diagnostic curves and the bias-variance decomposition in full.

### Common Evaluation Mistakes

**Data leakage**: information from the test set leaks into training. Examples: fitting a scaler on the full dataset before splitting, including future data in time series prediction, using a feature that is derived from the target. Always split first, then preprocess.

**Class imbalance**: 99% of transactions are legitimate, 1% are fraud. A model that always predicts "legitimate" gets 99% accuracy. Use precision, recall, F1, or AUC-ROC instead.

**Wrong metric**: optimizing accuracy when you should optimize recall (medical diagnosis), or optimizing RMSE when your data has heavy outliers (use MAE instead).

**Not using stratified splits**: with imbalanced data, a random split might put very few minority samples in the validation fold, giving unstable estimates.

**Testing too often**: every time you look at test performance and adjust, you overfit to the test set. The test set is single-use.

```figure
precision-recall-threshold
```

## Build It

The complete runnable harness (including train/val/test splitting, K-fold CV, learning curves, and a paired t-test model comparison) lives in `code/evaluation.py` and the Julia port `code/main.jl`. Below are the three core mechanisms.

### Step 1: Stratified K-Fold Split

Group indices by class label before slicing into $k$ folds so every fold preserves the original class ratio:

```python
import random

def stratified_kfold_split(y, k=5, seed=42):
    random.seed(seed)
    class_indices = {}
    for i, label in enumerate(y):
        class_indices.setdefault(label, []).append(i)
    for indices in class_indices.values():
        random.shuffle(indices)

    folds = [{"train": [], "val": []} for _ in range(k)]
    for indices in class_indices.values():
        size = len(indices) // k
        for i in range(k):
            start, end = i * size, (i + 1) * size if i < k - 1 else len(indices)
            folds[i]["val"].extend(indices[start:end])
            folds[i]["train"].extend(indices[:start] + indices[end:])
    return [(f["train"], f["val"]) for f in folds]
```

### Step 2: ROC Curve and Trapezoidal AUC

Sweep every unique score as a threshold, record `(FPR, TPR)`, and integrate with the trapezoidal rule:

```python
def auc_roc(y_true, y_scores):
    pos, neg = sum(y_true), len(y_true) - sum(y_true)
    points = []
    for t in sorted(set(y_scores), reverse=True):
        tp = sum(1 for yt, s in zip(y_true, y_scores) if yt == 1 and s >= t)
        fp = sum(1 for yt, s in zip(y_true, y_scores) if yt == 0 and s >= t)
        points.append((fp / neg if neg else 0.0, tp / pos if pos else 0.0))
    points.sort()
    return sum(
        (points[i][0] - points[i - 1][0]) * (points[i][1] + points[i - 1][1]) / 2
        for i in range(1, len(points))
    )
```

### Step 3: Regression Metrics (`RMSE`, `MAE`, `R²`)

```python
import math

def rmse(y_true, y_pred):
    return math.sqrt(sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred)) / len(y_true))

def r_squared(y_true, y_pred):
    mean_y = sum(y_true) / len(y_true)
    ss_res = sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred))
    ss_tot = sum((yt - mean_y) ** 2 for yt in y_true)
    return 1.0 - ss_res / ss_tot if ss_tot else 0.0
```

### Expected Output

Run `python code/evaluation.py` (note that feature standardization is fit on `X_train` only, *after* splitting, to avoid leakage):

```text
=== Classification Metrics (60 test samples) ===
  Accuracy: 0.8167 | Precision: 0.8889 | Recall: 0.7500 | F1: 0.8136 | AUC-ROC: 0.9408

=== K-Fold vs Stratified K-Fold (K=5) ===
  K-Fold mean:            0.8733 (+/- 0.0359)
  Stratified K-Fold mean: 0.8762 (+/- 0.0610)

=== Imbalanced Data (4.3% positive) ===
  Always-negative baseline: Accuracy 0.9567 | Precision 0.0000 | Recall 0.0000 | F1 0.0000
  Trained logistic model:   Accuracy 0.9833 | Precision 0.7500 | Recall 1.0000 | F1 0.8571

=== Regression Metrics (leak-free scaling) ===
  Model:         RMSE 2.2074 | MAE 1.8824 | R-squared  0.9567
  Mean baseline: MSE 112.6230             | R-squared -0.0013
```

Notice the mean baseline achieves `R² = -0.0013` (slightly negative because the training mean differs slightly from the test mean), confirming how $R^2 < 0$ happens in practice.

## Use It

With scikit-learn, evaluation is built into the workflow:

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold, learning_curve
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, mean_squared_error, r2_score,
)
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
scores = cross_val_score(model, X, y, cv=StratifiedKFold(5), scoring="f1")
```

The from-scratch versions show exactly what cross-validation does (no magic, just for-loops and index tracking), how each metric is computed (just counting TP/FP/TN/FN), and why stratification matters (preserving class ratios in each fold). The library versions add parallelism, more scoring options, and integration with pipelines.

## Ship It

This lesson produces:
- `outputs/skill-evaluation.md` - a skill covering evaluation strategy for classification and regression models
- `code/evaluation.py` - from-scratch splitting, CV, ROC-AUC, regression metrics, and learning curves
- `code/main.jl` - Julia port of the from-scratch evaluation harness

## Exercises

1. Implement precision-recall curves: plot precision vs recall at different thresholds. Compute the average precision (area under the PR curve). Compare the PR curve to the ROC curve on an imbalanced dataset and explain when each is more informative.
2. Build a nested cross-validation loop: the outer loop evaluates model performance, the inner loop tunes hyperparameters. Use it to compare two models fairly without leaking validation data into the evaluation.
3. Implement a permutation test for model comparison: shuffle the labels, retrain, and measure performance. Repeat 100 times to build a null distribution. Compute the p-value for the observed model performance against this distribution.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Overfitting | "Memorizing the training data" | The model captures noise in the training data, performing well on training but poorly on unseen data |
| Cross-validation | "Testing on different subsets" | Systematically rotating which portion of data is used for validation, averaging results across all rotations |
| Precision | "How many predicted positives are correct" | $TP / (TP + FP)$: the fraction of positive predictions that are actually positive |
| Recall | "How many actual positives we found" | $TP / (TP + FN)$: the fraction of actual positives that were correctly identified |
| AUC-ROC | "How well the model separates classes" | The area under the curve of true positive rate vs false positive rate across all thresholds, from 0.5 (random) to 1.0 (perfect) |
| R-squared | "How much variance is explained" | $1 - (\text{sum of squared residuals} / \text{total sum of squares})$: the fraction of target variance captured by the model |
| Data leakage | "The model cheated" | Using information during training that would not be available at prediction time, leading to optimistic evaluation |
| Learning curve | "How performance changes with more data" | A plot of training and validation scores vs training set size, revealing underfitting or overfitting |
| Stratified split | "Keeping class ratios balanced" | Splitting data so each subset has the same proportion of each class as the full dataset |

## Further Reading

- [scikit-learn Model Selection Guide](https://scikit-learn.org/stable/model_selection.html) - comprehensive reference on cross-validation, metrics, and hyperparameter tuning
- [Beyond Accuracy: Precision and Recall (Google ML Crash Course)](https://developers.google.com/machine-learning/crash-course/classification/precision-and-recall) - clear explanation with interactive examples
- [A Survey of Cross-Validation Procedures (Arlot & Celisse, 2010)](https://projecteuclid.org/journals/statistics-surveys/volume-4/issue-none/A-survey-of-cross-validation-procedures-for-model-selection/10.1214/09-SS054.full) - rigorous treatment of when and why different CV strategies work
