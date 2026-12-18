# Logistic Regression

> Logistic regression bends a straight line into an S-curve to answer yes-or-no questions with probabilities.

**Type:** Build
**Languages:** Python, Julia, Rust
**Prerequisites:** [Phase 2 Lesson 1](../../01-what-is-machine-learning/docs/en.md)-2 (What Is ML, Linear Regression)
**Time:** ~90 minutes

## Learning Objectives

- Implement logistic regression from scratch using the sigmoid function and binary cross-entropy loss
- Compute and interpret precision, recall, F1 score, and the confusion matrix for binary classification
- Explain why MSE fails for classification and why binary cross-entropy produces a convex cost surface
- Build a softmax regression model for multi-class classification and evaluate threshold tuning tradeoffs

## The Problem

You want to predict whether a tumor is malignant or benign given its size. You try linear regression. It outputs numbers like 0.3 or 1.7 or -0.5. What do those mean? Is 1.7 "very malignant"? Is -0.5 "very benign"? Linear regression outputs unbounded numbers. Classification needs bounded probabilities between 0 and 1, and a clear decision: yes or no.

Logistic regression solves this. It takes the same linear combination ($wx + b$) and passes it through the sigmoid function, which squashes any number into the range (0, 1). The output is a probability. You set a threshold (usually 0.5) and make a decision.

This is one of the most widely used algorithms in practice. Despite its name, logistic regression is a classification algorithm, not a regression algorithm. The name comes from the logistic (sigmoid) function it uses.

## The Concept

### Why Linear Regression Fails for Classification

Imagine predicting pass/fail (1/0) based on study hours. Linear regression fits a line through the data:

```
hours:  1   2   3   4   5   6   7   8   9   10
actual: 0   0   0   0   1   1   1   1   1   1
```

A linear fit might produce predictions like -0.2 at hour 1 and 1.3 at hour 10. These values are not probabilities. They go below 0 and above 1. Worse, a single outlier (someone who studied 50 hours) would drag the entire line, changing predictions for everyone.

Classification needs a function that:
- Outputs values between 0 and 1 (probabilities)
- Creates a sharp transition (a decision boundary)
- Is not distorted by outliers far from the boundary

### The Sigmoid Function

The sigmoid function does exactly this:

```math
\sigma(z) = \frac{1}{1 + e^{-z}}
```

Properties:
- When $z$ is large and positive, $\sigma(z)$ approaches 1
- When $z$ is large and negative, $\sigma(z)$ approaches 0
- When $z = 0$, $\sigma(z) = 0.5$
- The output is always between 0 and 1
- The function is smooth and differentiable everywhere

The derivative has a convenient form: $\sigma'(z) = \sigma(z) (1 - \sigma(z))$. This makes gradient computation efficient.

### Logistic Regression = Linear Model + Sigmoid

The model computes $z = wx + b$ (same as linear regression), then applies sigmoid:

```mermaid
flowchart LR
    X[Input features x] --> L["Linear: z = wx + b"]
    L --> S["Sigmoid: p = 1/(1+e^-z)"]
    S --> D{"p >= 0.5?"}
    D -->|Yes| P[Predict 1]
    D -->|No| N[Predict 0]
```

The output $p$ is interpreted as $P(y=1 \mid x)$, the probability that the input belongs to class 1. The decision boundary is where $wx + b = 0$, which makes sigmoid output exactly 0.5.

### Binary Cross-Entropy Loss

You cannot use MSE for logistic regression because MSE composed with sigmoid is non-convex. Instead, use binary cross-entropy (log loss), which you derived from maximum likelihood and information theory in Phase 1 Lessons [6](../../../01-math-foundations/06-probability-and-distributions/docs/en.md) and [9](../../../01-math-foundations/09-information-theory/docs/en.md):

```math
\text{Loss} = -\frac{1}{n} \sum_{i=1}^{n} \left( y_i \log(p_i) + (1-y_i) \log(1-p_i) \right)
```

Compare two predictions when the true label is $y = 1$:
- Confident and right ($p = 0.90$): $-\log(0.90) \approx 0.105$ (small penalty).
- Confident and wrong ($p = 0.01$): $-\log(0.01) \approx 4.605$ (over 40 times larger).

This loss function is convex for logistic regression, so every local minimum is a global minimum. On perfectly separable data the loss keeps falling as weights grow, so adding L2 regularization guarantees a unique finite minimum.

### Gradient Descent for Logistic Regression

By the chain rule, $\frac{\partial L}{\partial p} = \frac{p - y}{p(1-p)}$ and $\frac{\partial p}{\partial z} = \sigma'(z) = p(1-p)$. The $p(1-p)$ terms cancel cleanly, leaving:

```math
\begin{aligned}
\frac{\partial L}{\partial w} &= \frac{1}{n} \sum_{i=1}^{n} (p_i - y_i) \, x_i \\
\frac{\partial L}{\partial b} &= \frac{1}{n} \sum_{i=1}^{n} (p_i - y_i)
\end{aligned}
```

The update rule has the exact same shape as linear regression, except $p = \sigma(wx + b)$ instead of $wx + b$.

### The Decision Boundary

For a 2D input (two features), the decision boundary is the line where:

```math
w_1 x_1 + w_2 x_2 + b = 0
```

Points on one side get classified as 1, points on the other side as 0. Logistic regression always produces a linear decision boundary. If you need a curved boundary, you either add polynomial features or use a nonlinear model.

### Multi-Class Classification with Softmax

Binary logistic regression handles two classes. For $k$ classes, use the softmax function:

```math
\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}
```

Each class has its own weight vector. The model computes a score $z_i$ for each class, then softmax converts scores to probabilities that sum to 1. The predicted class is the one with the highest probability.

The loss function becomes categorical cross-entropy:

```math
\text{Loss} = -\frac{1}{n} \sum \sum_k y_k \log(p_k)
```

where $y_k$ is 1 for the true class and 0 for all others (one-hot encoding).

### Evaluation Metrics

Accuracy alone misleads on imbalanced data. Suppose 100 emails contain 5 spam (`Pos`) and 95 ham (`Neg`), and a dummy model predicts `Neg` for every email:

| | Predicted Positive | Predicted Negative |
|---|---|---|
| **Actually Positive (5)** | `TP = 0` | `FN = 5` |
| **Actually Negative (95)** | `FP = 0` | `TN = 95` |

Accuracy is `(0 + 95) / 100 = 95%`, yet the model catches zero spam. Three metrics expose the failure:

- **Precision** $= \frac{TP}{TP + FP}$: of predicted positives, how many are right? Prioritize when false positives are costly (spam filtering).
- **Recall** $= \frac{TP}{TP + FN}$: of actual positives, how many did we find? Prioritize when false negatives are costly (cancer screening).
- **F1 Score** $= 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$: harmonic mean balancing both.

Because logistic regression outputs probabilities, changing the decision threshold shifts the precision-recall tradeoff without retraining. [Lesson 9](../../09-model-evaluation/docs/en.md) covers ROC-AUC, PR curves, and cross-validation in full.

```figure
logistic-sigmoid
```

## Build It

The complete runnable implementations live in `code/logistic_regression.py` (with ports in `code/main.jl` and `code/main.rs`). Below are the core pieces: binary logistic regression, numerically stable softmax, and threshold tuning.

### Step 1: Sigmoid and Binary Logistic Regression

Clamp `z` before `math.exp(-z)` to avoid overflow, then update weights with `(p - y) * x`:

```python
import math

def sigmoid(z):
    z = max(-500, min(500, z))
    return 1.0 / (1.0 + math.exp(-z))

class LogisticRegression:
    def __init__(self, n_features, learning_rate=0.1):
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.lr = learning_rate

    def predict_proba(self, x):
        z = sum(w * xi for w, xi in zip(self.weights, x)) + self.bias
        return sigmoid(z)

    def predict(self, x, threshold=0.5):
        return 1 if self.predict_proba(x) >= threshold else 0

    def fit(self, X, y, epochs=1000):
        n, d = len(y), len(X[0])
        for _ in range(epochs):
            dw, db = [0.0] * d, 0.0
            for xi, yi in zip(X, y):
                err = self.predict_proba(xi) - yi
                for j in range(d):
                    dw[j] += err * xi[j]
                db += err
            self.weights = [w - self.lr * g / n for w, g in zip(self.weights, dw)]
            self.bias -= self.lr * (db / n)
        return self
```

### Step 2: Numerically Stable Softmax (Multi-Class)

Subtracting `max(scores)` before exponentiating prevents floating-point overflow without changing the output probabilities ([Phase 1 Lesson 13](../../../01-math-foundations/13-numerical-stability/docs/en.md)):

```python
def softmax(scores):
    max_score = max(scores)
    exps = [math.exp(s - max_score) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]
```

In `SoftmaxRegression.fit`, each class $k$ uses the same gradient shape `error = probs[k] - (1.0 if y[i] == k else 0.0)` and updates its own weight vector.

### Step 3: Expected Output and Threshold Tradeoff

Run `python code/logistic_regression.py` to train both models and sweep decision thresholds on the held-out test set:

```text
=== Training Logistic Regression (2 classes: centers (2,2) and (5,5)) ===
Train accuracy: 0.9875 | Test accuracy: 1.0000
Decision boundary: 0.9886*x1 + 0.7629*x2 - 5.9623 = 0

Sample predictions near the boundary:
  [3.0, 3.0] -> prob=0.3301, class=0
  [3.5, 3.5] -> prob=0.5419, class=1
  [4.0, 4.0] -> prob=0.7396, class=1

=== Multi-class Softmax Regression (3 classes) ===
Train accuracy: 0.9917 | Test accuracy: 1.0000

=== Threshold Tuning ===
 Threshold   Accuracy  Precision     Recall         F1
----------------------------------------------------
       0.3     0.9500     0.9130     1.0000     0.9545
       0.5     1.0000     1.0000     1.0000     1.0000
       0.7     0.9500     1.0000     0.9048     0.9500
```

Lowering the threshold to `0.3` keeps recall at `1.000` at the cost of extra false positives (`precision = 0.913`); raising it to `0.7` keeps precision at `1.000` while missing some positives (`recall = 0.905`).

## Use It

Now the same thing with scikit-learn.

```python
from sklearn.linear_model import LogisticRegression as SklearnLR
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

np.random.seed(42)
X_0 = np.random.randn(100, 2) + [2, 2]
X_1 = np.random.randn(100, 2) + [5, 5]
X_sk = np.vstack([X_0, X_1])
y_sk = np.array([0] * 100 + [1] * 100)

X_tr, X_te, y_tr, y_te = train_test_split(X_sk, y_sk, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_tr)
X_te_sc = scaler.transform(X_te)

lr = SklearnLR()
lr.fit(X_tr_sc, y_tr)
y_pred = lr.predict(X_te_sc)

print("=== Scikit-learn Logistic Regression ===")
print(f"Accuracy:  {accuracy_score(y_te, y_pred):.4f}")
print(f"Precision: {precision_score(y_te, y_pred):.4f}")
print(f"Recall:    {recall_score(y_te, y_pred):.4f}")
print(f"F1:        {f1_score(y_te, y_pred):.4f}")
print(f"\nConfusion Matrix:\n{confusion_matrix(y_te, y_pred)}")
print(f"\nClassification Report:\n{classification_report(y_te, y_pred)}")
```

Your from-scratch implementation produces the same decision boundary and metrics. Scikit-learn adds solver options (liblinear, lbfgs, saga), automatic regularization, multi-class strategies (one-vs-rest, multinomial), and numerical stability optimizations.

## Ship It

This lesson produces:
- `outputs/skill-classification-baseline.md` - a decision guide for setting up classification baselines and threshold tuning
- `code/logistic_regression.py` - binary and softmax regression from scratch with metrics
- `code/main.jl` - Julia port of the from-scratch implementation
- `code/main.rs` - Rust port, stdlib only (`rustc --edition 2021 code/main.rs && ./main`)

## Exercises

1. Generate a dataset that is NOT linearly separable (e.g., two concentric circles). Train logistic regression and observe its failure. Then add polynomial features ($x_1^2, x_2^2, x_1 x_2$) and train again. Show that the accuracy improves.
2. Implement a multi-class confusion matrix for the 3-class softmax model. Compute per-class precision and recall. Which class is hardest to classify?
3. Build an ROC curve from scratch. For 100 threshold values from 0 to 1, compute the true positive rate and false positive rate. Calculate the AUC (area under the curve) using the trapezoidal rule.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Logistic regression | "Regression for classification" | A linear model followed by a sigmoid function that outputs class probabilities |
| Sigmoid function | "The S-curve" | The function $1/(1+e^{-z})$ that maps any real number to the range (0, 1) |
| Binary cross-entropy | "Log loss" | The loss function $-[y \log(p) + (1-y) \log(1-p)]$ that penalizes confident wrong predictions severely |
| Decision boundary | "The dividing line" | The surface where the model's output probability equals 0.5, separating predicted classes |
| Softmax | "Multi-class sigmoid" | A function that converts a vector of scores into probabilities that sum to 1 |
| Precision | "How many selected are relevant" | $TP / (TP + FP)$, the fraction of positive predictions that are actually positive |
| Recall | "How many relevant are selected" | $TP / (TP + FN)$, the fraction of actual positives that the model correctly identifies |
| F1 score | "Balanced accuracy" | The harmonic mean of precision and recall: $2PR / (P+R)$ |
| Confusion matrix | "The error breakdown" | A table showing TP, TN, FP, FN counts for each class pair |
| Threshold | "The cutoff" | The probability value above which the model predicts class 1 (default 0.5, tunable) |
| One-hot encoding | "Binary columns for categories" | Representing class $k$ as a vector of zeros with a 1 at position $k$ |
| Categorical cross-entropy | "Multi-class log loss" | The extension of binary cross-entropy to $k$ classes using one-hot encoded labels |
