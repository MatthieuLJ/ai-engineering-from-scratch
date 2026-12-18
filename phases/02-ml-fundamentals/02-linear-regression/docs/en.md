# Linear Regression

> Linear regression draws the best straight line through your data. It is the "hello world" of machine learning.

**Type:** Build
**Languages:** Python, Julia, Rust
**Prerequisites:** Phase 1 (Linear Algebra, Calculus, Optimization), [Phase 2 Lesson 1](../../01-what-is-machine-learning/docs/en.md)
**Time:** ~90 minutes

## Learning Objectives

- Derive the gradient descent update rules for mean squared error and implement linear regression from scratch
- Compare gradient descent and the normal equation in terms of computational complexity and when to use each
- Build a multiple linear regression model with feature standardization and interpret the learned weights
- Explain how Ridge regression (L2 regularization) prevents overfitting by penalizing large weights

## The Problem

You have data: house sizes and their sale prices. You want to predict the price of a new house given its size. You could eyeball it on a scatter plot, but you need a formula. You need a line that best fits the data so you can plug in any size and get a price prediction.

Linear regression gives you that line. More importantly, it introduces the entire ML training loop: define a model, define a cost function, optimize the parameters. Every ML algorithm follows this same pattern. Master it here with the simplest case, and you will recognize it everywhere.

This is not just for simple problems. Linear regression is used in production systems for demand forecasting, A/B test analysis, financial modeling, and as a baseline for every regression task.

## The Concept

### The Model

Linear regression assumes a linear relationship between input ($x$) and output ($y$):

```math
y = wx + b
```

- `w` (weight/slope): how much $y$ changes when $x$ increases by 1
- `b` (bias/intercept): the value of $y$ when $x = 0$

For multiple inputs (features), this extends to:

```math
y = w_1 x_1 + w_2 x_2 + \cdots + w_n x_n + b
```

Or in vector form: $y = w^T x + b$

The goal: find the values of $w$ and $b$ that make the predicted $y$ as close as possible to the actual $y$ across all training examples.

### The Cost Function (Mean Squared Error)

How do you measure "as close as possible"? You need a single number that captures how wrong your predictions are. The most common choice is Mean Squared Error (MSE):

```math
\text{MSE} = \frac{1}{n} \sum (y_{\text{predicted}} - y_{\text{actual}})^2
```

Why squared? Two reasons. First, it penalizes large errors more than small errors (an error of 10 is 100x worse than an error of 1, not 10x). Second, the squared function is smooth and differentiable everywhere, which makes optimization straightforward.

The cost function creates a surface. For a single weight $w$ and bias $b$, the MSE surface looks like a bowl (a convex paraboloid). The bottom of the bowl is where MSE is minimized. Training means finding that bottom.

### Gradient Descent

In [Phase 1 Lesson 8](../../../01-math-foundations/08-optimization/docs/en.md) you built gradient descent to walk downhill on any smooth loss surface. Here we apply it to MSE with $\hat{y} = wx + b$:

```math
\begin{aligned}
\frac{\partial \text{MSE}}{\partial w} &= \frac{2}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i) \, x_i \\
\frac{\partial \text{MSE}}{\partial b} &= \frac{2}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)
\end{aligned}
```

Each iteration updates $w \leftarrow w - \eta \frac{\partial \text{MSE}}{\partial w}$ and $b \leftarrow b - \eta \frac{\partial \text{MSE}}{\partial b}$.

Trace one step on three points $(1, 10), (2, 13), (3, 16)$ (true line $y = 3x + 7$) starting from $w = 0, b = 0$ with $\eta = 0.1$:

1. Predictions are $\hat{y} = [0, 0, 0]$, errors $(\hat{y} - y) = [-10, -13, -16]$, and initial $\text{MSE} = \frac{100 + 169 + 256}{3} = 175.0$.
2. Gradients are $\frac{\partial \text{MSE}}{\partial w} = \frac{2}{3}(-10\cdot 1 - 13\cdot 2 - 16\cdot 3) = -56.0$ and $\frac{\partial \text{MSE}}{\partial b} = \frac{2}{3}(-39) = -26.0$.
3. After one update, $w = 0 - 0.1(-56.0) = 5.6$ and $b = 0 - 0.1(-26.0) = 2.6$. New predictions are $[8.2, 13.8, 19.4]$, and MSE drops from `175.0` to `5.15` in a single step.

### The Normal Equation (Closed-Form Solution)

In [Phase 1 Lesson 17](../../../01-math-foundations/17-linear-systems/docs/en.md) you derived the normal equations for least squares. They give the optimal weights in one step without iteration:

```math
w = (X^T X)^{-1} X^T y
```

For $n$ samples and $d$ features, one gradient descent step costs $O(nd)$, while solving the normal equation costs $O(d^3)$ to factor or invert the $d \times d$ matrix. Use the normal equation when $d$ is small (under a few thousand features), and use gradient descent when $d$ or $n$ is large.

### Multiple Linear Regression

With multiple features, the model becomes:

```math
y = w_1 x_1 + w_2 x_2 + \cdots + w_n x_n + b
```

Everything works the same: MSE is the cost function, gradient descent updates all weights simultaneously. The only difference is that you are fitting a hyperplane instead of a line.

Feature scaling matters here. If one feature ranges from 0 to 1 and another ranges from 0 to 1,000,000, gradient descent will struggle because the cost surface becomes elongated. Standardize features (subtract mean, divide by standard deviation) before training.

### Polynomial Regression

What if the relationship is not linear? You can still use linear regression by creating polynomial features:

```math
y = w_1 x + w_2 x^2 + w_3 x^3 + b
```

This is still "linear" regression because the model is linear in the weights ($w_1, w_2, w_3$). You are just using nonlinear features of $x$.

Higher-degree polynomials can fit more complex curves but risk overfitting. A degree-10 polynomial will pass through every point in a 10-point dataset but predict poorly on new data.

### R-Squared Score

MSE tells you how wrong you are, but the number depends on the scale of $y$. R-squared ($R^2$) gives a scale-independent measure:

```math
\begin{aligned}
R^2 &= 1 - \frac{\text{sum of squared residuals}}{\text{sum of squared deviations from mean}} \\
&= 1 - \frac{SS_{\text{res}}}{SS_{\text{tot}}}
\end{aligned}
```

- $R^2 = 1.0$: perfect predictions
- $R^2 = 0.0$: the model is no better than predicting the mean every time
- $R^2 < 0.0$: the model is worse than predicting the mean

### Regularization Preview (Ridge Regression)

When features are correlated or numerous, ordinary least squares can overfit by assigning large weights. As you saw with Tikhonov regularization in [Phase 1 Lesson 17](../../../01-math-foundations/17-linear-systems/docs/en.md), Ridge regression adds an L2 penalty:

```math
\text{Cost} = \text{MSE} + \lambda \sum_{j=1}^{d} w_j^2
```

Higher $\lambda$ shrinks weights more strongly toward zero (code libraries such as scikit-learn call this hyperparameter `alpha`). We analyze how L1 and L2 regularization control the bias-variance tradeoff in [Lesson 10](../../10-bias-variance/docs/en.md).

```figure
linear-regression-fit
```

## Build It

The complete runnable implementations live in `code/linear_regression.py` (with ports in `code/main.jl` and `code/main.rs`). Below are the four algorithmic cores that drive the script.

### Step 1: Univariate Gradient Descent

Each epoch computes predictions, MSE gradients, and parameter updates on 100 noisy points from $y = 3x + 7$:

```python
class LinearRegression:
    def __init__(self, learning_rate=0.01):
        self.w = 0.0
        self.b = 0.0
        self.lr = learning_rate

    def predict(self, X):
        return [self.w * x + self.b for x in X]

    def fit(self, X, y, epochs=1000):
        n = len(y)
        for _ in range(epochs):
            preds = self.predict(X)
            dw = (2 / n) * sum((p - a) * x for p, a, x in zip(preds, y, X))
            db = (2 / n) * sum(p - a for p, a in zip(preds, y))
            self.w -= self.lr * dw
            self.b -= self.lr * db
        return self
```

### Step 2: Closed-Form Normal Equation (1D)

For a single feature, $(X^T X)^{-1} X^T y$ simplifies to sample covariance divided by variance, with zero iterations and no learning rate to tune:

```python
def fit_normal_1d(X, y):
    n = len(X)
    x_mean = sum(X) / n
    y_mean = sum(y) / n
    w = sum((X[i] - x_mean) * (y[i] - y_mean) for i in range(n)) / sum(
        (X[i] - x_mean) ** 2 for i in range(n)
    )
    b = y_mean - w * x_mean
    return w, b
```

### Step 3: Multiple & Polynomial Features

Extending to $d$ features replaces `w * x` with a dot product `sum(w * xi for w, xi in zip(weights, row))`, and polynomial regression simply expands each scalar `x` into powers before running the exact same linear gradient step:

```python
def make_poly_features(X, degree):
    return [[x ** (d + 1) for d in range(degree)] for x in X]
```

Because `size` (`500..3000`), `bedrooms` (`1..5`), and `age` (`0..50`) sit on very different scales, `code/linear_regression.py` standardizes every column to zero mean and unit variance before running gradient descent.

### Step 4: Ridge Regression (One-Line Gradient Change)

Adding L2 regularization changes only the weight gradient by $2\alpha w_j$ (the bias `b` is never regularized):

```python
for j in range(n_features):
    grad = (2 / n) * sum(errors[i] * X[i][j] for i in range(n))
    grad += 2 * self.alpha * self.weights[j]  # L2 penalty gradient
    self.weights[j] -= self.lr * grad
```

### Expected Output

Run `python code/linear_regression.py` to compare all four variants:

```text
=== Training Linear Regression (Gradient Descent) ===
Learned: y = 3.1433x + 6.5432   (True: y = 3.0x + 7.0)
R-squared: 0.9566

=== Normal Equation (Closed-Form) ===
Learned: y = 3.0756x + 6.9853
R-squared: 0.9572

=== Multiple Linear Regression (standardized housing features) ===
Weights (size, bedrooms, age): [0.7716, 0.2773, -0.2739]
R-squared: 0.8807

=== Ridge Regression (alpha=0.1) ===
Ridge weights: [0.7052, 0.2647, -0.2558]
Plain weights: [0.7716, 0.2773, -0.2739]
```

Notice two things in the output. First, standardized weights are directly comparable: house size (`+0.77`) drives price roughly three times as strongly as bedrooms (`+0.28`) or age (`-0.27`). Second, Ridge (`alpha=0.1`) shrinks every weight toward zero without changing their signs.

## Use It

Now the same thing with scikit-learn, which is what you will actually use in production.

```python
from sklearn.linear_model import LinearRegression as SklearnLR
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

np.random.seed(42)
X_sk = np.random.uniform(0, 10, (100, 1))
y_sk = 3.0 * X_sk.squeeze() + 7.0 + np.random.normal(0, 2.0, 100)

X_train, X_test, y_train, y_test = train_test_split(X_sk, y_sk, test_size=0.2, random_state=42)

lr = SklearnLR()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

print("=== Scikit-learn Linear Regression ===")
print(f"Coefficient (w): {lr.coef_[0]:.4f}")
print(f"Intercept (b): {lr.intercept_:.4f}")
print(f"R-squared (test): {r2_score(y_test, y_pred):.4f}")
print(f"MSE (test): {mean_squared_error(y_test, y_pred):.4f}")

poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly_sk = poly.fit_transform(X_train)
X_poly_test = poly.transform(X_test)

lr_poly = SklearnLR()
lr_poly.fit(X_poly_sk, y_train)
print(f"\nPolynomial degree 2 R-squared: {r2_score(y_test, lr_poly.predict(X_poly_test)):.4f}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)
print(f"Ridge R-squared: {r2_score(y_test, ridge.predict(X_test_scaled)):.4f}")
print(f"Ridge coefficient: {ridge.coef_[0]:.4f}")
```

Your from-scratch implementation and scikit-learn produce the same results. The difference: scikit-learn handles edge cases, numerical stability, and performance optimizations. Use the library for production. Use the from-scratch version to understand what is happening.

## Ship It

This lesson produces:
- `outputs/skill-regression.md` - a skill for choosing the right regression approach based on the problem

## Exercises

1. Implement batch gradient descent, stochastic gradient descent (SGD), and mini-batch gradient descent. Compare convergence speed on the same dataset. Which converges fastest? Which has the smoothest cost curve?
2. Generate data from a cubic function ($y = ax^3 + bx^2 + cx + d + \text{noise}$). Fit polynomials of degree 1, 3, and 10. Compare training $R^2$ and test $R^2$. At what degree does overfitting become obvious?
3. Implement Lasso regression (L1 regularization: $\text{penalty} = \alpha \sum \lvert w_i \rvert$). Train on the multi-feature housing data. Compare which weights go to zero vs Ridge. Why does L1 produce sparse solutions while L2 does not?

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Linear regression | "Draw a line through data" | Find weight $w$ and bias $b$ that minimize the sum of squared differences between $wx+b$ and actual $y$ values |
| Cost function | "How bad the model is" | A function that maps model parameters to a single number measuring prediction error, which optimization minimizes |
| Mean squared error | "Average of squared errors" | $\frac{1}{n} \sum (\text{predicted} - \text{actual})^2$, penalizing large errors disproportionately |
| Gradient descent | "Walk downhill" | Iteratively adjust parameters in the direction that reduces the cost function, using partial derivatives |
| Learning rate | "Step size" | A scalar that controls how much parameters change per gradient descent step |
| Normal equation | "Solve it directly" | The closed-form solution $w = (X^T X)^{-1} X^T y$ that gives optimal weights without iteration |
| R-squared | "How good the fit is" | The fraction of variance in $y$ explained by the model, ranging from negative infinity to 1.0 |
| Feature scaling | "Make features comparable" | Transforming features to similar ranges (e.g., zero mean, unit variance) so gradient descent converges faster |
| Regularization | "Penalize complexity" | Adding a term to the cost function that shrinks weights, preventing overfitting |
| Ridge regression | "L2 regularization" | Linear regression with a penalty of $\lambda \sum w_i^2$ added to MSE |
| Polynomial regression | "Fitting curves with linear math" | Linear regression on polynomial features ($x, x^2, x^3, \ldots$), still linear in the weights |
| Overfitting | "Memorizing training data" | Using a model so complex that it fits noise in training data and fails on new data |

## Further Reading

- [An Introduction to Statistical Learning (ISLR)](https://www.statlearning.com/) -- free PDF, chapters 3 and 6 cover linear regression and regularization with practical R examples
- [The Elements of Statistical Learning (ESL)](https://hastie.su.domains/ElemStatLearn/) -- free PDF, the more mathematical companion to ISLR with deeper treatment of ridge and lasso
- [Stanford CS229 Lecture Notes on Linear Regression](https://cs229.stanford.edu/main_notes.pdf) -- Andrew Ng's notes deriving the normal equation and gradient descent from first principles
- [scikit-learn LinearRegression documentation](https://scikit-learn.org/stable/modules/linear_model.html) -- practical reference for LinearRegression, Ridge, Lasso, and ElasticNet with code examples
