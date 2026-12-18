# Bias-Variance Tradeoff

> Every model error comes from one of three sources: bias, variance, or noise. You can only control the first two.

**Type:** Learn
**Language:** Python
**Prerequisites:** Phase 2, Lessons [01](../../01-what-is-machine-learning/docs/en.md)-[09](../../09-model-evaluation/docs/en.md) (ML basics, regression, classification, evaluation)
**Time:** ~75 minutes

## Learning Objectives

- Derive the bias-variance decomposition of expected prediction error and explain the role of irreducible noise
- Diagnose whether a model suffers from high bias or high variance using training and test error patterns
- Explain how regularization techniques (L1, L2, complexity limits, early stopping) trade bias for variance
- Implement experiments that visualize the bias-variance tradeoff across models of increasing complexity

## The Problem

You trained a model. It has some error on test data. Where does that error come from?

If your model is too simple (linear regression on a curved dataset), it will consistently miss the true pattern. That is bias. If your model is too complex (degree-20 polynomial on 15 data points), it will fit the training data perfectly but give wildly different predictions on new data. That is variance.

You cannot minimize both at the same time for a fixed model capacity. Push bias down and variance goes up. Push variance down and bias goes up. Understanding this tradeoff is the single most useful diagnostic skill in machine learning. It tells you whether to make your model more complex or less complex, whether to get more data or engineer better features, whether to regularize more or less.

## The Concept

### Bias and Variance

- **Bias (systematic error):** How far your model's average prediction sits from the true value across different training sets. High bias means the model is too rigid (a straight line fit to a parabola), causing underfitting.
- **Variance (sensitivity to data):** How much predictions swing when trained on different subsets of data. High variance means the model chases training noise (a degree-20 polynomial on 15 points), causing overfitting.

### Deriving the Decomposition

Let $y = f(x) + \varepsilon$ where $\mathbb{E}[\varepsilon] = 0$, $\text{Var}(\varepsilon) = \sigma^2$, and $\mu = \mathbb{E}[\hat{f}(x)]$. Add and subtract $f(x)$ and $\mu$ inside $(y - \hat{f}(x))^2$:

```math
\begin{aligned}
\mathbb{E}[(y - \hat{f}(x))^2]
&= \mathbb{E}[(\varepsilon + (f(x) - \mu) + (\mu - \hat{f}(x)))^2] \\
&= \underbrace{(f(x) - \mu)^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}[(\hat{f}(x) - \mu)^2]}_{\text{Variance}} + \underbrace{\sigma^2}_{\text{Irreducible Noise}}
\end{aligned}
```

All cross-terms vanish because $\mathbb{E}[\varepsilon] = 0$, $\mathbb{E}[\hat{f}(x) - \mu] = 0$, and $\varepsilon$ is independent of the training set.

Trace one point with true value $f(x) = 3.0$ across three training-set fits:
- **Model A (high bias):** predicts `[2.1, 1.9, 2.0]` -> mean `2.0`, $\text{Bias}^2 = (2.0 - 3.0)^2 = 1.00$, $\text{Variance} = 0.007$.
- **Model B (high variance):** predicts `[1.0, 5.0, 3.0]` -> mean `3.0`, $\text{Bias}^2 = 0.00$, $\text{Variance} = 2.67$.

No model can beat the irreducible noise floor $\sigma^2$. Your goal is to minimize $\text{Bias}^2 + \text{Variance}$.

### Model Complexity vs Error

```mermaid
graph LR
    A[Simple Model] -->|increase complexity| B[Sweet Spot]
    B -->|increase complexity| C[Complex Model]

    style A fill:#f9f,stroke:#333
    style B fill:#9f9,stroke:#333
    style C fill:#f99,stroke:#333
```

The classic U-shaped curve:

| Complexity | Bias | Variance | Total Error |
|-----------|------|----------|-------------|
| Too low | HIGH | LOW | HIGH (underfitting) |
| Just right | MODERATE | MODERATE | LOWEST |
| Too high | LOW | HIGH | HIGH (overfitting) |

### Regularization as Bias-Variance Control

Regularization deliberately increases bias to reduce variance by constraining the model so it cannot chase noise:

- **L2 (Ridge):** Shrinks all weights toward zero.
- **L1 (Lasso):** Pushes irrelevant weights to exact zero.
- **Complexity limits:** Cap tree depth, polynomial degree, or leaf size.
- **Early stopping:** Stop iterative training when validation error stops improving.

> **Preview for Phase 3 (Double Descent):** In classical ML ($p \ll n$), error follows a U-curve and spikes near the interpolation threshold ($p \approx n$). In heavily overparameterized neural networks ($p \gg n$), test error can drop a second time past that peak because gradient descent favors smoother interpolating solutions.

### Diagnosing with Learning and Validation Curves

Two curves turn this theory into concrete decisions:
- **Learning curve (vary training size, fix model):** tells you whether more data will help.
- **Validation curve (vary complexity or regularization, fix data):** tells you whether a simpler or richer model will help.

```mermaid
flowchart TD
    A[Model underperforming] --> B[Plot learning curve]
    B --> C{Train-val gap?}
    C -->|Small gap, both errors high| D["High bias: more data will NOT help"]
    C -->|Large gap, val still falling| E["High variance: collect more data"]
    C -->|Large gap, val flat| F["High variance: regularize or simplify"]
    D --> G["Plot validation curve -> add features / complexity"]
```

| Pattern | Train Error | Val Error | Gap | Diagnosis | Action |
|---------|-------------|-----------|-----|-----------|--------|
| High bias (flat) | High | High | Small | Underfitting | Add features, richer model, less regularization |
| High variance (shrinking) | Low | Falling with $N$ | Large | Data-limited overfitting | Collect more data |
| High variance (flat) | Low | High and flat | Large | Capacity-limited overfitting | Increase L1/L2, limit depth, select features, or bag |
| Good fit | Low | Low | Small | Generalizes well | Run final test evaluation |

Ensembles also target bias and variance directly: bagging reduces variance on complex models, while boosting reduces bias on simple models. [Lesson 11](../../11-ensemble-methods/docs/en.md) builds both from scratch.

```figure
bias-variance
```

## Build It

The code in `code/bias_variance.py` runs the full bias-variance decomposition experiment. Here is the approach, step by step.

### Step 1: Generate Synthetic Data from a Known Function

We use `f(x) = sin(1.5x) + 0.5x` with Gaussian noise. Knowing the true function lets us compute exact bias and variance.

```python
def true_function(x):
    return np.sin(1.5 * x) + 0.5 * x

def generate_data(n_samples=30, noise_std=0.5, x_range=(-3, 3), seed=None):
    rng = np.random.RandomState(seed)
    x = rng.uniform(x_range[0], x_range[1], n_samples)
    y = true_function(x) + rng.normal(0, noise_std, n_samples)
    return x, y
```

### Step 2: Bootstrap Sampling and Polynomial Fitting

For each polynomial degree, we draw many bootstrap training sets, fit the polynomial, and record predictions on a fixed test grid. This gives us a distribution of predictions at each test point.

```python
def fit_polynomial(x_train, y_train, degree, lam=0.0):
    X = np.column_stack([x_train ** d for d in range(degree + 1)])
    if lam > 0:
        penalty = lam * np.eye(X.shape[1])
        penalty[0, 0] = 0
        w = np.linalg.solve(X.T @ X + penalty, X.T @ y_train)
    else:
        w = np.linalg.lstsq(X, y_train, rcond=None)[0]
    return w
```

We fit on 200 different bootstrap samples. Each bootstrap sample is drawn from the same underlying distribution but contains different points.

### Step 3: Computing Bias^2, Variance Decomposition

With 200 sets of predictions at each test point, we can compute the decomposition directly from the definition:

```python
mean_pred = predictions.mean(axis=0)
bias_sq = np.mean((mean_pred - y_true) ** 2)
variance = np.mean(predictions.var(axis=0))
total_error = np.mean(np.mean((predictions - y_true) ** 2, axis=1))
```

- `mean_pred` is $\mathbb{E}[\hat{f}(x)]$ estimated from bootstrap samples
- `bias_sq` is the squared gap between average prediction and truth
- `variance` is the average spread of predictions across bootstrap samples
- `total_error` should approximately equal $\text{bias}^2 + \text{variance} + \text{noise}$

### Step 4: Learning Curves

Learning curves sweep training set size while holding model complexity fixed. They show whether your model is data-limited or capacity-limited.

```python
def demo_learning_curves():
    sizes = [10, 15, 20, 30, 50, 75, 100, 150, 200, 300]
    degree = 5

    for n in sizes:
        train_errors = []
        test_errors = []
        for seed in range(50):
            x_train, y_train = generate_data(n_samples=n, seed=seed * 100)
            w = fit_polynomial(x_train, y_train, degree)
            train_pred = predict_polynomial(x_train, w)
            train_mse = np.mean((train_pred - y_train) ** 2)
            test_pred = predict_polynomial(x_test, w)
            test_mse = np.mean((test_pred - y_test) ** 2)
            train_errors.append(train_mse)
            test_errors.append(test_mse)
        # Average over runs gives the learning curve point
```

For a high-variance model (degree 5 with small data), you see:
- Training error starts low and increases as more data makes memorization harder
- Test error starts high and decreases as the model gets more signal
- The gap shrinks with more data

For a high-bias model (degree 1), both errors converge quickly to the same high value and more data does not help.

### Step 5: Regularization Sweep

The code also includes `demo_regularization_sweep()`, which fixes a high-degree polynomial (degree 15) and sweeps Ridge regularization strength from 0.001 to 100. This shows the bias-variance tradeoff from a different angle: instead of varying model complexity, we vary the constraint strength.

```python
def demo_regularization_sweep():
    alphas = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
    for alpha in alphas:
        results = bias_variance_decomposition([15], lam=alpha)
        r = results[15]
        print(f"alpha={alpha:.3f}  bias={r['bias_sq']:.4f}  var={r['variance']:.4f}")
```

At low alpha, the degree-15 polynomial is nearly unconstrained. Variance dominates because the model chases noise in each bootstrap sample. At high alpha, the penalty is so strong that the model effectively becomes a near-constant function. Bias dominates.

Run `python code/bias_variance.py` to verify the exact decomposition ($\text{Bias}^2 + \text{Var} + \sigma^2 = \text{Total}$):

```text
BIAS-VARIANCE DECOMPOSITION (sin(1.5x) + 0.5x, noise_std=0.5 -> noise=0.25)
Degree      Bias^2    Variance       Noise       Total
     1      0.4310      0.0434      0.2500      0.7244   <-- high bias
     5      0.0012      0.0495      0.2500      0.3007   <-- optimal
    10      0.0005      0.8690      0.2500      1.1196   <-- high variance

REGULARIZATION EFFECT (fixed degree=10, sweeping Ridge lambda)
Lambda      Bias^2    Variance       Total
 0.000      0.0156      2.3985      2.6642
 1.000      0.0308      0.6095      0.8903   <-- best tradeoff
100.00      0.5432      0.4507      1.2438
```

## Use It

sklearn provides `learning_curve` and `validation_curve` to automate these diagnostics without writing bootstrap loops.

### Validation Curve: Sweep Model Complexity

```python
from sklearn.model_selection import validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge

degrees = list(range(1, 16))
pipe = make_pipeline(PolynomialFeatures(), Ridge(alpha=0.01))
train_scores, val_scores = validation_curve(
    pipe, X, y, param_name="polynomialfeatures__degree",
    param_range=degrees, cv=5, scoring="neg_mean_squared_error",
)
train_mse = -train_scores.mean(axis=1)
val_mse = -val_scores.mean(axis=1)
```

This gives you the bias-variance tradeoff curve directly. Where the validation score is worst relative to train score, variance dominates. Where both are bad, bias dominates.

### Learning Curve: Sweep Training Set Size

```python
from sklearn.model_selection import learning_curve

pipe = make_pipeline(PolynomialFeatures(5), Ridge(alpha=0.01))
train_sizes, train_scores, val_scores = learning_curve(
    pipe, X, y, train_sizes=np.linspace(0.1, 1.0, 10),
    cv=5, scoring="neg_mean_squared_error"
)
train_mse = -train_scores.mean(axis=1)
val_mse = -val_scores.mean(axis=1)
```

Plot `train_mse` and `val_mse` against `train_sizes`. The shape tells you everything about your model.

### Cross-Validation with Regularization Sweep

```python
from sklearn.model_selection import cross_val_score

alphas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
for alpha in alphas:
    pipe = make_pipeline(PolynomialFeatures(10), Ridge(alpha=alpha))
    scores = cross_val_score(pipe, X, y, cv=5, scoring="neg_mean_squared_error")
    print(f"alpha={alpha:>7.3f}  MSE={-scores.mean():.4f} +/- {scores.std():.4f}")
```

This sweeps regularization strength for a fixed model complexity. You will see the same bias-variance tradeoff: low alpha means high variance, high alpha means high bias.

### Putting It All Together: A Complete Diagnostic Workflow

In practice, you run these diagnostics in sequence:

1. Train your model. Compute train and test error.
2. If both are high: you have a bias problem. Skip to step 4.
3. If train is low but test is high: you have a variance problem. Generate a learning curve to see if more data will help. If not, regularize.
4. Generate a validation curve sweeping your main complexity parameter. Find the sweet spot.
5. At the sweet spot, generate a learning curve. If the gap is still large, you need more data or regularization.
6. Try Ridge/Lasso with different alpha values using `cross_val_score`. Pick the alpha where cross-validated error is lowest.

This takes 10-15 minutes of compute for most tabular datasets and saves hours of guessing.

## Ship It

This lesson produces: `outputs/prompt-model-diagnostics.md`

## Exercises

1. Run the decomposition with `noise_std=0` (no noise). What happens to the irreducible error term? Does the optimal complexity change?

2. Increase the training set size from 30 to 300. How does this affect the variance component? Does the optimal polynomial degree shift?

3. Add L2 regularization (Ridge regression) to the experiment. For a fixed high-degree polynomial (degree 15), sweep lambda from 0 to 100. Plot $\text{bias}^2$ and variance as functions of lambda.

4. Modify the true function from a polynomial to `sin(x)`. How does the bias-variance decomposition change? Is there still a clear optimal degree?

5. Implement a simple bootstrap aggregating (bagging) wrapper: train 10 models on bootstrap samples and average predictions. Show that this reduces variance without increasing bias much.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Bias | "The model is too simple" | Systematic error from wrong assumptions. The gap between the average model prediction and truth. |
| Variance | "The model is overfitting" | Error from sensitivity to training data. How much predictions change across different training sets. |
| Irreducible error | "Noise in the data" | Error from randomness in the true data-generating process. No model can eliminate it. |
| Underfitting | "Not learning enough" | Model has high bias. It misses the real pattern even on training data. |
| Overfitting | "Memorizing the data" | Model has high variance. It fits noise in training data that does not generalize. |
| Regularization | "Constraining the model" | Adding a penalty to reduce model complexity, trading bias for lower variance. |
| Double descent | "More parameters can help" | Test error decreases again when model capacity far exceeds the interpolation threshold. |
| Model complexity | "How flexible the model is" | The capacity of a model to fit arbitrary patterns. Controlled by architecture, features, or regularization. |

## Further Reading

- [Hastie, Tibshirani, Friedman: Elements of Statistical Learning, Ch. 7](https://hastie.su.domains/ElemStatLearn/) -- the definitive treatment of bias-variance decomposition
- [Belkin et al., Reconciling modern machine learning practice and the bias-variance trade-off (2019)](https://arxiv.org/abs/1812.11118) -- the double descent paper
- [Nakkiran et al., Deep Double Descent (2019)](https://arxiv.org/abs/1912.02292) -- epoch-wise and sample-wise double descent
- [Scott Fortmann-Roe: Understanding the Bias-Variance Tradeoff](http://scott.fortmann-roe.com/docs/BiasVariance.html) -- clear visual explanation
