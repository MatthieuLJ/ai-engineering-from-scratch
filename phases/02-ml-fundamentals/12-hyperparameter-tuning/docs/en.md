# Hyperparameter Tuning

> Hyperparameters are the knobs you turn before training starts. Turning them well is the difference between a mediocre model and a great one.

**Type:** Build
**Language:** Python
**Prerequisites:** [Phase 2, Lesson 11](../../11-ensemble-methods/docs/en.md) (Ensemble Methods)
**Time:** ~90 minutes

## Learning Objectives

- Implement grid search, random search, and Bayesian optimization from scratch and compare their sample efficiency
- Explain why random search outperforms grid search when most hyperparameters have low effective dimensionality
- Build a Bayesian optimization loop using a surrogate model and acquisition function to guide the search
- Design a hyperparameter tuning strategy that avoids overfitting the validation set through proper cross-validation

## The Problem

Your gradient boosting model has a learning rate, number of trees, max depth, min samples per leaf, subsample ratio, and column sample ratio. That is six hyperparameters. If each has 5 reasonable values, the grid has $5^6 = 15{,}625$ combinations. Training each takes 10 seconds. That is 43 hours of compute to try them all.

Grid search is the obvious approach and the worst one at scale. Random search does better with less compute. Bayesian optimization does even better by learning from past evaluations. Knowing which strategy to use, and which hyperparameters actually matter, saves days of wasted GPU time.

## The Concept

### Parameters vs Hyperparameters

Parameters are learned during training (weights, biases, split thresholds). Hyperparameters are set before training starts and control how learning happens.

| Hyperparameter | What it controls | Typical range |
|---------------|-----------------|---------------|
| Learning rate | Step size per update | 0.001 to 1.0 |
| Number of trees/epochs | How long to train | 10 to 10,000 |
| Max depth | Model complexity | 1 to 30 |
| Regularization ($\lambda$) | Overfitting prevention | 0.0001 to 100 |
| Min samples per leaf | Tree smoothness | 1 to 50 |
| Subsample ratio | Row sampling per boosting round | 0.5 to 1.0 |

### Grid Search

Grid search evaluates every combination of specified values. It is exhaustive and easy to understand, but scales exponentially with the number of hyperparameters.

```
Grid for 2 hyperparameters:

  learning_rate: [0.01, 0.1, 1.0]
  max_depth:     [3, 5, 7]

  Evaluations: 3 x 3 = 9 combinations

  (0.01, 3)  (0.01, 5)  (0.01, 7)
  (0.1,  3)  (0.1,  5)  (0.1,  7)
  (1.0,  3)  (1.0,  5)  (1.0,  7)
```

Grid search has a fundamental flaw: if one hyperparameter matters and the other does not, most evaluations are wasted. You get only 3 unique values of the important parameter from 9 evaluations.

### Random Search

Random search samples hyperparameters from distributions instead of a grid. With the same budget of 9 evaluations, you get 9 unique values of each hyperparameter.

```mermaid
flowchart LR
    subgraph Grid Search
        G1[3 unique learning rates]
        G2[3 unique max depths]
        G3[9 total evaluations]
    end

    subgraph Random Search
        R1[9 unique learning rates]
        R2[9 unique max depths]
        R3[9 total evaluations]
    end
```

Why random beats grid (Bergstra & Bengio, 2012):

- Most hyperparameters have low effective dimensionality. Only 1-2 of 6 hyperparameters usually matter for a given problem.
- Grid search wastes evaluations on unimportant dimensions.
- Random search covers the important dimensions more densely for the same budget.
- At 60 random trials, you have a 95% chance of finding a point within 5% of the optimum (if one exists in the search space).

### Bayesian Optimization

Random search ignores results. It does not learn that high learning rates cause divergence or that depth 3 consistently outperforms depth 10. Bayesian optimization uses past evaluations to decide where to search next.

```mermaid
flowchart TD
    A[Define search space] --> B[Evaluate initial random points]
    B --> C[Fit surrogate model to results]
    C --> D[Use acquisition function to pick next point]
    D --> E[Evaluate the model at that point]
    E --> F{Budget exhausted?}
    F -->|No| C
    F -->|Yes| G[Return best hyperparameters found]
```

The two key components:

**Surrogate model:** A cheap-to-evaluate model (usually a Gaussian process) that approximates the expensive objective function. It gives both a prediction and an uncertainty estimate at any point in the search space.

**Acquisition function:** Decides where to evaluate next by balancing exploitation (search near known good points) and exploration (search where uncertainty is high). Common choices:

- **Expected Improvement (EI):** How much improvement over the current best do we expect at this point?
- **Upper Confidence Bound (UCB):** Prediction plus a multiple of uncertainty. Higher UCB means either promising or unexplored.
- **Probability of Improvement (PI):** What is the probability this point beats the current best?

Compare two candidate hyperparameter settings using $\text{UCB}(x) = \mu(x) + 2\sigma(x)$ when the current best score is `0.87`:
- **Candidate A (exploitation):** predicted score $\mu = 0.88$, uncertainty $\sigma = 0.02 \implies \text{UCB} = 0.88 + 0.04 = 0.92$.
- **Candidate B (exploration):** predicted score $\mu = 0.82$, uncertainty $\sigma = 0.10 \implies \text{UCB} = 0.82 + 0.20 = 1.02$.

UCB picks Candidate B next because the unexplored region could exceed `0.92`, whereas after evaluating it $\sigma$ shrinks and the search tightens around the true peak.

Bayesian optimization typically finds better hyperparameters than random search with 2-5x fewer evaluations. The overhead of fitting the surrogate model is negligible compared to training the actual model.

### Early Stopping

Not every training run needs to finish. If a configuration is clearly bad after 10 epochs, stop it and move on. This is early stopping in the context of hyperparameter search.

Strategies:
- **Patience-based:** Stop if validation loss has not improved for N consecutive epochs
- **Median pruning:** Stop if the trial's intermediate result is worse than the median of completed trials at the same step
- **Hyperband:** Allocate small budgets to many configurations, then progressively increase budget for the best ones

Hyperband is particularly effective. It starts 81 configurations with 1 epoch each, keeps the top third, gives them 3 epochs, keeps the top third, and so on. This finds good configurations 10-50x faster than evaluating all configs for the full budget. (Dynamic learning-rate schedules for neural networks are covered in [Phase 3 Lesson 9](../../../03-deep-learning-core/09-learning-rate-schedules/docs/en.md).)

### Cross-Validation Integration

Tuning hyperparameters on a single validation split is risky. The best hyperparameters might overfit to the specific validation fold. Nested cross-validation solves this by using two loops:

- **Outer loop** (evaluation): splits data into train+val and test. Reports unbiased performance.
- **Inner loop** (tuning): splits train+val into train and val. Finds best hyperparameters.

```mermaid
flowchart TD
    D[Full Dataset] --> O1[Outer Fold 1: Test]
    D --> O2[Outer Fold 2: Test]
    D --> O3[Outer Fold 3: Test]
    D --> O4[Outer Fold 4: Test]
    D --> O5[Outer Fold 5: Test]

    O1 --> I1[Inner 5-fold CV on remaining data]
    I1 --> T1[Best hyperparams for fold 1]
    T1 --> E1[Evaluate on outer test fold 1]

    O2 --> I2[Inner 5-fold CV on remaining data]
    I2 --> T2[Best hyperparams for fold 2]
    T2 --> E2[Evaluate on outer test fold 2]
```

Each outer fold finds its own best hyperparameters independently. The outer scores are an unbiased estimate of generalization performance.

With sklearn:

```python
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor

inner_cv = GridSearchCV(
    GradientBoostingRegressor(),
    param_grid={
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [2, 3, 5],
        "n_estimators": [50, 100, 200],
    },
    cv=5,
    scoring="neg_mean_squared_error",
)

outer_scores = cross_val_score(
    inner_cv, X, y, cv=5, scoring="neg_mean_squared_error"
)

print(f"Nested CV MSE: {-outer_scores.mean():.4f} +/- {outer_scores.std():.4f}")
```

This is expensive (5 outer folds x 5 inner folds x 27 grid points = 675 model fits), but it gives you a trustworthy performance estimate. Use it when reporting final results in papers or when the stake of the decision is high.

### Tuning Playbook and Common Pitfalls

1. **Start with defaults**, then run a coarse random search (20–50 trials) before narrowing to Bayesian optimization (50–100 trials).
2. **Tune high-impact knobs first (Probst et al., 2019):**
   - *High impact:* `learning_rate` and regularization (`alpha`, `C`, `lambda`) — always on a **log-uniform** scale — plus tree structure (`max_depth`, `max_features`, `min_samples_leaf` for Random Forests).
   - *Medium impact:* subsampling (`subsample`, `colsample_bytree`) and `min_child_weight`.
   - *Low impact:* `n_estimators` (set high and let **early stopping** stop) and random seed.
3. **Avoid four classic traps:**
   - *Preprocessing leakage:* always put scalers/imputers inside a `Pipeline` so each CV fold fits independently.
   - *Validation overfitting:* thousands of trials overfit the validation set; use nested CV or a sealed test set.
   - *Boundary hits:* if the winning value sits on the edge of your range, widen the range.
   - *Isolated tuning:* tune interacting parameters (such as `learning_rate` and `n_estimators`) jointly.

| Model Type | Top Hyperparameters | Recommended Search |
|-----------|--------------------|--------------------|
| Random Forest | `max_depth`, `min_samples_leaf`, `max_features` | Random search, 50 trials |
| Gradient Boosting / XGBoost | `learning_rate`, `max_depth`, `subsample`, `colsample` | Bayesian, 100 trials + early stopping |
| SVM (RBF) | `C`, `gamma` | Log-scale grid or random, 25–50 trials |
| Ridge / Lasso | `alpha` | 1D log-scale search, 20 trials |

## Build It

The complete runnable implementations (including helper `sample_param` and `SimpleBayesianOptimizer._norm_cdf` / `_norm_pdf`) live in `code/tuning.py`. All three search strategies share the same `objective_fn(params) -> float` interface.

### Step 1: Grid Search and Random Search

```python
import itertools
import numpy as np

def grid_search(objective_fn, param_grid):
    keys, values = list(param_grid.keys()), list(param_grid.values())
    best_params, best_score, n_evals = None, -float("inf"), 0
    for combo in itertools.product(*values):
        params = dict(zip(keys, combo))
        score = objective_fn(params)
        n_evals += 1
        if score > best_score:
            best_params, best_score = params, score
    return best_params, best_score, n_evals

def random_search(objective_fn, param_distributions, n_iter=50, seed=42):
    rng = np.random.RandomState(seed)
    best_params, best_score = None, -float("inf")
    for _ in range(n_iter):
        params = {k: sample(v, rng) for k, v in param_distributions.items()}
        score = objective_fn(params)
        if score > best_score:
            best_params, best_score = params, score
    return best_params, best_score, n_iter
```

### Step 2: Bayesian Optimization (GP Surrogate + Expected Improvement)

Fit a Gaussian process to observed `(params, score)` pairs, then pick the candidate that maximizes Expected Improvement (see `SimpleBayesianOptimizer` in `code/tuning.py` for the full runnable version with `_norm_cdf` / `_norm_pdf`):

```python
class SimpleBayesianOptimizer:
    def __init__(self, search_space, n_initial=5):
        self.search_space, self.n_initial = search_space, n_initial
        self.X_observed, self.y_observed = [], []

    def _kernel(self, x1, x2, length_scale=1.0):
        dists = np.sum((x1[:, None, :] - x2[None, :, :]) ** 2, axis=2)
        return np.exp(-0.5 * dists / length_scale ** 2)

    def _fit_gp(self, X_new):
        X_obs, y_obs = np.array(self.X_observed), np.array(self.y_observed)
        y_mean = y_obs.mean()
        K = self._kernel(X_obs, X_obs) + 1e-4 * np.eye(len(X_obs))
        K_star = self._kernel(X_new, X_obs)
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_obs - y_mean))
        mu = K_star @ alpha + y_mean
        v = np.linalg.solve(L, K_star.T)
        var = np.maximum(1.0 - np.sum(v ** 2, axis=0), 1e-6)
        return mu, var

    def suggest(self):
        if len(self.X_observed) < self.n_initial:
            return sample_random(self.search_space)
        candidates = [sample_random(self.search_space) for _ in range(500)]
        mu, var = self._fit_gp(np.array([to_vector(c) for c in candidates]))
        sigma = np.sqrt(var)
        z = (mu - max(self.y_observed)) / (sigma + 1e-10)
        ei = sigma * (z * norm_cdf(z) + norm_pdf(z))
        return candidates[np.argmax(ei)]

    def observe(self, params, score):
        self.X_observed.append(to_vector(params))
        self.y_observed.append(score)
```

### Step 3: Compare All Three on a Shared Budget

Run `python code/tuning.py` to compare all three strategies under the exact same 28-evaluation budget on a 2D objective with optimal `learning_rate=0.01`, `max_depth=4`. Bayesian optimization concentrates evaluations near the peak instead of wasting trials on bad regions.

## Use It

### Optuna in Practice

Optuna is the recommended library for serious hyperparameter tuning. It supports pruning, distributed search, and visualization out of the box.

```python
import optuna

def objective(trial):
    lr = trial.suggest_float("learning_rate", 1e-4, 1e-1, log=True)
    n_est = trial.suggest_int("n_estimators", 50, 500)
    max_depth = trial.suggest_int("max_depth", 2, 10)

    model = GradientBoostingRegressor(
        learning_rate=lr,
        n_estimators=n_est,
        max_depth=max_depth,
    )
    model.fit(X_train, y_train)
    return mean_squared_error(y_val, model.predict(X_val))

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=100)

print(f"Best params: {study.best_params}")
print(f"Best MSE: {study.best_value:.4f}")
```

Key Optuna features:
- `suggest_float(..., log=True)` for parameters best searched on log scale (learning rate, regularization)
- `suggest_int` for integer parameters
- `suggest_categorical` for discrete choices
- Built-in MedianPruner for early stopping of bad trials
- `study.trials_dataframe()` for analysis

### Optuna with Pruning

Pruning only works when you report intermediate metrics across training steps (such as boosting stages or epochs) so `MedianPruner` can stop weak trials early:

```python
import optuna
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error

def objective(trial):
    model = GradientBoostingRegressor(
        learning_rate=trial.suggest_float("lr", 1e-4, 0.5, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 10),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        warm_start=True,
        random_state=42,
    )
    for step in range(1, 21):
        model.set_params(n_estimators=step * 25)
        model.fit(X_train, y_train)
        val_mse = mean_squared_error(y_val, model.predict(X_val))
        trial.report(val_mse, step=step)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return val_mse

pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=4)
study = optuna.create_study(direction="minimize", pruner=pruner)
study.optimize(objective, n_trials=200)
```

Every 25 trees, `trial.report()` logs the current validation MSE. After `n_warmup_steps=4` (100 trees), any trial worse than the median of completed trials is pruned immediately, saving 40–60% of total compute.

### sklearn's Built-in Tuners

For quick experiments, sklearn provides `GridSearchCV`, `RandomizedSearchCV`, and `HalvingRandomSearchCV`:

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import loguniform, randint

param_dist = {
    "learning_rate": loguniform(1e-4, 0.5),
    "max_depth": randint(2, 10),
    "n_estimators": randint(50, 500),
}

search = RandomizedSearchCV(
    GradientBoostingRegressor(),
    param_dist,
    n_iter=100,
    cv=5,
    scoring="neg_mean_squared_error",
    random_state=42,
    n_jobs=-1,
)
search.fit(X_train, y_train)
print(f"Best params: {search.best_params_}")
print(f"Best CV MSE: {-search.best_score_:.4f}")
```

Use `loguniform` from scipy for learning rate and regularization. Use `randint` for integer hyperparameters. The `n_jobs=-1` flag parallelizes across all CPU cores.

## Ship It

This lesson produces:
- `outputs/prompt-tuning-strategy.md` - a prompt that designs a hyperparameter search space, budget, and CV protocol for a given model and dataset
- `code/tuning.py` - from-scratch grid search, random search, and Gaussian-process Bayesian optimization

## Exercises

1. Run grid search and random search with the same total budget (e.g., 50 evaluations). Compare the best scores found. Run the experiment 10 times with different seeds. How often does random search win?

2. Implement Hyperband from scratch. Start with 81 configurations, each trained for 1 epoch. Keep the top 1/3 at each round and triple their budget. Compare total compute (sum of all epochs across all configs) to running 81 configs for the full budget.

3. Add a cosine-annealing learning rate schedule ($\text{lr}_t = \text{lr}_0 \cdot \frac{1}{2}(1 + \cos(\pi t / T))$; see [Phase 03, Lesson 09](../../../03-deep-learning-core/09-learning-rate-schedules/docs/en.md) for a full treatment) to the gradient boosting implementation from [Lesson 11](../../11-ensemble-methods/docs/en.md). Does it help compared to a fixed learning rate?

4. Use Optuna to tune a RandomForestClassifier on a real dataset (e.g., sklearn's breast cancer dataset). Use `optuna.visualization.plot_param_importances(study)` to see which hyperparameters matter most. Does it match the importance ranking from this lesson?

5. Implement a simple acquisition function (Expected Improvement) and demonstrate exploration vs exploitation. Plot the surrogate model's mean and uncertainty, and show where EI chooses to evaluate next.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Hyperparameter | "A setting you choose" | A value set before training that controls the learning process, not learned from data |
| Grid search | "Try every combination" | Exhaustive search over a specified parameter grid. Exponential cost. |
| Random search | "Just sample randomly" | Sample hyperparameters from distributions. Covers important dimensions better than grid search. |
| Bayesian optimization | "Smart search" | Uses a surrogate model of the objective to decide where to evaluate next, balancing exploration and exploitation |
| Surrogate model | "A cheap approximation" | A model (usually Gaussian process) that approximates the expensive objective function from observed evaluations |
| Acquisition function | "Where to look next" | Scores candidate points by balancing expected improvement with uncertainty. EI and UCB are common choices. |
| Early stopping | "Stop wasting time" | Terminate training early when validation performance stops improving |
| Hyperband | "Tournament bracket for configs" | Adaptive resource allocation: start many configs with small budgets, keep the best and increase their budgets |
| Learning rate scheduler | "Change lr during training" | A function that adjusts the learning rate over the course of training for better convergence |

## Further Reading

- [Bergstra & Bengio: Random Search for Hyper-Parameter Optimization (2012)](https://jmlr.org/papers/v13/bergstra12a.html) -- the paper that showed random beats grid
- [Snoek et al., Practical Bayesian Optimization of Machine Learning Algorithms (2012)](https://arxiv.org/abs/1206.2944) -- Bayesian optimization for ML
- [Li et al., Hyperband: A Novel Bandit-Based Approach (2018)](https://jmlr.org/papers/v18/16-558.html) -- the Hyperband paper
- [Optuna: A Next-generation Hyperparameter Optimization Framework](https://arxiv.org/abs/1907.10902) -- the Optuna paper
- [Probst et al., Tunability: Importance of Hyperparameters (2019)](https://jmlr.org/papers/v20/18-444.html) -- which hyperparameters matter
