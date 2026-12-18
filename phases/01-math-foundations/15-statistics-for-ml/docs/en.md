# Statistics for Machine Learning

> Statistics is how you know if your model really works or just got lucky.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1, Lessons [06](../../06-probability-and-distributions/docs/en.md) (Probability and Distributions), [07](../../07-bayes-theorem/docs/en.md) (Bayes' Theorem)
**Time:** ~120 minutes

## Learning Objectives

- Compute descriptive statistics, Pearson/Spearman correlation, and covariance matrices from scratch
- Perform hypothesis tests (t-test, chi-squared) and interpret p-values and confidence intervals correctly
- Use bootstrap resampling to construct confidence intervals for any metric without distributional assumptions
- Distinguish statistical significance from practical significance using effect size measures

## The Problem

You trained two models. Model A scores 0.87 on your test set. Model B scores 0.89. You deploy Model B. Three weeks later, production metrics are worse than before. What happened?

Model B did not outperform Model A. The 0.02 difference was noise. Your test set was too small, or the variance too high, or both. You deployed randomness dressed up as improvement.

This happens constantly. Kaggle leaderboard shakeups. Papers that fail to reproduce. A/B tests that declare winners based on a few hundred samples. The root cause is always the same: someone skipped the statistics.

Statistics gives you the tools to distinguish signal from noise. It tells you when a difference is real, how confident you should be, and how much data you need before you can trust a result. Every ML pipeline, every model comparison, every experiment needs statistics. Without it, you are guessing.

## The Concept

### Descriptive Statistics: Summarizing Your Data

[Lesson 06](../../06-probability-and-distributions/docs/en.md) introduced mean and variance. For real ML datasets, you also need outlier-resistant summaries and tail percentiles:

- **Median** (middle sorted value) and **IQR** ($Q_3 - Q_1$, middle 50% spread) resist outliers. On `[1, 2, 3, 4, 1000]`, the mean is 202 while the median is 3. When mean and median diverge, your data is skewed.
- **Percentiles** (`P50`, `P95`, `P99`) capture tail behavior. A model with low average latency but terrible `P99` latency can still fail production SLAs.
- **Bessel's correction:** sample variance divides by $n - 1$ instead of $n$. This keeps it unbiased when using the sample mean $\bar{x}$:

```math
s^2 = \frac{1}{n - 1} \sum_{i=1}^{n} (x_i - \bar{x})^2
```

For large $n$ the difference is tiny. For small $n$ (like 5 or 10 cross-validation folds) it matters.

### Correlation: How Variables Move Together

Correlation measures the strength and direction of a linear relationship between two variables.

**Pearson correlation coefficient** measures linear association:

```
r = sum((x_i - x_bar)(y_i - y_bar)) / ((n - 1) * s_x * s_y)

r = +1:  perfect positive linear relationship
r = -1:  perfect negative linear relationship
r =  0:  no linear relationship (but there might be a nonlinear one!)

Range: [-1, 1]
```

Pearson assumes the relationship is linear and both variables are roughly normally distributed. It is sensitive to outliers. A single extreme point can drag $r$ from 0.1 to 0.9.

**Spearman rank correlation** measures monotonic association:

```
1. Replace each value with its rank (1, 2, 3, ...)
2. Compute Pearson correlation on the ranks

Spearman catches any monotonic relationship, not just linear.
If y = x^3, Pearson gives r < 1 but Spearman gives rho = 1.
```

**When to use each:**

```
Pearson:    Both variables are continuous and roughly normal.
            You care about the linear relationship specifically.
            No extreme outliers.

Spearman:   Ordinal data (rankings, ratings).
            Data is not normally distributed.
            You suspect a monotonic but not linear relationship.
            Outliers are present.
```

**The golden rule:** correlation does not imply causation. Ice cream sales and drowning deaths are correlated because both increase in summer. Your model's accuracy and the number of parameters are correlated, but adding parameters does not automatically improve accuracy (see: overfitting).

### Covariance Matrix

Sample covariance is $\text{Cov}(X, Y) = \frac{1}{n-1}\sum (x_i - \bar{x})(y_i - \bar{y})$. For $d$ features, the symmetric $d \times d$ matrix $C$ holds variances on the diagonal and covariances off-diagonal. PCA uses $C$ directly in [Lesson 10](../../10-dimensionality-reduction/docs/en.md). Standardizing each feature turns $C$ into the correlation matrix in $[-1, 1]$.

### Hypothesis Testing

Hypothesis testing is a framework for making decisions under uncertainty. You start with a claim, collect data, and determine if the data is consistent with the claim.

**The setup:**

```
Null hypothesis (H0):        the default assumption, usually "no effect"
Alternative hypothesis (H1): what you are trying to show

Example:
  H0: Model A and Model B have the same accuracy
  H1: Model B has higher accuracy than Model A
```

**The p-value** is the probability of seeing data as extreme as what you observed, assuming H0 is true. It is NOT the probability that H0 is true. This is the single most common misunderstanding in statistics.

```
p-value = P(data this extreme | H0 is true)

If p-value < alpha (typically 0.05):
    Reject H0. The result is "statistically significant."
If p-value >= alpha:
    Fail to reject H0. You do not have enough evidence.
    This does NOT mean H0 is true.
```

**Confidence intervals** give a range of plausible values for a parameter:

```
95% confidence interval for the mean:
    x_bar +/- z * (s / sqrt(n))

where z = 1.96 for 95% confidence

Interpretation: if you repeated this experiment many times, 95% of the
computed intervals would contain the true mean. It does NOT mean there
is a 95% probability the true mean is in this specific interval.
```

The width of the confidence interval tells you about precision. Wide intervals mean high uncertainty. Narrow intervals mean your estimate is precise (though not necessarily unbiased). Unlike [Lesson 07](../../07-bayes-theorem/docs/en.md)'s Bayesian credible interval, a frequentist 95% CI is a property of repeated sampling. Across many repeats, 95% of computed intervals cover the true mean.

### The t-test

The t-test compares means. There are several flavors.

**One-sample t-test:** is the population mean different from a hypothesized value?

```math
\begin{aligned}
t &= \frac{\bar{x} - \mu_0}{s / \sqrt{n}} \\[4pt]
\text{degrees of freedom} &= n - 1
\end{aligned}
```

**Two-sample t-test (independent):** are two group means different?

```
t = (x_bar_1 - x_bar_2) / sqrt(s1^2/n1 + s2^2/n2)

This is Welch's t-test, which does not assume equal variances.
Always use Welch's unless you have a specific reason for equal variances.
```

**Paired t-test:** when measurements come in pairs (same model evaluated on same data splits):

```
Compute d_i = x_i - y_i for each pair
Then run a one-sample t-test on the d_i values against mu_0 = 0
```

In ML, the paired t-test is common: you run both models on the same 10 cross-validation folds and compare their scores pairwise.

### Chi-squared Test

The chi-squared test checks if observed frequencies match expected frequencies. Useful for categorical data.

```
chi^2 = sum((observed - expected)^2 / expected)

Example: does a language model's output distribution match the
training distribution across categories?

Category    Observed   Expected
Positive       120        100
Negative        80        100
chi^2 = (120-100)^2/100 + (80-100)^2/100 = 4 + 4 = 8

With 1 degree of freedom, chi^2 = 8 gives p < 0.005.
The difference is significant.
```

### A/B Testing for ML Models

A/B testing in ML is not the same as web A/B testing. Model comparison has specific challenges:

```
1. Same test set:    Both models must be evaluated on identical data.
                     Different test sets make comparison meaningless.

2. Multiple metrics: Accuracy alone is not enough. You need precision,
                     recall, F1, latency, and fairness metrics.

3. Variance:         Use cross-validation or bootstrap to estimate
                     the variance of each metric, not just point estimates.

4. Data leakage:     If the test set was used during model selection,
                     your comparison is biased. Hold out a final test set.
```

**The procedure:**

```
1. Define your metric and significance level (alpha = 0.05)
2. Run both models on the same k-fold cross-validation splits
3. Collect paired scores: [(a1, b1), (a2, b2), ..., (ak, bk)]
4. Compute differences: d_i = b_i - a_i
5. Run a paired t-test on the differences
6. Check: is the mean difference significantly different from 0?
7. Compute a confidence interval for the mean difference
8. Compute effect size (Cohen's d) to judge practical significance
```

### Statistical Significance vs Practical Significance

A result can be statistically significant but practically meaningless. With enough data, even a trivial difference becomes statistically significant.

```
Example:
  Model A accuracy: 0.9234
  Model B accuracy: 0.9237
  n = 1,000,000 test samples
  p-value = 0.001

Statistically significant? Yes.
Practically significant? A 0.03% improvement is not worth the
engineering cost of deploying a new model.
```

**Effect size** quantifies how big the difference is, independent of sample size:

```math
\begin{aligned}
\text{Cohen's } d &= \frac{\text{mean}_1 - \text{mean}_2}{\text{pooled\_std}} \\[4pt]
d &= 0.2: \quad \text{small effect} \\
d &= 0.5: \quad \text{medium effect} \\
d &= 0.8: \quad \text{large effect}
\end{aligned}
```

Always report both the p-value and the effect size. The p-value tells you if the difference is real. The effect size tells you if it matters.

### Multiple Comparison Problem

When you test many hypotheses, some will be "significant" by chance. If you test 20 things at $\alpha = 0.05$, you expect 1 false positive even when nothing is real.

```
P(at least one false positive) = 1 - (1 - alpha)^m

m = 20 tests, alpha = 0.05:
P(false positive) = 1 - 0.95^20 = 0.64

You have a 64% chance of at least one false positive.
```

**Bonferroni correction:** divide $\alpha$ by the number of tests.

```
Adjusted alpha = alpha / m = 0.05 / 20 = 0.0025

Only reject H0 if p-value < 0.0025.
Conservative but simple. Works when tests are independent.
```

In ML, this matters when you compare a model across multiple metrics, test many hyperparameter configurations, or evaluate on multiple datasets.

### Bootstrap Methods

Bootstrapping estimates the sampling distribution of a statistic by resampling your data with replacement. No assumptions about the underlying distribution required.

**The algorithm:**

```
1. You have n data points
2. Draw n samples WITH replacement (some points appear multiple times,
   some not at all)
3. Compute your statistic on this bootstrap sample
4. Repeat B times (typically B = 1000 to 10000)
5. The distribution of bootstrap statistics approximates the
   sampling distribution
```

**Bootstrap confidence interval (percentile method):**

```
Sort the B bootstrap statistics
95% CI = [2.5th percentile, 97.5th percentile]
```

**Why bootstrap matters for ML:**

```
- Test set accuracy is a point estimate. Bootstrap gives you
  confidence intervals.
- You cannot assume metric distributions are normal (especially
  for AUC, F1, precision at k).
- Bootstrap works for ANY statistic: median, ratio of two means,
  difference in AUC between two models.
- No closed-form formula needed.
```

**Bootstrap for model comparison:**

```
1. You have predictions from Model A and Model B on the same test set
2. For each bootstrap iteration:
   a. Resample test indices with replacement
   b. Compute metric_A and metric_B on the resampled set
   c. Store diff = metric_B - metric_A
3. 95% CI for the difference:
   [2.5th percentile of diffs, 97.5th percentile of diffs]
4. If the CI does not contain 0, the difference is significant
```

This avoids distributional assumptions and often outperforms a paired t-test on skewed ML metrics like F1 or AUC.

```figure
f3-bootstrap-resample
```

### Parametric vs Non-parametric Tests

Parametric tests (t-test, Pearson $r$) assume roughly normal data or large $n$ via the CLT ([Lesson 06](../../06-probability-and-distributions/docs/en.md)). They have higher power when those assumptions hold. Non-parametric tests (Spearman $\rho$, Wilcoxon signed-rank, Mann-Whitney U, and bootstrap resampling) skip normality assumptions. They fit small $n$ (5 to 10 CV folds), ordinal scores, or heavy outliers.

### Common Statistical Mistakes in ML Papers

1. **Testing on training data or leaking splits:** always fit scalers and preprocessing inside each fold.
2. **Reporting point estimates without confidence intervals:** a 2% gain on 100 samples is often noise.
3. **Ignoring multiple comparisons or p-hacking:** testing 50 configs without Bonferroni correction inflates false positives.
4. **Confusing statistical and practical significance:** report both p-value and effect size (Cohen's $d$).
5. **Assuming independence on grouped data:** multiple samples from the same patient or document are correlated.

## Build It

The full standard-library suite lives in `code/statistics.py` (with a TypeScript port in `code/statistics.ts`). Below are the four core building blocks.

### Step 1: Sample covariance, Pearson, and Spearman with tie averaging

```python
import math, random

def mean(xs):
    return sum(xs) / len(xs)

def variance(xs):
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)

def covariance(xs, ys):
    mx, my = mean(xs), mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (len(xs) - 1)

def pearson(xs, ys):
    return covariance(xs, ys) / math.sqrt(variance(xs) * variance(ys))

def rank_data(xs):
    indexed = sorted(enumerate(xs), key=lambda p: p[1])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg
        i = j + 1
    return ranks

def spearman(xs, ys):
    return pearson(rank_data(xs), rank_data(ys))
```

### Step 2: Welch's t-test and Cohen's d

```python
def welch_t_and_df(a, b):
    va, vb = variance(a), variance(b)
    na, nb = len(a), len(b)
    se = math.sqrt(va / na + vb / nb)
    t_stat = (mean(a) - mean(b)) / se
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    return t_stat, df

def cohens_d(a, b):
    na, nb = len(a), len(b)
    pooled = math.sqrt(((na - 1) * variance(a) + (nb - 1) * variance(b)) / (na + nb - 2))
    return (mean(a) - mean(b)) / pooled
```

### Step 3: Paired bootstrap confidence interval

```python
def paired_bootstrap_ci(scores_a, scores_b, n_boot=5000, seed=42):
    rng = random.Random(seed)
    n = len(scores_a)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diff = mean([scores_b[i] for i in idx]) - mean([scores_a[i] for i in idx])
        diffs.append(diff)
    diffs.sort()
    return diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot)]
```

## Use It

In production, `scipy.stats` implements exact p-values, rank correlations, and bootstrap CIs:

```python
from scipy import stats

r, p_r = stats.pearsonr(x, y)
rho, p_rho = stats.spearmanr(x, y)
t_stat, p_val = stats.ttest_ind(model_a, model_b, equal_var=False)  # Welch's t-test
chi2, p_chi2 = stats.chisquare([120, 80], f_exp=[100, 100])
```

## Exercises

1. **Outliers vs correlation.** Generate 30 points along $y = x^3$ and compute both `pearson` and `spearman`. Add one extreme outlier and check which metric degrades more.
2. **Welch vs paired t-test.** Compare two models scored on the same 10 folds using `two_sample_ttest` and `paired_ttest` in `code/statistics.py`. Why does the paired test have higher power?
3. **Bootstrap CI for model comparison.** Run `paired_bootstrap_ci` on two sets of 50 per-item accuracy scores (`0` or `1`). Check whether the 95% CI includes `0`.
4. **Multiple comparisons.** Simulate 20 independent A/A tests (same underlying mean) at $\alpha = 0.05$. Measure how often at least one test reports $p < 0.05$, then apply Bonferroni ($\alpha / 20$).

### Hints

**Exercise 1.** For monotonic $y = x^3$, `spearman` returns `1.0` while `pearson` is below `1.0`. Adding a single extreme outlier pulls `pearson` sharply while barely moving `spearman`.

**Exercise 2.** Paired differences `b_i - a_i` cancel fold-to-fold difficulty variance. Expect a smaller p-value from `paired_ttest` than from `two_sample_ttest`.

**Exercise 3.** Call `paired_bootstrap_ci(scores_a, scores_b)` and check `lo > 0 or hi < 0`. Resampling shared indices preserves per-item correlation.

**Exercise 4.** Repeat 1,000 batches of 20 A/A trials. Without correction, roughly 64% of batches have a false positive. With Bonferroni (`p < 0.0025`), that rate drops near 5%.

## Key Terms

| Term | Definition |
|---|---|
| Mean | Sum of values divided by count. Sensitive to outliers. |
| Median | Middle value of sorted data. Resists outliers. |
| Standard deviation | Square root of variance. Measures spread in original units. |
| Percentile | Value below which a given percentage of data falls. |
| IQR | Interquartile range. Q3 minus Q1. The spread of the middle 50%. |
| Pearson correlation | Measures linear association between two variables. Range $[-1, 1]$. |
| Spearman correlation | Measures monotonic association using ranks. |
| Covariance matrix | Matrix of pairwise covariances between all features. |
| Null hypothesis | Default assumption of no effect or no difference. |
| p-value | Probability of data this extreme given the null hypothesis is true. |
| Confidence interval | Range of plausible values for a parameter at a given confidence level. |
| t-test | Tests whether means differ significantly. Uses the t-distribution. |
| Chi-squared test | Tests whether observed frequencies differ from expected frequencies. |
| Effect size | Magnitude of a difference, independent of sample size. Cohen's d is common. |
| Bonferroni correction | Divides significance threshold by number of tests to control false positives. |
| Bootstrap | Resampling with replacement to estimate sampling distributions. |
| Type I error | False positive. Rejecting H0 when it is true. |
| Type II error | False negative. Failing to reject H0 when it is false. |
| Statistical power | Probability of correctly rejecting a false H0. Power = 1 minus Type II error rate. |
| Central limit theorem | Sample means converge to a normal distribution as sample size grows. |
| Parametric test | Assumes a specific distribution for the data (usually normal). |
| Non-parametric test | Makes no distributional assumptions. Works on ranks or signs. |
