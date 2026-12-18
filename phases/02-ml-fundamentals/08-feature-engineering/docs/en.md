# Feature Engineering

> A good feature is worth a thousand data points.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1 (Statistics for ML, Linear Algebra), Phase 2 Lessons [1](../../01-what-is-machine-learning/docs/en.md)-[7](../../07-unsupervised-learning/docs/en.md)
**Time:** ~90 minutes

## Learning Objectives

- Implement numerical transforms (standardization, min-max scaling, log transform, binning) and explain when each is appropriate
- Build one-hot, label, and leak-free target encoding for categorical features using train-only statistics
- Construct a TF-IDF vectorizer from scratch and explain why it outperforms raw word counts for text classification
- Handle missing values cleanly with imputation and missingness indicators without leaking test statistics

## The Problem

You have a dataset. You pick an algorithm. You train it. The results are mediocre. You try a fancier algorithm. Still mediocre. You spend a week tuning hyperparameters. Marginal improvement.

Then someone transforms the raw data into better features and a simple logistic regression beats your tuned gradient-boosted ensemble.

This happens constantly. In classical ML, the representation of the data matters more than the choice of algorithm. A house price model with "square footage" and "number of bedrooms" will beat a model with "address as a raw string" no matter how sophisticated the learner is. The algorithm can only work with what you give it.

Feature engineering is the process of transforming raw data into representations that make patterns easier for models to find. Feature selection is the process of throwing away features that add noise without adding signal. Together, they are the highest-leverage activity in classical ML.

## The Concept

### The Feature Pipeline

```mermaid
flowchart LR
    A[Raw Data] --> B[Handle Missing Values]
    B --> C[Numerical Transforms]
    B --> D[Categorical Encoding]
    B --> E[Text Features]
    C --> F[Feature Interactions]
    D --> F
    E --> F
    F --> G[Feature Selection]
    G --> H[Model-Ready Data]
```

### Numerical Features

Raw numbers are rarely model-ready. Common transforms:

**Scaling:** Put features on the same range so distance-based algorithms (K-Means, KNN, SVM) treat all features equally. Min-max scaling maps to [0, 1]. Standardization (z-score) maps to mean=0, std=1.

**Log transform:** Compresses right-skewed distributions (income, population, word counts). Turns multiplicative relationships into additive ones.

**Binning:** Converts continuous values into categories. Useful when the relationship between feature and target is non-linear but step-wise (e.g., age groups).

**Polynomial features:** Creates $x^2$, $x^3$, $x_1 x_2$ terms. Lets linear models capture non-linear relationships at the cost of more features.

### Categorical Features

Models need numbers. Categories need encoding.

**One-hot encoding:** Creates a binary column for each category. "color = red/blue/green" becomes three columns: is_red, is_blue, is_green. Works well for low-cardinality features but explodes with many categories.

**Label encoding:** Maps each category to an integer: red=0, blue=1, green=2. Introduces false ordering (the model might think green > blue > red). Only appropriate for tree-based models that split on individual values.

**Target encoding:** Replaces each category with a smoothed mean of the target variable computed on training data only, then applied to validation and test rows. With smoothing weight $m$:

```math
\text{encoded}(c) = \frac{n_c}{n_c + m} \bar{y}_c + \frac{m}{n_c + m} \bar{y}_{\text{global}}
```

Suppose the global mean price is `200k` and $m = 10$. A frequent neighborhood with 40 sales averaging `250k` gets $(40/50)(250) + (10/50)(200) = 240\text{k}$. A rare neighborhood with 1 sale at `300k` gets pulled heavily toward the global mean: $(1/11)(300) + (10/11)(200) \approx 209\text{k}$.

### Text Features

**Count vectorizer:** Counts how many times each word appears in a document. "the cat sat on the mat" becomes `{the: 2, cat: 1, sat: 1, on: 1, mat: 1}`.

**TF-IDF:** Term Frequency-Inverse Document Frequency weighs words by how distinctive they are across documents:

```math
\begin{aligned}
\text{TF}(\text{word}, \text{doc}) &= \frac{\text{count(word in doc)}}{\text{total words in doc}} \\
\text{IDF}(\text{word}) &= \log \frac{\text{total docs}}{\text{docs containing word}} \\
\text{TF-IDF} &= \text{TF} \cdot \text{IDF}
\end{aligned}
```

Trace two short documents: `D1 = "cat sat"` and `D2 = "cat ran"`.
- `"cat"` appears in both documents (`df = 2`), so $\text{IDF}(\text{cat}) = \log(2/2) = 0$ and its TF-IDF is `0` in both docs.
- `"sat"` appears only in `D1` (`df = 1`), so $\text{TF} = 1/2 = 0.5$, $\text{IDF} = \log(2/1) \approx 0.693$, giving $\text{TF-IDF} \approx 0.347$. Common words drop out; distinctive words stand out.

### Missing Values

Real data has holes. Strategies:

- **Drop rows:** Only when missing data is rare and random
- **Mean/median imputation:** Simple, keeps the center of the feature (median is more robust to outliers), but shrinks its variance and piles every filled value onto one spike, so the distribution shape changes
- **Mode imputation:** For categorical features
- **Indicator column:** Add a binary column "was_this_missing" before imputing. The fact that data is missing can itself be informative
- **Forward/backward fill:** For time series data

### Feature Interaction

Sometimes the relationship is in the combination. "Height" and "weight" alone are less predictive than $\text{BMI} = \text{weight} / \text{height}^2$. Feature interactions multiply the feature space, so use domain knowledge to pick the right ones.

### What Comes Next: Feature Selection

Once you engineer candidate features, noisy or redundant columns can still hurt generalization. For example, when two features have a very high correlation (such as `0.98`), they carry almost identical information: dropping one reduces multicollinearity, stabilizes linear-model weights, and speeds up training without losing signal (`code/features.py` includes `remove_correlated` for this). [Lesson 18](../../18-feature-selection/docs/en.md) covers filter, wrapper, and embedded feature selection methods (correlation filtering, variance threshold, mutual information, RFE, L1, and permutation importance) in full.

```figure
feature-scaling
```

## Build It

The complete runnable implementations (all numerical transforms, imputers, encoders, text vectorizers, and housing demo) live in `code/features.py` and the TypeScript port `code/features.ts` (`npx tsx code/features.ts`). Below are the two core transforms where subtle bugs happen most often: leak-free target encoding and TF-IDF.

### Step 1: Leak-Free Target Encoding (Fit on Train, Transform on Test)

Always split fitting from transforming so test targets never touch the encoder:

```python
def fit_target_encoder(train_cats, train_targets, smoothing=10):
    global_mean = sum(train_targets) / len(train_targets)
    stats = {}
    for cat, y in zip(train_cats, train_targets):
        s, c = stats.get(cat, (0.0, 0))
        stats[cat] = (s + y, c + 1)

    mapping = {}
    for cat, (s, c) in stats.items():
        weight = c / (c + smoothing)
        mapping[cat] = weight * (s / c) + (1 - weight) * global_mean
    return mapping, global_mean

def transform_target_encoder(cats, mapping, global_mean):
    return [mapping.get(c, global_mean) for c in cats]
```

Unseen categories at test time fall back cleanly to `global_mean` instead of crashing.

### Step 2: TF-IDF Vectorizer from Scratch

```python
import math

def tfidf(documents):
    n_docs = len(documents)
    tokenized = [doc.lower().split() for doc in documents]
    vocab = {w: i for i, w in enumerate(dict.fromkeys(w for doc in tokenized for w in doc))}
    doc_freq = {w: sum(1 for doc in tokenized if w in set(doc)) for w in vocab}

    vectors = []
    for words in tokenized:
        vec = [0.0] * len(vocab)
        for word in set(words):
            tf = words.count(word) / len(words)
            idf = math.log(n_docs / doc_freq[word])
            vec[vocab[word]] = tf * idf
        vectors.append(vec)
    return vectors, vocab
```

### Expected Output

Run `python code/features.py` to execute the full housing preprocessing demo:

```text
=== Missing Value Handling (200 houses) ===
  sqft missing: 6/200  -> filled with median: 2753
  age missing:  20/200 -> filled with mean:   25.2

=== Numerical Transforms ===
  sqft standardized: mean=-0.0000, std=1.0000
  age min-max: [0.00, 1.00]  |  age bins: [0, 1, 2, 3, 4]

=== Categorical Encoding ===
  One-hot categories: ['downtown', 'rural', 'suburbs']
  Target encoding: {'downtown': 228152, 'suburbs': 188042, 'rural': 190398}

=== Text Features ===
  Doc 0 ("large modern house with pool") top TF-IDF words: ['house', 'pool', 'large']
```

## Use It

In scikit-learn, fit every transform on `X_train` and apply it to `X_test` using `ColumnTransformer` ([Lesson 13](../../13-ml-pipelines/docs/en.md) covers full `Pipeline` composition and serialization):

```python
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

preprocessor = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), ["sqft", "age"]),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["neighborhood"]),
])

X_train_ready = preprocessor.fit_transform(X_train)
X_test_ready = preprocessor.transform(X_test)
```

The from-scratch versions show exactly what happens inside each transform. The library versions add sparse matrix support, unknown-category handling, and leak-free fit/transform state.

## Ship It

This lesson produces:
- `outputs/prompt-feature-engineer.md` - a prompt for systematically engineering features from raw data
- `code/features.py` - from-scratch numerical, categorical, text, and imputation transforms
- `code/features.ts` - TypeScript port (`npx tsx code/features.ts`)

## Exercises

1. Add robust scaling (using median and interquartile range instead of mean and standard deviation) to the numerical transforms. Compare it to standard scaling on data with extreme outliers.
2. Implement leave-one-out target encoding: for each training row, compute the category mean excluding that row's own target value. Show how this reduces target leakage compared to naive target encoding.
3. Add a missingness indicator column before imputing `age` in the housing dataset where missingness correlates with older houses, and test whether a linear model improves when it can see the indicator.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Feature engineering | "Making new columns" | Transforming raw data into representations that expose patterns to the model |
| Standardization | "Making it normal" | Subtracting the mean and dividing by standard deviation so the feature has mean=0 and std=1 |
| One-hot encoding | "Making dummy variables" | Creating one binary column per category, where exactly one column is 1 for each row |
| Target encoding | "Using the answer to encode" | Replacing each category with the average target value for that category, with smoothing to prevent overfitting |
| TF-IDF | "Fancy word counts" | Term Frequency times Inverse Document Frequency: words weighted by how distinctive they are across the corpus |
| Imputation | "Filling in blanks" | Replacing missing values with estimated values (mean, median, mode, or model-predicted) |
| Feature selection | "Throwing out bad columns" | Removing features that add noise or redundancy, keeping only those with signal about the target |
| Mutual information | "How much one thing tells you about another" | A measure of the reduction in uncertainty about variable Y gained by observing variable X |
| Data leakage | "Accidentally cheating" | Using information during training that would not be available at prediction time, giving falsely optimistic results |

## Further Reading

- [Feature Engineering and Selection (Max Kuhn & Kjell Johnson)](http://www.feat.engineering/) - free online book covering the full landscape of feature engineering
- [scikit-learn Preprocessing Guide](https://scikit-learn.org/stable/modules/preprocessing.html) - practical reference for all standard transforms
- [Target Encoding Done Right (Micci-Barreca, 2001)](https://dl.acm.org/doi/10.1145/507533.507538) - the original paper on target encoding with smoothing
