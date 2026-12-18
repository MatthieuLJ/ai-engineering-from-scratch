# K-Nearest Neighbors and Distances

> Store everything. Predict by looking at your neighbors. The simplest algorithm that actually works.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1 ([Lesson 14 Norms and Distances](../../../01-math-foundations/14-norms-and-distances/docs/en.md))
**Time:** ~90 minutes

## Learning Objectives

- Implement KNN classification and regression from scratch with configurable K and distance-weighted voting
- Compare L1, L2, cosine, and Minkowski distance metrics and select the appropriate one for a given data type
- Explain the curse of dimensionality and demonstrate why KNN degrades in high-dimensional spaces
- Build a KD-tree for efficient nearest neighbor search and analyze when it outperforms brute-force

## The Problem

You have a dataset. A new data point arrives. You need to classify it or predict its value. Instead of learning parameters from the data (like linear regression or SVMs), you just find the K training points closest to the new point and let them vote.

This is K-nearest neighbors. There is no training phase. No parameters to learn. No loss function to minimize. You store the entire training set and compute distances at prediction time.

It sounds too simple to work. But KNN is surprisingly competitive for many problems, especially with small to medium datasets, and understanding it deeply reveals fundamental concepts: the choice of distance metric (connecting to [Phase 1 Lesson 14](../../../01-math-foundations/14-norms-and-distances/docs/en.md)), the curse of dimensionality, and the difference between lazy and eager learning.

KNN also shows up everywhere in modern AI, just under different names. Vector databases do KNN search over embeddings. Retrieval-augmented generation (RAG) finds the K nearest document chunks. Recommendation systems find similar users or items. The algorithm is the same. The scale and the data structures are different.

## The Concept

### How KNN works

Given a dataset of labeled points and a new query point:

1. Compute the distance from the query to every point in the dataset
2. Sort by distance
3. Take the K closest points
4. For classification: majority vote among the K neighbors
5. For regression: average (or weighted average) of the K neighbors' values

That is the entire algorithm. No fitting. No gradient descent. No epochs.

### Choosing K

K is the single hyperparameter. It controls the bias-variance trade-off:

| K | Behavior |
|---|----------|
| $K = 1$ | Decision boundary follows every point. Zero training error. High variance. Overfits |
| Small K (3-5) | Sensitive to local structure. Can capture complex boundaries |
| Large K | Smoother boundaries. More robust to noise. May underfit |
| $K = N$ | Predicts the majority class for every point. Maximum bias |

A common starting point is $K = \sqrt{N}$ for a dataset of $N$ points. Use odd K for binary classification to avoid ties.

### Distance metrics

In [Phase 1 Lesson 14](../../../01-math-foundations/14-norms-and-distances/docs/en.md) you implemented L2 (Euclidean), L1 (Manhattan), cosine, and Minkowski ($L_p$) distances. In KNN, the metric defines what "near" means, so changing the metric changes which neighbors vote. Always standardize features before using L2 or L1 so a large-scale feature (such as salary in tens of thousands) does not drown out a small-scale one (such as age).

Which metric to use depends on the data:

| Data type | Best metric | Why |
|-----------|------------|-----|
| Numeric features, similar scale | L2 (Euclidean) | Default, works for spatial data |
| Numeric features, outliers | L1 (Manhattan) | Robust, does not amplify large differences |
| Text embeddings | Cosine | Magnitude is noise, direction is meaning |
| High-dimensional sparse | Cosine or L1 | L2 suffers from curse of dimensionality |
| Mixed types | Custom distance | Combine metrics per feature type |

### Weighted KNN

Standard KNN gives equal weight to all K neighbors. But a neighbor at distance 0.1 should matter more than one at distance 5.0.

**Distance-weighted KNN** weights each neighbor inversely by distance:

```math
\begin{aligned}
& \text{weight}_i = \frac{1}{\text{distance}_i + \epsilon} \\[6pt]
& \text{For classification: weighted vote} \\
& \text{For regression: weighted average} = \frac{\sum_i w_i y_i}{\sum_i w_i}
\end{aligned}
```

The $\epsilon$ prevents division by zero when a query point exactly matches a training point.

Weighted KNN is less sensitive to the choice of K because distant neighbors contribute very little regardless.

Trace a 3-neighbor vote to see the difference. Suppose a query point has 3 nearest neighbors: one Class A point at distance `0.1`, and two Class B points at distance `2.0`.
- **Unweighted KNN ($K=3$):** Class B wins 2 votes to 1, even though both B points are 20 times farther away.
- **Weighted KNN ($\epsilon = 0$):** Class A gets weight $1/0.1 = 10.0$, while Class B gets $1/2.0 + 1/2.0 = 1.0$. Class A wins.

### The curse of dimensionality

KNN performance degrades in high dimensions. This is not a vague concern. It is a mathematical fact.

**Problem 1: distances converge.** As dimensionality increases, the ratio of the maximum distance to the minimum distance approaches 1. All points become equally "far" from the query.

```
In d dimensions, for random uniform points:

d=2:    max_dist / min_dist = varies widely
d=100:  max_dist / min_dist ~ 1.01
d=1000: max_dist / min_dist ~ 1.001

When all distances are nearly equal, "nearest" is meaningless.
```

**Problem 2: volume explodes.** To capture K neighbors within a fixed fraction of the data, you need to extend your search radius to cover a much larger fraction of the feature space. The "neighborhood" in high dimensions encompasses most of the space.

**Problem 3: corners dominate.** In a unit hypercube in d dimensions, most of the volume is concentrated near the corners, not the center. A sphere inscribed in the cube contains a vanishing fraction of the volume as d grows.

Practical consequence: KNN works well up to about 20-50 features. Beyond that, you need dimensionality reduction (PCA, UMAP, t-SNE) before applying KNN, or you need to use tree-based search structures that exploit the data's intrinsic lower dimensionality.

### KD-trees: fast nearest neighbor search

Brute-force KNN computes the distance from the query to every training point. That is $O(n \cdot d)$ per query. For large datasets, this is too slow.

A KD-tree recursively partitions the space along feature axes. At each level, it splits along one dimension at the median value.

```mermaid
graph TD
    R["Split on x1 at 5.0"] -->|"x1 <= 5.0"| L["Split on x2 at 3.0"]
    R -->|"x1 > 5.0"| RR["Split on x2 at 7.0"]
    L -->|"x2 <= 3.0"| LL["Leaf: 3 points"]
    L -->|"x2 > 3.0"| LR["Leaf: 4 points"]
    RR -->|"x2 <= 7.0"| RL["Leaf: 2 points"]
    RR -->|"x2 > 7.0"| RRR["Leaf: 5 points"]
```

To find the nearest neighbor, traverse the tree to the leaf containing the query, then backtrack and check neighboring partitions only if they could contain closer points.

Average query time: $O(\log n)$ for low dimensions. But KD-trees degrade to $O(n)$ in high dimensions ($d > 20$) because the backtracking eliminates fewer and fewer branches.

### Ball trees: better for moderate dimensions

Ball trees partition data into nested hyperspheres instead of axis-aligned boxes. Each node defines a ball (center + radius) that contains all points in that subtree.

Advantages over KD-trees:
- Work better in moderate dimensions (up to ~50)
- Handle non-axis-aligned structure
- Tighter bounding volumes mean more branches are pruned during search

Both KD-trees and ball trees are exact algorithms. For truly large-scale search (millions of points, hundreds of dimensions), approximate nearest neighbor methods (HNSW, IVF, product quantization) are used instead. These are covered in [Phase 1 Lesson 14](../../../01-math-foundations/14-norms-and-distances/docs/en.md).

### Lazy learning vs eager learning

KNN is a lazy learner: it does no work at training time and all work at prediction time. Most other algorithms (linear regression, SVMs, neural networks) are eager learners: they do heavy computation at training time to build a compact model, then predictions are fast.

| Aspect | Lazy (KNN) | Eager (SVM, neural net) |
|--------|------------|------------------------|
| Training time | $O(1)$ just store data | $O(n \cdot \text{epochs})$ |
| Prediction time | $O(n \cdot d)$ per query | $O(d)$ or $O(\text{parameters})$ |
| Memory at prediction | Store entire training set | Store model parameters only |
| Adapts to new data | Add points instantly | Retrain the model |
| Decision boundary | Implicit, computed on the fly | Explicit, fixed after training |

Lazy learning is ideal when:
- The dataset changes frequently (add/remove points without retraining)
- You need predictions for very few queries
- You want zero training time
- The dataset is small enough that brute-force search is fast

### KNN for regression

Instead of majority voting, KNN for regression averages the target values of the K nearest neighbors (unweighted or inverse-distance weighted, using the exact same weights $w_i = 1 / (\text{distance}_i + \epsilon)$ above).

KNN regression produces piecewise-constant (or piecewise-smooth with weighting) predictions. It cannot extrapolate beyond the range of the training data. If the training targets are all between 0 and 100, KNN will never predict 200.

```figure
knn-smoothness
```

## Build It

The complete implementation (including all four distance metrics from [Phase 1 Lesson 14](../../../01-math-foundations/14-norms-and-distances/docs/en.md), feature standardization, and benchmarks) lives in `code/knn.py` and the TypeScript port `code/knn.ts` (`npx tsx code/knn.ts`). Below are the two core algorithms: neighbor voting/averaging and KD-tree search.

### Step 1: KNN prediction (`_predict_one`)

Fit only stores `(X, y)`. At query time, `_predict_one` sorts by distance, takes the $K$ closest neighbors, and runs either unweighted or inverse-distance weighted voting/averaging:

```python
class KNN:
    def __init__(self, k=5, distance_fn=l2_distance, weighted=False, task="classification"):
        self.k, self.distance_fn, self.weighted, self.task = k, distance_fn, weighted, task

    def fit(self, X, y):
        self.X_train, self.y_train = X, y

    def _predict_one(self, x):
        dists = sorted((self.distance_fn(x, xi), yi) for xi, yi in zip(self.X_train, self.y_train))
        neighbors = dists[:self.k]
        weights = [1.0 / (d + 1e-8) if self.weighted else 1.0 for d, _ in neighbors]

        if self.task == "regression":
            return sum(w * y for w, (_, y) in zip(weights, neighbors)) / sum(weights)

        votes = {}
        for w, (_, label) in zip(weights, neighbors):
            votes[label] = votes.get(label, 0.0) + w
        return max(votes, key=votes.get)
```

### Step 2: KD-tree split and backtracking search

A KD-tree splits on the median along `axis = depth % d`. During search, it visits the closer branch first and only visits the far branch if the splitting plane is closer than the current $k$-th best distance:

```python
class KDTree:
    def _build(self, pts, depth):
        if not pts:
            return None
        axis = depth % self.d
        pts.sort(key=lambda item: item[0][axis])
        mid = len(pts) // 2
        return {
            "point": pts[mid][0], "idx": pts[mid][1], "axis": axis,
            "left": self._build(pts[:mid], depth + 1),
            "right": self._build(pts[mid + 1:], depth + 1),
        }

    def _search(self, node, query, k, best):
        if node is None:
            return
        dist = l2_distance(query, node["point"])
        if len(best) < k or dist < best[-1][0]:
            best.append((dist, node["idx"]))
            best.sort()
            if len(best) > k:
                best.pop()
        diff = query[node["axis"]] - node["point"][node["axis"]]
        near, far = (node["left"], node["right"]) if diff <= 0 else (node["right"], node["left"])
        self._search(near, query, k, best)
        if len(best) < k or abs(diff) < best[-1][0]:
            self._search(far, query, k, best)
```

### Expected Output

Run `python code/knn.py` to observe the curse of dimensionality, scaling impact, and KD-tree speedup:

```text
CURSE OF DIMENSIONALITY (200 uniform points in [0, 1]^d)
  Dimensions:   2 -> max/min dist = 44.32 |  K=5 Acc = 0.9750
  Dimensions:  20 -> max/min dist =  2.39 |  K=5 Acc = 0.7375
  Dimensions: 100 -> max/min dist =  1.37

FEATURE SCALING (age 10-70 vs salary 10k-90k)
  Without scaling: 0.8750  |  With scaling: 0.9500

KD-TREE SPEEDUP (2D, k=5)
  N=100:  3.2x faster  |  N=1000: 26.8x faster  |  N=5000: 130.1x faster
```

## Use It

With scikit-learn:

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5, metric="euclidean")),
])
clf.fit(X_train, y_train)
print(f"Accuracy: {clf.score(X_test, y_test):.4f}")
```

Scikit-learn automatically uses KD-trees or ball trees when the dataset is large enough and the dimensionality is low enough. For high-dimensional data, it falls back to brute force. You can control this with the `algorithm` parameter.

For large-scale nearest neighbor search (millions of vectors), use FAISS, Annoy, or a vector database:

```python
import faiss

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
distances, indices = index.search(query_vectors, k=5)
```

## Ship It

This lesson produces:
- `outputs/prompt-distance-metric-advisor.md` - a prompt that recommends the right distance metric, scaling strategy, and search structure for a dataset
- `code/knn.py` - from-scratch KNN classifier/regressor, KD-tree, and dimensionality experiments
- `code/knn.ts` - TypeScript port (`npx tsx code/knn.ts`)

## Exercises

1. Implement KNN classification on a 2D dataset with 3 classes. Plot the decision boundary for $K=1$, $K=5$, $K=15$, and $K=N$. Observe the transition from overfitting to underfitting.

2. Generate 1000 random points in 2, 5, 10, 50, 100, and 500 dimensions. For each dimensionality, compute the ratio of the maximum pairwise distance to the minimum pairwise distance. Plot the ratio vs dimensionality to visualize the curse of dimensionality.

3. Compare L1, L2, and cosine distance for KNN on a text classification problem (use TF-IDF vectors). Which metric gives the best accuracy? Why does cosine tend to win for text?

4. Implement a KD-tree and measure query time vs brute force for datasets of 1k, 10k, and 100k points in 2D, 10D, and 50D. At what dimensionality does the KD-tree stop being faster than brute force?

5. Build a weighted KNN regressor for $y = \sin(x) + \text{noise}$. Compare it with unweighted KNN for $K=3, 10, 30$. Show that weighting produces smoother predictions, especially for large K.

## Key Terms

| Term | What it actually means |
|------|----------------------|
| K-nearest neighbors | Non-parametric algorithm that predicts by finding the K closest training points to a query |
| Lazy learning | No computation at training time. All work happens at prediction time. KNN is the canonical example |
| Eager learning | Heavy computation at training time to build a compact model. Most ML algorithms are eager |
| Curse of dimensionality | In high dimensions, distances converge and neighborhoods expand to cover most of the space, making KNN ineffective |
| KD-tree | Binary tree that recursively partitions space along feature axes. $O(\log n)$ queries in low dimensions |
| Ball tree | Tree of nested hyperspheres. Works better than KD-trees in moderate dimensions (up to ~50) |
| Weighted KNN | Neighbors weighted inversely by distance. Closer neighbors have more influence on the prediction |
| Feature scaling | Normalizing features to comparable ranges. Required for distance-based methods like KNN |
| Majority vote | Classification by counting which class is most common among K neighbors |
| Brute force search | Computing distance to every training point. $O(n \cdot d)$ per query. Exact but slow for large $n$ |
| Approximate nearest neighbor | Algorithms (HNSW, LSH, IVF) that find approximately nearest points much faster than exact search |
| Voronoi diagram | The partition of space where each region contains all points closer to one training point than any other. $K=1$ KNN produces Voronoi boundaries |

## Further Reading

- [Cover & Hart: Nearest Neighbor Pattern Classification (1967)](https://ieeexplore.ieee.org/document/1053964) - the foundational KNN paper proving it has error rate at most twice the Bayes optimal
- [Friedman, Bentley, Finkel: An Algorithm for Finding Best Matches in Logarithmic Expected Time (1977)](https://dl.acm.org/doi/10.1145/355744.355745) - the original KD-tree paper
- [Beyer et al.: When Is "Nearest Neighbor" Meaningful? (1999)](https://link.springer.com/chapter/10.1007/3-540-49257-7_15) - formal analysis of the curse of dimensionality for nearest neighbor
- [scikit-learn Nearest Neighbors documentation](https://scikit-learn.org/stable/modules/neighbors.html) - practical guide with algorithm selection
- [FAISS: A Library for Efficient Similarity Search](https://github.com/facebookresearch/faiss) - Meta's library for billion-scale approximate nearest neighbor search
