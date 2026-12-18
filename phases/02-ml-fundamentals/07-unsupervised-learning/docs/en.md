# Unsupervised Learning

> No labels, no teacher. The algorithm finds structure on its own.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1 (Norms & Distances, Probability & Distributions), Phase 2 Lessons [1](../../01-what-is-machine-learning/docs/en.md)-[6](../../06-knn-and-distances/docs/en.md)
**Time:** ~90 minutes

## Learning Objectives

- Implement K-Means, DBSCAN, and Gaussian Mixture Models from scratch and compare their clustering behavior
- Evaluate cluster quality using the silhouette score and the elbow method to select the optimal K
- Explain when DBSCAN outperforms K-Means and identify which algorithm handles non-spherical clusters and outliers
- Build an anomaly detection pipeline using clustering methods to flag points that deviate from normal patterns

## The Problem

Every ML lesson so far has assumed labeled data: "here is an input, here is the correct output." In the real world, labels are expensive. A hospital has millions of patient records but no one has manually tagged each one with a disease category. An e-commerce site has millions of user sessions but no one has hand-labeled customer segments. A security team has network logs but nobody has flagged every anomaly.

Unsupervised learning finds patterns without being told what to look for. It groups similar data points, discovers hidden structures, and surfaces anomalies. If supervised learning is learning from a textbook with an answer key, unsupervised learning is staring at raw data until the patterns reveal themselves.

The catch: without labels, you cannot directly measure "right" or "wrong." You need different tools to evaluate whether the structure your algorithm found is meaningful.

[Lesson 1](../../01-what-is-machine-learning/docs/en.md) split unsupervised learning into two halves: dimensionality reduction and clustering. You already built PCA, t-SNE, and UMAP in [Phase 1 Lesson 10](../../../01-math-foundations/10-dimensionality-reduction/docs/en.md); this lesson builds the clustering half, which often runs after PCA to avoid the curse of dimensionality from [Lesson 6](../../06-knn-and-distances/docs/en.md).

## The Concept

### Clustering: Grouping Similar Things Together

Clustering assigns each data point to a group (cluster) so that points within the same group are more similar to each other than to points in other groups. The question is always: what does "similar" mean?

```mermaid
flowchart LR
    A[Raw Data] --> B{Choose Method}
    B --> C[K-Means]
    B --> D[DBSCAN]
    B --> E[Hierarchical]
    B --> F[GMM]
    C --> G[Flat, spherical clusters]
    D --> H[Arbitrary shapes, noise detection]
    E --> I[Tree of nested clusters]
    F --> J[Soft assignments, elliptical clusters]
```

### K-Means: The Workhorse

K-Means partitions data into exactly K clusters. Each cluster has a centroid (its center of mass), and every point belongs to the nearest centroid.

Lloyd's algorithm:

1. Pick K random points as initial centroids
2. Assign each data point to the nearest centroid
3. Recompute each centroid as the mean of its assigned points
4. Repeat steps 2-3 until assignments stop changing

The objective function (inertia) measures the total squared distance from each point to its assigned centroid. K-Means minimizes this, but only finds a local minimum. Different initializations can give different results.

Trace one iteration on four 1D points `[1, 2, 8, 10]` with $K = 2$ and initial centroids `c_0 = 1, c_1 = 2`:
- **Assign:** `1` goes to `c_0`; `2, 8, 10` are closer to `c_1` (`{1}` and `{2, 8, 10}`).
- **Update:** new centroids are `c_0 = 1.0` and `c_1 = (2 + 8 + 10) / 3 = 6.67`.
- **Next pass:** `1, 2` are closer to `1.0` and `8, 10` are closer to `6.67`, moving centroids to `1.5` and `9.0` (converged).

### Choosing K

Two standard methods:

**Elbow method:** Run K-Means for $K = 1, 2, 3, \ldots, n$. Plot inertia vs K. Look for the "elbow" where adding more clusters stops reducing inertia significantly.

**Silhouette score:** For each point, measure mean distance to its own cluster ($a$) versus the nearest other cluster ($b$). The score is $(b - a) / \max(a, b)$, ranging from `-1` (wrong cluster) to `+1` (well-clustered). For point `1` in our converged clusters `{1, 2}` and `{8, 10}`, $a = 1.0$ (distance to `2`) and $b = (7 + 9)/2 = 8.0$, giving $(8 - 1)/8 = 0.875$.

### DBSCAN: Density-Based Clustering

K-Means assumes clusters are spherical and requires you to pick K upfront. DBSCAN makes neither assumption. It finds clusters as dense regions separated by sparse regions.

Two parameters:
- **eps**: the radius of a neighborhood
- **min_samples**: the minimum number of points needed to form a dense region

Three types of points:
- **Core point**: has at least min_samples points within eps distance
- **Border point**: within eps of a core point but not itself a core point
- **Noise point**: neither core nor border. These are outliers.

DBSCAN connects core points that are within eps of each other into the same cluster. Border points join the cluster of a nearby core point. Noise points belong to no cluster.

Strengths: finds clusters of any shape, automatically determines the number of clusters, identifies outliers. Weakness: struggles with clusters of varying densities.

### Hierarchical Clustering

Builds a tree (dendrogram) of nested clusters.

Agglomerative (bottom-up):
1. Start with each point as its own cluster
2. Merge the two closest clusters
3. Repeat until only one cluster remains
4. Cut the dendrogram at the desired level to get K clusters

The "closeness" between clusters can be measured as:
- **Single linkage**: minimum distance between any two points in the two clusters
- **Complete linkage**: maximum distance between any two points
- **Average linkage**: average distance between all pairs
- **Ward's method**: the merge that causes the smallest increase in total within-cluster variance

### Gaussian Mixture Models (GMM)

K-Means gives hard assignments: each point belongs to exactly one cluster. GMM gives soft assignments: each point has a probability (responsibility) of belonging to each of $K$ Gaussian components with mixing weights $\pi_j$, means $\mu_j$, and covariances $\Sigma_j$.

The Expectation-Maximization (EM) algorithm alternates between two steps:

```math
\begin{aligned}
\text{E-step:} \quad & \gamma_{ij} = \frac{\pi_j \, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}{\sum_{m=1}^{K} \pi_m \, \mathcal{N}(x_i \mid \mu_m, \Sigma_m)} \\[6pt]
\text{M-step:} \quad & N_j = \sum_{i=1}^{n} \gamma_{ij}, \quad \pi_j = \frac{N_j}{n}, \quad \mu_j = \frac{1}{N_j} \sum_{i=1}^{n} \gamma_{ij} x_i
\end{aligned}
```

With full covariance matrices $\Sigma_j$ (as in `GaussianMixture(covariance_type="full")`), GMM models elliptical and overlapping clusters. For clarity, our from-scratch implementation below uses a single scalar (isotropic) variance per cluster.

### When to Use Which

| Method | Best for | Avoid when |
|--------|----------|------------|
| K-Means | Large datasets, spherical clusters, known K | Irregular shapes, outliers present |
| DBSCAN | Unknown K, arbitrary shapes, outlier detection | Varying densities, very high dimensions |
| Hierarchical | Small datasets, need dendrogram, unknown K | Large datasets ($O(n^2)$ memory) |
| GMM | Overlapping clusters, soft assignments needed | Very large datasets, too many dimensions |

### Anomaly Detection Preview

Clustering also provides a quick anomaly signal: points far from every K-Means centroid, labeled `-1` (noise) by DBSCAN, or assigned near-zero probability by a GMM are outlier candidates. [Lesson 16](../../16-anomaly-detection/docs/en.md) covers dedicated anomaly detection methods (Isolation Forest, LOF, Z-score, IQR) in full.

```figure
kmeans-step
```

## Build It

The complete runnable implementations (including data generators, silhouette scoring, and Ward hierarchical clustering) live in `code/clustering.py` and the TypeScript port `code/clustering.ts` (`npx tsx code/clustering.ts`). Below are the three core loops.

### Step 1: K-Means assign-and-update loop

```python
def kmeans(data, k, max_iterations=100, seed=42):
    random.seed(seed)
    centroids = random.sample(data, k)
    for _ in range(max_iterations):
        clusters = [[] for _ in range(k)]
        assignments = []
        for point in data:
            nearest = min(range(k), key=lambda c: euclidean_distance(point, centroids[c]))
            clusters[nearest].append(point)
            assignments.append(nearest)
        new_centroids = [
            [sum(p[j] for p in cl) / len(cl) for j in range(len(data[0]))]
            if cl else random.choice(data)
            for cl in clusters
        ]
        if all(euclidean_distance(a, b) < 1e-6 for a, b in zip(centroids, new_centroids)):
            break
        centroids = new_centroids
    return assignments, centroids
```

### Step 2: DBSCAN density expansion

When a point has at least `min_samples` neighbors within `eps`, it becomes a core point and expands the cluster via breadth-first search:

```python
def dbscan(data, eps, min_samples):
    n, labels, visited, cluster_id = len(data), [-1] * len(data), [False] * len(data), 0
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        neighbors = [j for j in range(n) if euclidean_distance(data[i], data[j]) <= eps]
        if len(neighbors) < min_samples:
            continue
        labels[i] = cluster_id
        queue = [j for j in neighbors if j != i]
        for q in queue:
            if not visited[q]:
                visited[q] = True
                q_nbs = [j for j in range(n) if euclidean_distance(data[q], data[j]) <= eps]
                if len(q_nbs) >= min_samples:
                    queue.extend(nb for nb in q_nbs if nb not in queue)
            if labels[q] == -1:
                labels[q] = cluster_id
        cluster_id += 1
    return labels
```

### Step 3: GMM E-step and M-step (isotropic variance)

Each EM iteration computes responsibilities $\gamma_{ij}$ from the weighted Gaussian PDFs, then updates mixing weights, means, and scalar variances:

```python
# E-step: responsibilities[i][j] = P(cluster j | x_i)
responsibilities = []
for x in data:
    probs = [weights[j] * gaussian_pdf(x, means[j], variances[j]) for j in range(k)]
    total = sum(probs) or 1e-300
    responsibilities.append([p / total for p in probs])

# M-step: weighted average for each component j
for j in range(k):
    r_sum = sum(responsibilities[i][j] for i in range(n))
    weights[j] = r_sum / n
    means[j] = [
        sum(responsibilities[i][j] * data[i][dim] for i in range(n)) / r_sum
        for dim in range(d)
    ]
    variances[j] = max(1e-6, sum(
        responsibilities[i][j] * sum((data[i][dim] - means[j][dim]) ** 2 for dim in range(d))
        for i in range(n)
    ) / (r_sum * d))
```

### Expected Output

Run `python code/clustering.py` on 3 Gaussian blobs centered at `(2, 2)`, `(8, 3)`, and `(5, 8)`:

```text
=== Elbow & Silhouette ===
  K=1: inertia=2127.55
  K=2: inertia=1031.04 | silhouette=0.5479
  K=3: inertia= 190.22 | silhouette=0.7541   <-- clear elbow & peak silhouette
  K=4: inertia= 158.49 | silhouette=0.6137

=== K-Means vs DBSCAN vs GMM (3 blobs) ===
  K-Means: converged iter 4 | centroids [[5.0, 8.05], [2.12, 1.98], [8.11, 3.16]] | sil=0.7541
  DBSCAN:  found 3 clusters, 0 noise points (and flagged all 3 injected outliers)
  GMM:     converged iter 9 | weights [0.333, 0.333, 0.333] | sil=0.7541
```

Both inertia (sharp bend at $K=3$) and silhouette score (peaking at `0.7541`) identify the true cluster count without seeing a single label.

## Use It

With scikit-learn, the same algorithms are one-liners:

```python
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score as sklearn_silhouette

km = KMeans(n_clusters=3, random_state=42).fit(data)
db = DBSCAN(eps=1.5, min_samples=5).fit(data)
agg = AgglomerativeClustering(n_clusters=3).fit(data)
gmm_model = GaussianMixture(n_components=3, random_state=42).fit(data)
```

The from-scratch versions show you exactly what these libraries compute. K-Means iterates between assigning and recomputing. DBSCAN grows clusters from dense seeds. GMM alternates between expectation and maximization. The library versions add numerical stability, smarter initialization (K-Means++), and GPU acceleration, but the core logic is the same.

## Ship It

This lesson produces:
- `outputs/skill-clustering-guide.md` - a decision guide for selecting and evaluating clustering methods
- `code/clustering.py` - from-scratch K-Means, DBSCAN, GMM, and Ward hierarchical clustering
- `code/clustering.ts` - TypeScript port (`npx tsx code/clustering.ts`)

## Exercises

1. Implement K-Means++ initialization: instead of picking random centroids, pick the first randomly and each subsequent centroid with probability proportional to its squared distance from the nearest existing centroid. Compare convergence speed to random initialization.
2. Add hierarchical agglomerative clustering to the code. Implement Ward's linkage and produce a dendrogram (as a nested list of merges). Cut it at different levels and compare to K-Means results.
3. Build a simple anomaly detection pipeline: run DBSCAN and GMM on the same data, flag points that both methods agree are outliers (noise in DBSCAN, low probability in GMM). Measure the overlap and discuss when the methods disagree.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Clustering | "Grouping similar things" | Partitioning data into subsets where within-group similarity exceeds between-group similarity, measured by a specific distance metric |
| Centroid | "The center of a cluster" | The mean of all points assigned to a cluster; used by K-Means as the cluster representative |
| Inertia | "How tight the clusters are" | Sum of squared distances from each point to its assigned centroid; lower is tighter |
| Silhouette score | "How well-separated clusters are" | For each point, $(b - a) / \max(a, b)$ where $a$ is mean intra-cluster distance and $b$ is mean nearest-cluster distance |
| Core point | "A point in a dense region" | A point with at least min_samples neighbors within eps distance, in DBSCAN |
| EM algorithm | "Soft K-Means" | Expectation-Maximization: iteratively compute membership probabilities (E-step) and update distribution parameters (M-step) |
| Dendrogram | "A tree of clusters" | A tree diagram showing the order and distance at which clusters were merged in hierarchical clustering |
| Anomaly | "An outlier" | A data point that does not conform to the expected pattern, identified as noise by DBSCAN or low-probability by GMM |

## Further Reading

- [Stanford CS229 - Unsupervised Learning](https://cs229.stanford.edu/notes2022fall/main_notes.pdf) - Andrew Ng's lecture notes on clustering and EM
- [scikit-learn Clustering Guide](https://scikit-learn.org/stable/modules/clustering.html) - practical comparison of all clustering algorithms with visual examples
- [DBSCAN original paper (Ester et al., 1996)](https://www.aaai.org/Papers/KDD/1996/KDD96-037.pdf) - the paper that introduced density-based clustering
