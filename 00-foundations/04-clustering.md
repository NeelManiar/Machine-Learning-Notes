# Week 4 — K-Means and Hierarchical Clustering

**Syllabus placement:** Module 2 (Weeks 3–4), covering K-means and hierarchical clustering.

## Learning goals

Execute K-means by hand; calculate Euclidean distance and within-cluster squared error; interpret centroids and linkage methods; choose and critique a cluster count; identify situations where clustering is misleading.

## 1. What clustering asks

Given unlabelled observations `x₁, ..., xₙ`, clustering attempts to organize them into groups according to similarity. There is **no single universal definition of a natural cluster**. The result depends on distance, feature scaling, chosen algorithm and hyperparameters.

### Distances and feature scaling

A common choice for numeric data is Euclidean distance:

$$
d(x,z)=\sqrt{\sum_{j=1}^{p}(x_j-z_j)^2}.
$$

Example: points `(1, 2)` and `(4, 6)` have distance `√(3²+4²)=5`.

But if one feature is measured in rupees and another in proportions, the first may dominate. Standardization can transform each feature approximately to `(x − training_mean)/training_standard_deviation`. **Fit all scaling on training data when clustering is part of a predictive pipeline.** Different scalings express different definitions of similarity; there is no universally neutral scale.

## 2. K-means: the central idea

Choose `K` group representatives (**centroids**) and assign each point to its closest centroid. Update each centroid to the arithmetic mean of its assigned points. Repeat until assignments/centroids stabilize or a stopping criterion is met.

### Objective

K-means seeks to reduce **within-cluster sum of squares**:

$$
J=\sum_{i=1}^n\lVert x_i-\mu_{c_i}\rVert_2^2,
$$

where `c_i` is the assigned cluster and `μ_{c_i}` its centroid. Standard K-means is sensitive to initialization and may settle on a **local optimum**; its alternating steps do not guarantee the globally smallest possible `J`.

### Algorithm

1. Choose `K` and initialize `K` centroids.
2. **Assignment step:** for each point, find its nearest centroid.
3. **Update step:** replace each centroid with the mean of points assigned to it.
4. Repeat until convergence or until a maximum number of iterations is reached.
5. If a cluster becomes empty, the implementation needs a defined policy, such as reinitializing that centroid.

### Worked one-dimensional example

Data: `[1, 2, 3, 10, 11, 12]`, `K=2`. Initialize centroids at `2` and `11`.

- Assignment: `1,2,3` join centroid `2`; `10,11,12` join centroid `11`.
- Update: means are `(1+2+3)/3=2` and `(10+11+12)/3=11`.
- Centroids are unchanged; the algorithm has converged.
- Sum of squared distances: `(1−2)²+(2−2)²+(3−2)²+(10−11)²+(11−11)²+(12−11)² = 4`.

Now initialize both centroids near 1 and 3: early assignments can differ, illustrating why initialization and multiple runs matter.

## 3. Choosing K

- **Domain considerations:** If groups correspond to operational categories you must act upon, the number of useful groups may come from the task.
- **Elbow method:** Plot within-cluster error for several K values. Error generally decreases as K grows; look for diminishing returns. The elbow is often ambiguous.
- **Silhouette score:** For each observation, compare average distance to its own cluster (`a`) with distance to the nearest other cluster (`b`):

$$
s=\frac{b-a}{\max(a,b)}.
$$

Values closer to `1` indicate relatively well-separated assignments; negative values suggest possible misassignment. The score reflects the chosen distance, and is not a universal declaration of meaningful clusters.

- **Stability:** Do the cluster assignments remain similar under new samples, reinitializations or modest feature changes?

### When K-means struggles

- Unequally sized or elongated groups; it implicitly prefers roughly compact, centroid-based clusters.
- Outliers: squared distances make distant points influential.
- Non-numeric categories and mixed data without appropriate representation.
- Different cluster densities or severe overlap.
- Meaningless units, skewed scales, or artifacts.

## 4. Hierarchical clustering

Instead of specifying only a flat partition, hierarchical methods construct a nested sequence of groupings. In **agglomerative clustering**, each observation begins as its own cluster; the two nearest clusters are merged repeatedly until one remains or a desired number is reached. **Divisive** hierarchical clustering starts with one group and splits it, but agglomerative approaches are especially common.

### Linkage: defining distance between clusters

Suppose groups `A` and `B` contain points. Their separation can be defined in several ways:

| Linkage | Definition | Typical tendency |
|---|---|---|
| Single | Smallest distance between any pair from A and B | Can form long chains |
| Complete | Largest pairwise distance | Favors tighter clusters |
| Average | Mean pairwise distance | Compromise between single and complete |
| Ward | Merge producing smallest increase in within-cluster squared error | Often compact clusters; usually Euclidean |

**Important:** choosing a different linkage can change the cluster hierarchy even when distances between individual points are fixed.

## 5. Dendrograms

A **dendrogram** is a tree diagram showing how groups merge. The merge height indicates dissimilarity under the chosen method, not necessarily physical distance in the original unit.

```text
Merge level
     ┌─────────────── all points ────────────────┐
     │                                            │
  {1,2,3}                                     {10,11,12}
  /   |  \                                      /  |   \
  1   2   3                                     10 11  12
```

For the simple 1-D dataset, the left and right sets separate naturally under many common linkages. But changing the metric or adding an outlier might change the merge pattern.

**Cutting the tree:** choose a horizontal cut through the dendrogram to obtain a flat set of clusters. A hierarchical tree lets you explore multiple resolutions without rerunning the basic agglomerative construction for each K (although computational costs and implementations vary).

## 6. K-means versus hierarchical clustering

| Question | K-means | Agglomerative hierarchical |
|---|---|---|
| Need K in advance? | Yes | Can build a tree first, cut later |
| Representative | Mean centroid | Linkage relationship |
| Typical scalability | Often more scalable for large datasets | Can be expensive in memory/time |
| Sensitivity | Initialization, scale, outliers | Distance, linkage, scale, outliers |
| Output | Flat cluster labels and centroids | Nested clustering tree, often flat labels |

Neither is objectively superior without defining the real task and how cluster usefulness will be checked.

## 7. Worked application: grouping customers

Suppose each customer has `monthly_visits` and `average_basket_value`. A cluster of high-frequency, low-spend customers might suggest one outreach strategy, while low-frequency, high-spend customers suggest another. However:

1. Income, access to transport or seasonality may explain differences.
2. The clustering algorithm has **not** discovered causal customer types.
3. A business decision should be evaluated separately—for example, with a properly designed experiment.
4. Clusters should not be treated as sensitive or fixed labels for individuals.

## 8. Practice questions

1. Run one K-means iteration on points `[0,2,8,10]`, K=2, initialized at 0 and 10.
2. Why can changing units from metres to millimetres affect clustering when other features remain unchanged?
3. Which linkage is most prone to joining clusters via a thin chain of intermediate points?
4. Does K-means objective generally increase or decrease after a valid assignment + mean update?
5. Can the silhouette score independently tell you whether customer segments are useful for a business decision?

<details><summary>Answer sketches</summary>

1. First group `[0,2]` -> centroid 1; second `[8,10]` -> centroid 9.
2. The relative numerical contribution to distance changes drastically.
3. Single linkage.
4. It cannot increase under the ideal standard updates with the same fixed assignments/Euclidean squared distance; convergence is to a local optimum.
5. No. It measures relative geometric separation, not downstream usefulness or fairness.
</details>

**Coding extension:** Run [`examples/kmeans_demo.py`](../examples/kmeans_demo.py) and try `k=3` or a bad initial centroid selection.
