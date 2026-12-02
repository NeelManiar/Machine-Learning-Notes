# Week 5 — K-Nearest Neighbours, Decision Trees, and Evaluation

**Syllabus placement:** Module 3 (Weeks 5–6): supervised learning, KNN, decision trees, training error and performance measures. The week title is editorial.

## Learning goals

Classify a point by KNN, explain the effect of K and distance scaling, follow a decision-tree split, calculate classification metrics from a confusion matrix, and reason about overfitting and leakage.

## 1. Supervised learning recap

We observe training pairs `(x_i, y_i)` and aim to predict `y` for a future input `x` without seeing the correct label. The key distinctions:

- **Parameters:** values learned from training data (e.g. tree splits or neural weights).
- **Hyperparameters:** settings chosen before/during experimentation (e.g. `K` in KNN or maximum tree depth).
- **Training set:** fit the model.
- **Validation set:** choose hyperparameters/model family.
- **Test set:** evaluate the selected system after decisions are fixed.

## 2. K-nearest neighbours (KNN)

KNN is a simple **instance-based** method: training mainly means retaining labelled examples. For a new input, compute distances to examples and predict from the nearest `K` labels.

### KNN classification procedure

1. Represent each input as a feature vector.
2. Choose a suitable distance metric and feature preprocessing.
3. Compute distances between the new vector and training vectors.
4. Retrieve the closest `K` training examples.
5. Predict the most common class, using a defined tie-breaking rule.

A common Euclidean distance is `d(x,z)=sqrt(sum_j(x_j-z_j)^2)`. Alternatives may be better for categorical data or high-dimensional sparse text. For normalized TF–IDF vectors, cosine similarity is often informative.

### Worked example

Training data on a number line:

| Position | Class |
|---:|---|
| 1 | A |
| 2 | A |
| 5 | B |
| 6 | B |
| 9 | A |

Predict the class at position `x=4`:

Distances: from `5` is `1` (B); from `2` is `2` (A); from `6` is `2` (B); from `1` is `3` (A); from `9` is `5` (A).

- `K=1`: predict B.
- `K=3`: nearest labels B, A, B -> predict B.
- `K=5`: three A and two B -> predict A.

**Interpretation:** K controls smoothness. Very small K can follow noisy examples; very large K can wash out local structure or collapse toward the majority class.

### KNN limitations

- Prediction can be slow with many stored observations if no efficient index or approximation is used.
- Distance calculations degrade in very high-dimensional spaces; this is one aspect of the *curse of dimensionality*.
- Feature scaling is essential when units differ.
- Irrelevant features can dominate distance and harm prediction.
- Class imbalance and ties require care.

## 3. Decision trees

A decision tree predicts by recursively asking questions about features. Each internal node is a test, branches represent results, and leaves hold a prediction or class distribution.

```text
             Petal length ≤ 2.5?
                    /      \
                  yes       no
                  /          \
             Species A    Petal width ≤ 1.7?
                               /     \
                              yes     no
                              B        C
```

This **illustrative tree** is not a verified tree from the IITM lectures or a fitted exact iris model.

### How does a tree choose a split?

A classification tree often measures how impure the labels are at a node.

For class probabilities `p_k`, **Gini impurity** is

$$
G=1-\sum_{k=1}^{C}p_k^2.
$$

- Pure node: all points same class -> `G = 0`.
- Equal mix of two classes -> `G = 1 - (1/2)^2 - (1/2)^2 = 0.5`.

For candidate split `S` into left and right children, weighted impurity is

$$
G_{\text{after}}=\frac{n_L}{n}G_L+\frac{n_R}{n}G_R.
$$

The tree prefers splits that **reduce** impurity. Other algorithms use entropy/information gain or regression losses, so Gini is not the only possible criterion.

### Worked Gini example

Parent node has six labels: four A, two B.

$$
G_{parent}=1-(4/6)^2-(2/6)^2=4/9\approx0.444.
$$

Suppose a split makes left child `(3 A, 0 B)` and right child `(1 A, 2 B)`.

- Left impurity `0`.
- Right impurity `1-(1/3)^2-(2/3)^2=4/9`.
- Weighted impurity `3/6 × 0 + 3/6 × 4/9 = 2/9 ≈ 0.222`.
- Reduction `4/9 − 2/9 = 2/9 ≈ 0.222`.

This split improves purity compared with the unsplit parent.

### Why trees overfit

A deep tree can memorize small irregularities in the training set. Controls include maximum depth, minimum samples per leaf, pruning and cross-validation. A shallow tree is simpler but may underfit meaningful patterns.

## 4. Generalization, bias and variance (intuition)

- **Underfitting:** model too inflexible to represent the important pattern. Both training and validation error may be high.
- **Overfitting:** model follows training-specific noise. Training error is low but validation/test error is poor.
- **Bias–variance trade-off:** overly restrictive choices can have systematic errors; overly flexible models can be sensitive to changes in training data. Real systems can have both high bias and high variance depending on conditions.

The practical remedy is not simply “use a bigger model.” Improve data quality, use appropriate validation, tune complexity and inspect error patterns.

## 5. Confusion matrix and performance measures

Consider a binary classifier. Define **positive** as the event of interest.

| | Predicted positive | Predicted negative |
|---|---:|---:|
| Actually positive | TP (true positive) | FN (false negative) |
| Actually negative | FP (false positive) | TN (true negative) |

Metrics:

$$
\operatorname{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN},
$$
$$
\operatorname{Precision}=\frac{TP}{TP+FP},\qquad
\operatorname{Recall}=\frac{TP}{TP+FN},
$$
$$
F_1=\frac{2PR}{P+R}
\quad\text{(when denominator is nonzero)}.
$$

**Precision:** when the system predicts positive, how often is that prediction correct?

**Recall:** of the actual positive instances, how many were found?

### Worked evaluation

Suppose a spam classifier yields `TP=30`, `FP=10`, `FN=20`, `TN=140`.

- Total examples: `200`.
- Accuracy: `(30+140)/200 = 0.85`.
- Precision: `30/(30+10) = 0.75`.
- Recall: `30/(30+20) = 0.60`.
- F1: `2×0.75×0.60/(0.75+0.60) ≈ 0.667`.

It is **85% accurate**, but detects only **60% of actual spam**. Whether that is acceptable depends on costs: wrongly discarding important email is costly, but missing malicious spam can also be harmful.

### Class imbalance trap

If 99% of messages are legitimate, a model that always predicts “not spam” scores **99% accuracy** while detecting no spam. Accuracy alone is a poor indicator when the positive class is rare or costs are unequal.

## 6. What is a fair comparison?

To compare KNN and a decision tree, keep the same appropriate data split, compatible preprocessing, metric and evaluation protocol. Tune each method using only training/validation data—not the test set. If you repeatedly inspect the test set to decide what to change, it ceases to be a clean final test.

For group-dependent data (several records per person), split by person; for future forecasting, split by time. Simple random splits are not universally valid.

## 7. Applications and failure modes

| Method | Where a baseline can help | Typical failure |
|---|---|---|
| KNN | Small tabular datasets, similar-example matching | Sensitive to scaling, noise and irrelevant features |
| Decision tree | Interpretable rule-style tabular predictions | Overfitting from deep trees; unstable splits |
| Majority-class baseline | Set a minimum bar for classification | Completely ignores minority cases |

Explainability is relative: a single small tree can be inspected, but a large tree may be difficult to interpret, and an easily stated rule is not proof of fairness or causation.

## Practice questions

1. For the one-dimensional KNN dataset above, compute `K=1`, `K=3` and `K=5` predictions at `x=4`.
2. Why can a tree reach 100% training accuracy but poor test accuracy?
3. A classifier has TP=20, FP=5, FN=30, TN=145. Compute precision, recall, accuracy.
4. Why must a scaler be fitted only on training data?
5. Explain when recall might matter more than precision, and when the opposite might hold.

<details><summary>Answer sketches</summary>

1. B, B, A (using the specified nearest-neighbour ordering).
2. It can split until training observations/noise are memorized.
3. Precision `20/25=0.8`; recall `20/50=0.4`; accuracy `(20+145)/200=0.825`.
4. Fitting on test data leaks information into preprocessing and biases evaluation.
5. Missing a serious condition may make recall critical; falsely classifying legitimate messages as spam can make precision important. Actual thresholds depend on consequences.
</details>

**Coding extension:** [`examples/knn_demo.py`](../examples/knn_demo.py) implements a small nearest-neighbour classifier from scratch.
