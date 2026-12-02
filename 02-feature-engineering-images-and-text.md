# Week 2 — How Machines Represent Images and Text

**Syllabus placement:** Module 1 (Weeks 1–2): unstructured observations, handwritten-digit image pixels, and email features based on word counts and TF–IDF. The division into a separate Week 2 chapter is editorial.

## Learning goals

Represent images as arrays and text as numerical vectors; distinguish raw observations from engineered features; work through a TF–IDF example; understand the trade-off between useful representation and lost information.

## 1. Why representation matters

Computers ultimately manipulate structured representations. A photo, a message or a recording may be intuitive to humans, but an algorithm needs a finite, consistent input structure.

**Feature engineering** is the process of transforming observations into features that make a task tractable. It is not guaranteed to improve the result: a poorly chosen transformation can discard essential information or introduce misleading correlations.

## 2. Images as pixels

A grayscale image is commonly represented as a matrix `I ∈ R^(H×W)`. The entry `I[r,c]` is the intensity at row `r`, column `c`. For a common 8-bit grayscale format, intensities range from `0` (black) to `255` (white); note that other image conventions exist. A colour RGB image has three channels, often represented by `H × W × 3` values.

Example of a **tiny 3 × 3** image:

```text
[  0,   0,   0 ]
[  0, 255,   0 ]
[  0,   0,   0 ]
```

Flattening row by row yields the vector:

`[0, 0, 0, 0, 255, 0, 0, 0, 0]`.

A model trained on `28 × 28` grayscale handwritten digits could receive **784 pixel features per image**. The label might be a digit from 0 to 9. The flattened representation is simple, but it loses explicit local geometry: adjacent pixels are no longer visually grouped for the algorithm. Convolutional networks address aspects of this by incorporating local patterns and shared filters.

### Normalization

Converting an 8-bit pixel to `x = pixel / 255` places values in `[0, 1]`, which can improve numerical conditioning for some models. Normalization does not automatically correct rotation, lighting, slant or mismatch between training and real inputs.

### Image-specific challenges

- **Translation:** A digit shifted two pixels can appear very different under naive pixel-by-pixel comparison.
- **Rotation and scale:** A model trained on upright, centered digits may fail on angled writing.
- **Background:** Borders or watermarks can become accidental shortcuts if correlated with labels.
- **Dataset leakage:** Near-duplicate versions of the same original image should not be scattered across train and test sets.

## 3. Text cannot be fed directly into a simple numeric model

A straightforward baseline is **bag of words** (BoW): pick a vocabulary and count how often each term occurs in each document. Word order is ignored.

Consider three tiny messages:

- `D1`: `data science science`
- `D2`: `data learning`
- `D3`: `science learning`

Choose vocabulary `[data, science, learning]`.

| Document | data | science | learning |
|---|---:|---:|---:|
| D1 | 1 | 2 | 0 |
| D2 | 1 | 0 | 1 |
| D3 | 0 | 1 | 1 |

Each row is a numeric feature vector. A spam classifier might similarly use indicators for suspicious phrases, but naive word counts also count innocent uses. The model needs examples and an evaluation process to distinguish useful signals.

## 4. Term frequency and inverse document frequency

Frequent terms within a document may characterize its content. However, terms occurring in **every document** are often less discriminative. TF–IDF reweights term counts using corpus-wide rarity.

One common (unsmoothed) formulation is

$$
\operatorname{tfidf}(t,d)
=\operatorname{tf}(t,d)\log\left(\frac{N}{\operatorname{df}(t)}\right),
$$

where:
- `tf(t,d)`: number of occurrences of term `t` in document `d` (other TF definitions exist),
- `N`: total number of documents in the **training corpus**,
- `df(t)`: number of documents containing term `t`.

For the example, `N = 3`. `data`, `science` and `learning` each appear in two documents, so each has `idf = ln(3/2) ≈ 0.405`.

Thus for `D1`, with raw counts, the weighted vector is approximately `[0.405, 0.811, 0]`.

This simplified formula helps explain the principle. **Libraries often use different smoothing, sublinear TF, normalization and tokenization defaults**, so their numbers may differ. For instance, scikit-learn's default smoothed IDF is `log((1 + N)/(1 + df)) + 1` and the resulting vectors are usually L2-normalized.

### Why corpus boundaries matter

If you fit the vocabulary and IDF statistics on all messages before splitting data, information from the test documents can leak into training. Instead, **fit the vectorizer on training text only**, then transform validation/test messages with the learned vocabulary and weights.

## 5. Important choices in text preprocessing

- **Tokenization:** Define words or subwords. `don't` might be handled differently depending on the tokenizer.
- **Case-folding:** `AI` and `ai` may be unified, but case can sometimes carry information.
- **Punctuation:** Removing punctuation can erase sentiment or meaning, e.g. `!`, `?`.
- **Stop words:** Words such as `the` occur often, but removing `not` may reverse the meaning of a sentence.
- **Vocabulary size:** Rare words can make feature vectors sparse and noisy; eliminating them can also lose useful signals.
- **N-grams:** A two-word sequence like `not good` preserves a little order ignored by single-word counts.

**Sparse vectors:** Most documents use only a small fraction of all possible words. Storing zeros explicitly is wasteful, so text pipelines often use sparse matrix representations.

## 6. Different tasks need different representations

| Task | Baseline representation | Limitation |
|---|---|---|
| Handwritten-digit recognition | Normalized pixels | Sensitive to shifts and rotations |
| Email topic classification | Bag-of-words counts | Ignores word order and context |
| Email spam detection | TF–IDF + classifier | Can miss deliberate paraphrases |
| Similar-document search | TF–IDF + cosine similarity | Misses semantic similarity between synonyms |
| Object localization in images | Pixel-based features | Position needs to be learned explicitly |

Modern learned representations such as neural embeddings can capture richer patterns, but they come with additional cost and their own limitations. Start with a clear baseline and examine its errors.

## 7. Similarity: Euclidean distance versus cosine similarity

For vectors `a` and `b`, Euclidean distance is

$$
d(a,b)=\sqrt{\sum_j(a_j-b_j)^2}.
$$

Cosine similarity is

$$
\cos(\theta)=\frac{a\cdot b}{\lVert a\rVert_2\lVert b\rVert_2},
$$

provided both vectors are nonzero. Cosine similarity measures direction rather than raw magnitude. For document vectors it can reduce the effect of document length; however, it does not repair a poorly constructed vocabulary.

## 8. Worked example: comparing messages

Let `A = [1,1,0]` and `B = [2,2,0]`. Their cosine similarity is `1` because they point in the same direction, while their Euclidean distance is `√2`. Thus two documents with proportional term frequencies can appear identical by cosine similarity even though one is longer. Whether that is desirable depends on the task.

## Practice questions

1. How many features does a flattened RGB image of size `32 × 32` contain?
2. If a term occurs in every document, what IDF does the unsmoothed formula assign it?
3. Why should IDF statistics be learned from the training split only?
4. Does a bag-of-words model distinguish `dog bites man` from `man bites dog`?
5. Compare cosine similarity and Euclidean distance for two proportional nonzero vectors.

<details><summary>Answer sketches</summary>

1. `32 × 32 × 3 = 3072` scalar values.
2. `ln(N/N) = 0`.
3. To avoid test-set leakage and simulate genuine unseen input.
4. No, if both contain identical token counts. N-grams or models with sequence awareness can help.
5. Cosine similarity is `1`; Euclidean distance is nonzero unless the vectors are equal.
</details>

**Coding extension:** See [`examples/tfidf_demo.py`](../examples/tfidf_demo.py) for a minimal implementation of the unsmoothed teaching formula.
