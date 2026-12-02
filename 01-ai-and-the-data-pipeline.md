# Week 1 — AI, Machine Learning, and the Data Pipeline

**Syllabus placement:** Module 1 (Weeks 1–2): What is AI? General pipeline; structured datasets including vegetable-market expenditure and iris flowers. **Note:** Week assignments are editorial, not a verified video breakdown.

## Learning goals

By the end, explain the difference between AI, ML, and data science; identify what is a feature versus a label; turn a real question into a prediction or discovery task; and describe how data collection, preprocessing, evaluation and deployment form a connected system.

## 1. Artificial intelligence, machine learning, and data science

- **Artificial intelligence (AI):** an umbrella term for systems performing tasks associated with intelligence, such as perception, planning, language and decision-making. Not every AI system learns from data: a hand-crafted rule-based system may also be AI.
- **Machine learning (ML):** techniques that infer useful patterns or predictive rules from data or interaction, rather than requiring a human to specify every rule.
- **Data science:** the discipline of asking questions with data, collecting and cleaning evidence, analyzing uncertainty, and communicating decisions. An ML model may be one component; a dashboard or statistical test may be a better answer in some situations.

A model is usually a parameterized function `f(x; θ)` mapping inputs `x` to a prediction. **Learning** means selecting model parameters or rules based on evidence and a criterion, such as minimizing prediction error. A model that merely memorizes historical cases may fail on new ones, so the quality of the test matters.

### Examples of tasks

| Question | Input/features `X` | Target `y` | Problem type |
|---|---|---|---|
| Will a customer renew a subscription? | Activity, billing history | Renew / not renew | Binary classification |
| How much will next month's electricity cost? | Usage, weather, tariffs | Rupee amount | Regression |
| Which flowers have similar characteristics? | Petal/sepal measurements | None supplied | Clustering |
| Which route should a robot try next? | Sensor readings, map | Rewards/feedback from actions | Sequential decision-making |

**Crucial distinction:** a feature is information available **at prediction time**; a label is the answer the model is trying to learn or predict. A spreadsheet can contain many columns, but not all should be used as features.

## 2. The end-to-end pipeline

```text
Problem definition
    ↓
Data collection → Data quality/privacy checks
    ↓
Cleaning → Representation/feature engineering
    ↓
Split data into training / validation / test
    ↓
Select baseline → Train candidate models
    ↓
Evaluate on unseen data + error analysis
    ↓
Deployment / decision process
    ↓
Monitoring → new evidence → reassessment
```

1. **Define the decision:** What outcome matters? What is the cost of a mistake? Is a predictive model even necessary?
2. **Collect representative data:** Consider source, time range, missing cases, consent/permissions and whether the data matches the intended population.
3. **Clean:** Resolve missing values, duplicates, inconsistent units and obvious entry errors. Cleaning rules should not covertly use future information.
4. **Represent:** Convert raw observations into a numerical or categorical form suitable for the algorithm.
5. **Split:** Hold out data for evaluation. When observations depend on time or belong to the same person, use an appropriate chronological or grouped split rather than blindly shuffling.
6. **Build a baseline:** Compare against simple rules, for example always predicting the majority class.
7. **Fit and validate:** Use training data to learn and validation data to select a model or tune its settings.
8. **Test honestly:** Measure generalization on a final unseen test set and inspect errors across relevant groups and conditions.
9. **Use and monitor:** Data and real-world conditions change; a model that was accurate in a classroom demo may deteriorate later.

**Data leakage** occurs when a feature, preprocessing step or evaluation procedure reveals information that would not be available when predictions are made. Example: using the *final invoice total* to predict the value of a basket **before checkout**. Good test accuracy produced by leakage is not evidence of real predictive ability.

## 3. Structured data: vegetable-market expenditure

Suppose each row represents one shopping trip:

| Trip | Tomatoes (kg) | Potatoes (kg) | Onions (kg) | Total bill (₹) |
|---|---:|---:|---:|---:|
| A | 2 | 1 | 1 | 160 |
| B | 1 | 3 | 2 | 220 |
| C | 0 | 2 | 1 | 95 |
| D | 3 | 0 | 2 | 205 |

If the task is **predicting the total bill**, the first three quantities can be input features, and the bill is the target. A simplistic linear model could be

$$
\widehat{b}=\beta_0+\beta_1t+\beta_2p+\beta_3o.
$$

Here `β₀` is an intercept and each coefficient estimates a change in predicted bill per extra kilogram, holding the other quantities fixed. If actual unit prices are known, a direct arithmetic calculation is preferable to ML. Model sophistication should follow the problem, not precede it.

**Potential traps:** Prices vary across dates; discount policies alter totals; quantities might be measured in grams in some rows; and a store identifier can capture location-specific effects. If price changes seasonally, random train/test splitting may overestimate future performance.

## 4. Structured data: the iris dataset

The classic iris dataset describes flowers through four numerical measurements: sepal length, sepal width, petal length and petal width. A common supervised task is to predict flower species from these four features.

- **Observation:** one flower (one row).
- **Feature vector:** `[sepal_length, sepal_width, petal_length, petal_width]`.
- **Target/label:** the species name.
- **Feature matrix:** `X ∈ R^(n×4)` for `n` flowers; target vector `y` has `n` entries.

The task might instead be **unsupervised**: hide species labels and discover groups of measurements. Those groups do not have to correspond one-to-one with botanical species. That difference is central to Week 3.

## 5. Feature engineering and measurement

A feature is not simply a spreadsheet column: it represents a modelling decision. Relevant choices include:

- **Unit and scale:** distances computed from grams and kilograms without conversion are meaningless. Large-scale numerical features may dominate Euclidean distances.
- **Missingness:** no value might mean unknown, not zero. Imputation must be estimated from training data only.
- **Encoding:** categories such as payment method are not naturally ordered. One-hot encoding is often preferable to arbitrary integer codes.
- **Derived variables:** `price_per_kg = total_cost / kilograms` could be useful for analysis, but would cause leakage if total cost is the label being predicted.
- **Granularity:** individual item, whole trip, customer, or store-day? Each answers a different question.

### Worked reasoning example

**Task:** Predict whether tomorrow's vegetable sales will exceed ₹10,000.

1. Available before tomorrow: previous sales, day of week, scheduled promotions, weather forecast.
2. Not available: tomorrow's final transaction log or actual end-of-day revenue.
3. Target: `1` if revenue > ₹10,000, else `0`.
4. Baseline: predict the majority class or repeat the outcome from the previous matching weekday.
5. Evaluation: train on earlier dates; test on subsequent dates. This protects against inadvertently using the future to predict the past.

## 6. Core distinctions to remember

- **Correlation is not causation.** Models identifying associations do not automatically tell us what happens if we intervene.
- **Training performance is not deployment performance.** The objective is to work on future, unseen data.
- **More data is not always better.** Duplicate, biased or mislabeled data can be worse than a smaller, representative sample.
- **Problem formulation matters.** Classification versus regression changes the model, metric and interpretation.

## Practice questions

1. A model predicts examination marks from attendance, hours spent studying and the **final reported examination grade**. Identify the leakage and fix the design.
2. In the iris dataset, explain the difference between a feature, a sample and a label.
3. A retailer asks for an AI system to compute `quantity × known price` for each item. Do they need ML?
4. Why might a chronological train/test split outperform random splitting for forecasting market sales?
5. Give one situation in which missing data should not be replaced with zero.

<details>
<summary>Answer sketches</summary>

1. The final grade is effectively an answer or derivative of the target; drop it. Use only earlier available information.
2. Feature: a measured dimension; sample: one flower; label: species.
3. No; straightforward deterministic calculation is appropriate.
4. It more realistically simulates predicting future observations and avoids learning future-specific trends.
5. Missing income or missing temperature is unknown, not necessarily 0.
</details>

**Takeaway:** Model quality begins with a trustworthy question and dataset, not the choice of an advanced algorithm.
