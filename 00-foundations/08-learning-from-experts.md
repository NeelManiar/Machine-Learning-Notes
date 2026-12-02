# Week 8 — Learning Even When No Single Expert Is Reliable

**Syllabus placement:** Module 4 (Weeks 7–8): online learning with advice from friends and the question “how can one learn when no friend is good enough?” This chapter develops a standard weighted-expert approach as **supplementary explanation**, not a claim that this specific algorithm appeared in any recorded lecture.

## Learning goals

Use a simple weighted-majority update, distinguish deterministic majority from randomized expert selection, compute cumulative losses and regret, and connect the four course modules into one coherent AI development pipeline.

## 1. The motivating problem

You repeatedly face questions before knowing their correct answers. Several advisers make predictions. Some are better than others, but:

- you do not know the best adviser in advance;
- advisers may make mistakes;
- the best adviser might change across tasks;
- even the best adviser may be wrong frequently.

Should you choose one friend once and trust them forever? No. A reasonable alternative is to **combine and update advice** based on observed performance.

## 2. Naive majority vote

Suppose three friends predict a binary outcome:

- A: Yes
- B: No
- C: No

Plain majority predicts **No**, treating all three as equally credible. If friend A has a long record of accurate predictions and B/C are often wrong together, this vote discards valuable information.

**Weighted majority** lets more reliable advisers carry more influence.

## 3. The multiplicative-weights idea

Assign each expert `j` a nonnegative weight `w_(j,t)`. Initially, all weights may be `1`. After observing the correct answer, downweight experts whose predictions were wrong.

A simple **weighted-majority** rule for binary predictions is:

1. Predict using the label receiving greater total expert weight.
2. Reveal the answer.
3. Multiply weights of incorrect experts by `β`, where `0 < β < 1`.
4. Leave correct experts' weights unchanged.
5. Repeat.

Formally, with zero-one expert loss `ℓ_(j,t) ∈ {0,1}`:

$$
w_{j,t+1}=w_{j,t}\,\beta^{\ell_{j,t}}.
$$

A lower `β` more aggressively penalizes errors; a `β` closer to 1 changes trust more slowly. There are other multiplicative-weights variants, including normalized randomized selection and exponential updates `w ← w e^(−ηℓ)`, where `η` is a learning rate.

## 4. Worked four-round example

Use initial weights `w_A = w_B = w_C = 1`, with `β=0.5`.

**Round 1:** A predicts Yes; B predicts Yes; C predicts No. True answer Yes.
- Weighted vote: Yes has weight 2; No weight 1 -> predict Yes (correct).
- Update: C was wrong -> weights `(1, 1, 0.5)`.

**Round 2:** A predicts No; B predicts Yes; C predicts No. True answer No.
- No weight `1 + 0.5 = 1.5`; Yes weight `1` -> predict No (correct).
- Update: B wrong -> weights `(1, 0.5, 0.5)`.

**Round 3:** A predicts Yes; B predicts No; C predicts No. True answer No.
- Yes weight 1; No weight 1. This is a tie. Let the defined deterministic tie-breaker choose Yes -> learner wrong.
- Update: A wrong -> weights `(0.5, 0.5, 0.5)`.

**Round 4:** A predicts Yes; B predicts No; C predicts Yes. True answer Yes.
- Yes weight 1; No weight 0.5 -> predict Yes (correct).
- Update: B wrong -> weights `(0.5, 0.25, 0.5)`.

The learner makes **one** error across four rounds. The best fixed individual experts A and C each make one error. Thus regret relative to the best fixed expert equals `1 − 1 = 0` in this tiny example.

**Important:** This result is illustrative, not proof of always matching the best expert. Tie breaking, the feedback model, expert count, loss function and choice of β all affect performance. The formal regret guarantees differ between deterministic and randomized versions.

## 5. What if all the advisers are bad?

It is impossible to guarantee accurate answers from uninformative or adversarial advice without any independent information. Expert-combination algorithms can provide a **relative** guarantee compared to a defined expert benchmark, not magic access to correct labels.

If every adviser is wrong 40% of the time, a learner whose loss is also around 40% might have low regret but still be unsuitable for a safety-critical task. Always report both:

- **Absolute performance:** error rate, number of incorrect decisions, costs.
- **Relative performance:** difference from a fixed baseline or best expert.

When advisers are correlated, simply counting them as independent votes overstates evidence. Three friends repeating a single person's guess do not create three independent sources.

## 6. More difficult settings

### A. Experts specialize in different subjects

One friend may excel at probability, another at geometry. A single global weight can fail to capture this. More nuanced approaches condition trust on context or maintain specialist models, but require additional data and safeguards.

### B. Ground truth arrives late

If answers are released after several rounds, you cannot instantly adjust based on the most recent mistakes. Delayed-feedback algorithms or cautious update queues may be needed.

### C. Correct answers are never observed for unchosen actions

If you only learn the reward of the action you took, you lack full-information feedback. This motivates bandit and reinforcement-learning methods. It is **incorrect** to assume an expert's unchosen prediction can be scored if the corresponding outcome was never observable.

### D. Advice may be manipulated

A system that treats external recommendations as authoritative can be steered by untrusted sources. In real systems, verification, provenance and explicit permission controls can be separate from statistical prediction accuracy.

## 7. Connecting the whole course

The four official syllabus modules fit naturally into one end-to-end narrative:

| Stage | Core question | Notes |
|---|---|---|
| 1. Represent information | What numerical evidence can a computer work with? | Structured tables, images, bag of words, TF–IDF |
| 2. Choose a learning setup | Are labels available? Do actions create feedback? | Supervised, unsupervised, sequential |
| 3. Learn a model | How does it infer or organize patterns? | KNN, trees, neural networks, clustering |
| 4. Evaluate and adapt | Does it work beyond old examples? What happens when things change? | Metrics, validation, online updates, expert advice |

A robust data science project should make **each transition explicit**, including data origin, assumptions, metric, constraints and limitations.

## 8. Capstone thought experiment — build a study-topic recommender

Suppose you want to recommend a revision topic to a student.

1. **Problem statement:** Predict which topic should be revised next; decide whether the objective is learning improvement or predicted quiz accuracy.
2. **Data:** Past exercises, timestamps, topic labels, attempts and outcomes. Avoid unrelated personal details.
3. **Representation:** Numeric correctness counts, recency, topic/category features; encode text carefully.
4. **Initial baseline:** Pick the topic with lowest recent accuracy.
5. **Alternative methods:** Cluster students by practice patterns (unsupervised), predict error probability (supervised) or select successive exercises from feedback (sequential).
6. **Evaluation:** Measure learning improvement against a sensible baseline; avoid evaluating on the same exercises used to tune the system.
7. **Feedback:** Update estimates only after a genuine result is observed, not just after a student clicks an exercise.
8. **Safety and privacy:** Do not infer sensitive characteristics unnecessarily; give users control over their data; do not mistake prediction for authorization.

The central lesson is that a **well-framed, measured baseline** is often more valuable than an unnecessarily complicated model.

## 9. Final review: ten things to be able to explain unaided

1. Feature versus label, and why prediction-time availability matters.
2. Why a train/test split can leak information.
3. Why image pixels and text need different representations.
4. Why unsupervised clustering does not reveal guaranteed “true groups.”
5. K-means assignment and centroid updates.
6. KNN's use of distances and the role of K.
7. Gini impurity and a decision-tree split.
8. Precision versus recall and the effect of class imbalance.
9. Neural-network forward passes, loss and gradient-based updates.
10. Online predictions, delayed feedback, expert weights and regret.

## Practice questions

1. Under `β=0.5`, an expert has made three incorrect predictions and two correct ones. Starting from weight `1`, what is its current weight?
2. Is a system that always matches the best expert guaranteed to be accurate?
3. Why might independent verification be necessary even if a predictor has high measured accuracy?
4. In the worked example, what happens in Round 3 if ties are broken toward No instead of Yes?
5. Propose a safe evaluation baseline for a study-topic recommender.

<details><summary>Answer sketches</summary>

1. `1 × (0.5)^3 = 0.125`.
2. No: the best available expert can still be wrong often.
3. Prediction and permission/trustworthiness answer different questions, and validation data may not match deployment conditions.
4. The learner is correct in Round 3, reducing its four-round errors to zero; this demonstrates sensitivity to a tie-break convention.
5. A simple weakest-topic rule compared with a carefully evaluated alternative on held-out/time-separated practice outcomes, without uncontrolled high-stakes experimentation.
</details>

## Suggested next study sequence

After mastering the basics, deepen **linear algebra, probability, statistics and Python**, then study *An Introduction to Statistical Learning* and implement algorithms from scratch before relying on libraries. More advanced reinforcement learning and statistical learning theory build on this foundation.

**Source boundary reminder:** This is an original explanatory extension based on IITM's public syllabus. The actual lecture-by-lecture sequence cannot be certified without access to the recordings or outline.
