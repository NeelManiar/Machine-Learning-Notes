# Week 7 — Learning with Feedback and Online Learning

**Syllabus placement:** Module 4 (Weeks 7–8): real-world questions and answers, healthcare and robot navigation; how feedback changes a learning problem; an analogy involving advice from friends. The weekly division is editorial.

## Learning goals

Explain how feedback differs from fixed labelled datasets, trace an online prediction loop, distinguish immediate from delayed feedback, understand regret and exploration, and reason about safety when model decisions affect people or physical environments.

## 1. Static learning versus learning over time

In a common supervised-learning workflow, a dataset is collected, a model is trained and performance is measured. **Online learning** instead updates a model or decision rule incrementally as observations or labels arrive:

```text
At time t:
Receive input/context x_t
          ↓
Predict ŷ_t or select action a_t
          ↓
Observe feedback (possibly later)
          ↓
Compute error/loss or utility
          ↓
Update the model / strategy
          ↓
Proceed to time t+1
```

This is **not** the same as “learning from the internet.” Online learning refers to sequential updates; the environment may be offline or local. One can use online updates for ordinary supervised predictions as well as for decision problems.

## 2. Why feedback changes the mathematical setting

Three key complications arise:

1. **Temporal ordering:** You have to act before knowing the current answer.
2. **Delayed evidence:** The label or consequence can appear much later.
3. **Changing environment:** The pattern itself can evolve, producing *concept drift*.

A static evaluation split can miss these effects. For an online predictor, **prequential evaluation** (predict first, then evaluate/update when a label becomes available) more closely follows real operation.

### Toy example: daily temperature forecast

Suppose a simple forecaster predicts tomorrow's high from yesterday's observed temperature. After tomorrow passes, it compares its prediction with the actual high and adjusts its method. The feedback is available only *after* the prediction, so it cannot use tomorrow's observed high while predicting tomorrow. That would be future leakage.

## 3. Three example contexts

### A. Question answering

An educational assistant proposes an answer. The user or a trusted examiner later indicates whether it was correct. A system might update based on feedback, but watch for **noisy feedback**: users can be mistaken; a confident “correct” response need not be truthful. Feedback quality and source reliability matter as much as quantity.

### B. Healthcare decisions

A model may estimate a risk, but outcomes are often delayed and can be influenced by the treatment selected. A straightforward correlation between treatment and recovery is not necessarily evidence that treatment caused recovery. High-stakes decisions require trained professional oversight, carefully designed studies and safeguards. A student learning system should use retrospective or simulation-based examples rather than conduct uncontrolled real-world experimentation.

### C. Robot navigation

A robot chooses an action, moves, receives a sensor reading and perhaps observes whether it reached a goal. Challenges include imperfect sensors, delayed reward, collision avoidance and environment changes. The chosen action affects which data the robot observes next.

## 4. Loss versus reward

In predictive settings, it is convenient to minimize a **loss** `ℓ_t`, such as:

- Zero-one loss: `0` if the predicted class is correct; `1` otherwise.
- Absolute error: `|y_t−ŷ_t|`.
- Squared error: `(y_t−ŷ_t)^2`.

In decision settings, the objective may be to maximize a **reward** `r_t` instead. Many simple transformations relate them, but they are not always interchangeable, especially when the environment changes due to actions.

For a sequence of T predictions, cumulative loss is

$$
L_T=\sum_{t=1}^{T}\ell_t.
$$

A single poor prediction might not mean the strategy is bad; repeated excess loss compared with a meaningful alternative is more informative.

## 5. The “friends help with questions” thought experiment

Imagine you must answer a sequence of multiple-choice questions. Three friends offer predictions. You must commit to an answer **before** the correct option is revealed. After the answer is published, you can see which friend was correct.

| Round | Friend A | Friend B | Friend C | True answer |
|---|---|---|---|---|
| 1 | A | A | B | A |
| 2 | C | B | C | C |
| 3 | B | C | C | C |

If you blindly follow Friend A, you get rounds 1 and 2 right, but not 3. If you blindly follow Friend B, you get only round 1 right. Friend C also gets two right (rounds 2 and 3). This tiny sample is too short to identify a universally best friend, but it illustrates the idea of **tracking advice quality**.

A strategy might initially give everyone equal trust and then adjust after each revealed answer. Questions to ask:

- Is one friend consistently better, or just lucky so far?
- Are their errors independent or highly correlated?
- Could their expertise vary by subject?
- Do we observe feedback for all friends' predictions or only for the option we choose?

The last distinction is crucial. If you learn the correct answer after each round, you can score **every friend's** advice; if you learn only whether your chosen action succeeded, some alternatives remain unobserved. The latter is a partial-feedback or bandit-like scenario and is harder.

## 6. Regret: a better measure than winning every round

Let the learner suffer loss `ℓ_t` each round. A simple benchmark compares its cumulative loss with the single best fixed expert in hindsight:

$$
R_T=\sum_{t=1}^{T}\ell_t(\text{learner})
-\min_{j\in\{1,\dots,N\}}\sum_{t=1}^{T}\ell_t(\text{expert }j).
$$

A learner aims to keep this **regret** relatively small as T increases. Notice that the benchmark is **best fixed expert**, not an imaginary oracle that switches perfectly between experts every round. More demanding benchmarks are possible, but they are different problems.

A strategy can perform well *relative to the best available expert* even if none of those experts has high absolute accuracy. This matters when interpreting claims such as “our algorithm learns almost as well as the best adviser.”

## 7. Concept drift and feedback loops

**Concept drift** means the relation between features and desired outcomes changes over time. A model of transportation demand may behave differently during holidays or major weather disruptions.

A **feedback loop** occurs when a model's predictions influence future data: a recommendation changes what people click; the changed clicks then become training data. If only previously recommended items receive exposure, the system may underestimate unknown alternatives. Evaluation and data collection should account for this selection effect.

## 8. Safety and responsible evaluation

When feedback influences decisions affecting money, health, security or movement, real-world experiments can have costs. For learning exercises, use synthetic data, public benchmark datasets, supervised tests and simulations. Model updates alone do not supply authorization to take actions; a system can be accurate yet still be forbidden from performing a particular action.

## Practice questions

1. Why would feeding the true answer of question `t` into the prediction for the *same* question invalidate an online-learning evaluation?
2. What is the difference between full-information feedback and partial-feedback learning?
3. Can a learning strategy have low regret while still making many mistakes? Explain.
4. Give an example of concept drift.
5. What difference does delayed feedback make for diagnosing failures?

<details><summary>Answer sketches</summary>

1. You would use information that was unavailable at decision time, making the task trivial and unrealistic.
2. Full-information reveals enough to evaluate all candidate actions/experts; partial feedback reveals only some outcomes, often just the chosen action.
3. Yes; if all experts perform poorly, staying close to the best available one can still mean many errors.
4. Electricity demand patterns changing after a long-term shift to home working.
5. Several decisions may occur before a consequence is known; attributing a later outcome to one decision is difficult.
</details>

**Next:** What should we do if no friend is reliable enough to follow permanently? Week 8 develops one principled answer.
