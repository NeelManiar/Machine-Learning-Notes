# Week 6 — Neural Networks and Image Classification

**Syllabus placement:** Module 3 (Weeks 5–6): neural network fundamentals, training error, performance measures, image-classification demonstration.

## Learning goals

Explain a neuron, weighted sums, activation functions, forward passes and the intuition of gradient-based training; interpret softmax outputs; understand why image classification requires honest evaluation and careful preprocessing.

## 1. From a linear score to a neuron

A basic computational unit computes a weighted sum of input features and applies an **activation function**:

$$
z=w_1x_1+\cdots+w_px_p+b,\qquad a=\phi(z).
$$

- `x_j`: input feature values.
- `w_j`: learned weights (positive or negative influence within this parameterization).
- `b`: learned bias/intercept.
- `φ`: activation function, introducing a possibly nonlinear transformation.

For inputs `x=[2,3]`, weights `w=[0.5,-1]`, bias `b=1`:

`z = 0.5×2 + (-1)×3 + 1 = -1`.

A **ReLU** activation returns `max(0,z)`, so this neuron's output is `0`. Another common activation is the logistic sigmoid `σ(z) = 1/(1+e^(−z))` with outputs between 0 and 1.

## 2. Layers and network structure

A **feedforward neural network** composes transformations:

$$
a^{(1)}=\phi(W^{(1)}x+b^{(1)}),
$$
$$
a^{(2)}=\phi(W^{(2)}a^{(1)}+b^{(2)}),
$$
$$
\hat y=g(W^{(L)}a^{(L-1)}+b^{(L)}).
$$

Each layer receives the previous layer's output. Multiple nonlinear layers allow representations more expressive than a single linear combination. However, depth alone doesn't guarantee quality, generalization or efficiency.

### Why nonlinearity is necessary

If every layer applies only linear transformations, the composition is another linear/affine transformation. No matter how many such layers you stack, you haven't gained the representational flexibility of a genuinely nonlinear network. ReLU, sigmoid, tanh and related activations change that.

## 3. A digit classifier

A simple handwritten-digit system could start with:

```text
28×28 grayscale image
       ↓ flatten + normalize
784 numeric inputs
       ↓ dense layer + ReLU
64 hidden units
       ↓ dense layer
10 class scores (logits)
       ↓ softmax
10 class probabilities (digits 0..9)
```

This architecture is an **independent teaching example**, not a claim about the professor's video demo.

The softmax function converts class scores `z₁,...,z_C` into normalized positive values:

$$
p_k=\frac{e^{z_k}}{\sum_{j=1}^{C}e^{z_j}}.
$$

To compute softmax robustly, subtract `max(z)` from all scores before exponentiating. This does not change the probabilities but reduces numerical overflow risk.

For logits `[2,1,0]`, probabilities are approximately `[0.665, 0.245, 0.090]`. The class with largest probability is the model's chosen prediction, but that probability is **not automatically calibrated** to the real frequency of correctness.

## 4. Loss functions express what learning means

For multiclass classification with a one-hot correct class label, a common loss is **cross-entropy**:

$$
\ell=-\sum_{k=1}^{C}y_k\log p_k=-\log p_{\text{correct class}}.
$$

If a model gives the true class probability `0.9`, the loss is approximately `−ln(0.9)=0.105`. If it gives probability `0.01`, the loss is `−ln(0.01)=4.605`: confident incorrect predictions are penalized strongly.

The full training objective often averages loss across examples and may include regularization to discourage excessive parameter magnitudes or complexity.

## 5. Learning weights: gradient descent intuition

A gradient describes how the loss changes with respect to model parameters. A basic gradient descent step is

$$
\theta_{new}=\theta_{old}-\eta\nabla_\theta L(\theta),
$$

where `η` is a **learning rate** and `θ` collects the learned parameters.

- A learning rate that is too large may cause unstable updates or divergence.
- A rate that is too small may make learning extremely slow.
- The gradient can be computed efficiently through layers by applying the **chain rule**, a procedure called *backpropagation*.
- In **stochastic or mini-batch gradient descent**, updates use one example or a subset rather than the entire dataset per step.

### A minimal numerical optimization example

Let loss `L(w) = (w−3)^2`. The derivative is `dL/dw=2(w−3)`.

Starting with `w=0`, choosing `η=0.1`:

- Gradient at `0` is `−6`.
- New weight `0−0.1×(−6)=0.6`.
- Loss falls from `9` to `(0.6−3)^2=5.76`.

Repeated updates move the weight toward the minimum at `w=3`. Real neural networks involve many interacting weights and more complex loss surfaces, but the central idea is the same.

## 6. Training, epochs and generalization

- **Epoch:** one pass over the training examples (often split into batches).
- **Batch:** subset used for one update.
- **Training loss:** objective on data used to fit model parameters.
- **Validation loss:** same or comparable quantity on held-out examples, used to monitor overfitting and choose settings.

A common pattern:

```text
Epochs:            1    5   10   20   40
Training error:  high  ↓    ↓    ↓    low
Validation:      high  ↓   min   ↑   worse
```

This illustrates **overfitting** after the best validation point; it is not an empirical graph from the course. Common mitigations include more appropriate data, early stopping, regularization, data augmentation and reduced model complexity. Augmentation must preserve the target label: rotating a handwritten digit too much might transform what it means.

## 7. Why convolution helps images (extension)

A dense network has no built-in concept of spatial neighbourhood once pixels are flattened. **Convolutional layers** apply local filters across spatial positions, allowing the model to reuse detectors for edges or textures at different locations. Pooling or strided operations can aggregate local information. They often provide more suitable inductive biases for image tasks, though performance still depends on data and architecture.

This is supplementary context; the public syllabus mentions a **demo of image classification**, not an explicit requirement to derive convolutional neural networks.

## 8. Error analysis for an image classifier

Suppose a classifier confuses handwritten `3` and `8` especially often.

Ask:
1. Are these digits intrinsically visually ambiguous in the dataset?
2. Are images too low-resolution, poorly centered or labeled incorrectly?
3. Were closely related samples placed in both train and test sets?
4. Is the model missing relevant stroke patterns?
5. Does one class have far fewer examples?

Do not fix an error blindly by increasing layers. Inspect cases, define a hypothesis, change one factor, and re-evaluate.

## 9. Frequent misconceptions

- Neural networks are not equivalent to all of artificial intelligence.
- High training accuracy is not proof of safe or robust deployment.
- A model's softmax confidence is not a guarantee of correctness.
- Adding parameters does not inherently solve bad data labels or leakage.
- Backpropagation computes gradients; the *optimizer* uses those gradients to update parameters.

## Practice questions

1. Calculate the ReLU output for `x=[1,4]`, `w=[2,-1]`, bias `1`.
2. Why is stacking purely linear layers not equivalent to adding nonlinear representational power?
3. Calculate cross-entropy for the correct class probabilities `0.5` and `0.1`. Which is worse?
4. A model reaches 99% training accuracy and 62% test accuracy. Name possible explanations.
5. Why should image augmentation preserve the original label?

<details><summary>Answer sketches</summary>

1. `z=2×1−4+1=−1`; ReLU output `0`.
2. Composition of linear/affine maps is itself linear/affine.
3. `−ln(.5)≈0.693` and `−ln(.1)≈2.303`; the 0.1 case is worse.
4. Overfitting, train/test mismatch, leakage, class imbalance, poor labels or too little representative training data.
5. Otherwise the model receives contradictory examples and can learn invalid associations.
</details>

**Bridge to Week 7:** Neural networks learn from labelled training data. What changes if feedback arrives only after an action, or when nobody can supply a perfectly reliable label?
