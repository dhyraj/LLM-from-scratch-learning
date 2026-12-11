# Day 9 — Training Loop

> Independent learning notes. This is not a chapter summary; it is my own path through the ideas.
> For deeper reading: *Build a Large Language Model (From Scratch)* by Sebastian Raschka (Manning).
> Not affiliated with or endorsed by the author or publisher.

## Learning objectives

By the end of Day 9, you should be able to:

- Describe one training step: forward pass, loss, backward pass, optimizer update, and gradient reset.
- Explain shifted targets and cross-entropy loss on raw logits.
- Distinguish a batch, a step, and an epoch.
- Run a tiny NumPy training loop and reproduce its loss values.
- Explain why lower training loss is not the same as good generation.

## The question

Day 8 assembled a GPT with random weights. How does training turn that shape into a model that predicts the next token?

## One step, repeated

```mermaid
graph LR
    A[Batch token IDs] --> B[Forward pass]
    B --> C[Logits]
    C --> D[Shifted targets]
    D --> E[Cross-entropy loss]
    E --> F[Backward pass]
    F --> G[Optimizer update]
    G --> H[Zero gradients]
    H --> A
```

1. **Forward pass** — embeddings and transformer blocks turn token IDs into logits at every position.
2. **Loss** — compare each position's logits with the *next* token. PyTorch's `CrossEntropyLoss` takes raw logits and applies log-softmax internally ([PyTorch docs](https://docs.pytorch.org/docs/2.15/nn.html#torch.nn.CrossEntropyLoss)).
3. **Backward pass** — automatic differentiation computes how much each weight contributed to the loss.
4. **Optimizer update** — weights move opposite the gradient. The learning rate controls step size; Adam adapts a separate rate per parameter ([Kingma and Ba, 2014](https://arxiv.org/abs/1412.6980); [PyTorch docs](https://docs.pytorch.org/docs/2.15/optim.html#torch.optim.Adam)).
5. **Zero gradients** — in PyTorch, gradients accumulate by default, so they must be cleared before the next step. Skipping this silently mixes gradients from different batches.

A **batch** is the chunk used for one update. A **step** is one optimizer update. An **epoch** is one pass over the dataset. Bigger batches give smoother gradients but fewer updates per pass, so batch size and learning rate are tuned together.

## A real tiny training loop

A transformer is not needed to see training work. Below, a one-token linear predictor learns the toy rule `0→1, 1→2, 2→0`. It starts from zero weights, applies softmax and cross-entropy, computes the gradient analytically, and updates with plain SGD. Python 3.15.2 with NumPy 2.5.4 produced the output shown.

```python
import numpy as np

# Toy next-token rule: 0->1, 1->2, 2->0
current = np.array([0, 1, 2, 0, 1, 2])
target = np.array([1, 2, 0, 1, 2, 0])
vocab = 3
X = np.eye(vocab)[current]
Y = np.eye(vocab)[target]
W = np.zeros((vocab, vocab))
lr = 0.5

for step in range(101):
    logits = X @ W
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(target)), target] + 1e-12).mean()
    if step in (0, 10, 50, 100):
        print(f"step {step:3d}: loss {loss:.4f}")
    W -= lr * (X.T @ ((probs - Y) / len(target)))

pred = np.argmax(X @ W, axis=1)
print("pred:", pred.tolist())
print("target:", target.tolist())
print("accuracy:", float((pred == target).mean()))
```

Actual output:

```text
step   0: loss 1.0986
step  10: loss 0.4421
step  50: loss 0.0932
step 100: loss 0.0443
pred: [1, 2, 0, 1, 2, 0]
target: [1, 2, 0, 1, 2, 0]
accuracy: 1.0
```

The starting loss is `ln(3) ≈ 1.0986` because a zero matrix gives every token probability `1/3`. After 100 updates the loss is `0.0443`, and argmax predictions match the rule exactly. I used plain SGD here for transparency; real GPT training usually uses Adam-family optimizers and automatic differentiation.

## Reading the loss

Loss is measured in nats per token here. Its exponential is perplexity: `e^1.0986 ≈ 3.00` at the start and `e^0.0443 ≈ 1.05` at step 100. For a three-token toy rule, near 1.0 is expected.

In real training, watch more than one number:

- **Train vs. held-out loss** — falling train loss alone does not prove generalization.
- **Learning rate** — too high can destabilize training; too low learns slowly.
- **Gradient health** — very large or vanishing gradients make updates useless or explosive.
- **Generated samples** — inspect text during training, not only at the end.

## Limits

This example sees only the current token and a repeated pattern, so it cannot show context use, embeddings, or attention. Real training adds large datasets, shuffled batches, learning-rate schedules, checkpointing, and hardware constraints. But the core loop is the same: predict, measure error, adjust weights, repeat. The transformer itself was introduced by [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762).

## Further reading

- Vaswani et al., 2017 — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Kingma and Ba, 2014 — [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
- PyTorch — [CrossEntropyLoss](https://docs.pytorch.org/docs/2.15/nn.html#torch.nn.CrossEntropyLoss)
- PyTorch — [Adam](https://docs.pytorch.org/docs/2.15/optim.html#torch.optim.Adam)
- Book: [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)
