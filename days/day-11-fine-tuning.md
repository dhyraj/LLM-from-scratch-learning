# Day 11 — Fine-Tuning

> Independent learning notes. This is not a chapter summary; it is my own path through the ideas.
> For deeper reading: *Build a Large Language Model (From Scratch)* by Sebastian Raschka (Manning).
> Not affiliated with or endorsed by the author or publisher.

## Learning objectives

By the end of Day 11, you should be able to:

- Explain fine-tuning as continued training from pretrained weights.
- Distinguish full fine-tuning, freezing layers, and parameter-efficient adapters.
- Run a tiny before/after fine-tuning check with real NumPy output.
- Describe the tradeoff between task gain and forgetting base behavior.
- State why held-out task and base evaluations are both needed.

## The question

A pretrained model already predicts text. How do we adapt it to a narrower task without training a new model from scratch?

## Continue training, on purpose

Fine-tuning starts from pretrained weights and keeps training on a smaller, task-specific dataset. The loss and optimizer loop are the same as Day 9; the starting point, data, and usually the learning rate change.

```mermaid
graph TD
    P[Pretrained weights] --> D[Task dataset]
    D --> T[Continue training]
    T --> M[Adapted model]
    M --> E[Evaluate task]
    E --> R[Check base abilities]
```

Common variants:

- **Full fine-tuning** updates all weights. It is flexible but can be expensive and can overwrite useful pretrained behavior.
- **Partial fine-tuning** freezes some layers, such as embeddings or early blocks, and trains the rest.
- **Parameter-efficient fine-tuning** trains only small added parameters. LoRA, for example, freezes the pretrained weights and learns low-rank updates ([Hu et al., 2021](https://arxiv.org/abs/2106.09685)).
- **Instruction tuning** is supervised fine-tuning on instruction–response examples; InstructGPT used this kind of data before later alignment steps ([Ouyang et al., 2022](https://arxiv.org/abs/2203.02155)).

In practice, fine-tuning usually uses a lower learning rate and fewer steps than pretraining. The goal is to steer the model, not erase it.

## A real tiny fine-tuning check

The toy predictor below first learns a mixed base pattern where `cat` is usually followed by `sat`. The task dataset contains only `the cat ran .` sentences. Fine-tuning continues from the pretrained weights for 50 steps at learning rate `0.1`, lower than the toy pretraining rate `0.5`. Python 3.15.2 with NumPy 2.5.4 produced the output shown.

```python
import numpy as np

words = ["the", "cat", "sat", "ran", "."]
base_seq = np.array([0, 1, 2, 4, 0, 1, 3, 4, 0, 1, 2, 4])
task_seq = np.array([0, 1, 3, 4, 0, 1, 3, 4])  # task data: prefer "the cat ran ."
vocab = len(words)

def pairs(seq):
    return np.eye(vocab)[seq[:-1]], np.eye(vocab)[seq[1:]], seq[1:]

def softmax_rows(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def loss(W, seq):
    X, Y, y = pairs(seq)
    p = softmax_rows(X @ W)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())

def train(W, seq, steps, lr):
    X, Y, y = pairs(seq)
    for _ in range(steps):
        p = softmax_rows(X @ W)
        W = W - lr * (X.T @ ((p - Y) / len(y)))
    return W

W = train(np.zeros((vocab, vocab)), base_seq, 81, 0.5)
before_top = words[int(np.argmax(W[1]))]
print("before: base loss", round(loss(W, base_seq), 4), "task loss", round(loss(W, task_seq), 4))
print("after 'cat' (before):", np.round(softmax_rows(W[1:2])[0], 4).tolist())

W = train(W, task_seq, 50, 0.1)
print("after:  base loss", round(loss(W, base_seq), 4), "task loss", round(loss(W, task_seq), 4))
print("after 'cat' (after):", np.round(softmax_rows(W[1:2])[0], 4).tolist())
print("greedy after 'cat':", before_top, "->", words[int(np.argmax(W[1]))])
```

Actual output:

```text
before: base loss 0.3154 task loss 0.5143
after 'cat' (before): [0.0382, 0.0382, 0.6145, 0.271, 0.0382]
after:  base loss 0.3539 task loss 0.2599
after 'cat' (after): [0.0348, 0.0348, 0.3113, 0.5842, 0.0348]
greedy after 'cat': sat -> ran
```

Task loss falls from `0.5143` to `0.2599`, and the greedy continuation after `cat` flips from `sat` to `ran`. Base loss rises slightly, from `0.3154` to `0.3539`: adaptation has a cost.

## Practical checks

- **Match the target format.** Training examples should look like the prompts and responses expected at inference.
- **Tune steps and learning rate.** Too little training may not adapt; too much can overfit or forget.
- **Evaluate both sides.** Check held-out task performance and base/general behavior, not only training loss.
- **Inspect generations.** Loss can improve while visible outputs still miss the intended format.

## Limits

This linear toy updates mainly the row for the current token, so interference between contexts is weaker than in a transformer with shared attention and MLP weights. Real fine-tuning also depends on tokenizer consistency, data quality, and representative held-out evaluation. Fine-tuning steers existing representations; it is not a reliable way to inject broad new knowledge from a tiny dataset.

## Further reading

- Hu et al., 2021 — [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- Ouyang et al., 2022 — [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
- Radford et al., 2019 — [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- Book: [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)
