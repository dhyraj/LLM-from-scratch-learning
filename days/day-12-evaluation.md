# Day 12 — Evaluation

> Independent learning notes. This is not a chapter summary; it is my own path through the ideas.
> For deeper reading: *Build a Large Language Model (From Scratch)* by Sebastian Raschka (Manning).
> Not affiliated with or endorsed by the author or publisher.

## Learning objectives

By the end of Day 12, you should be able to:

- Distinguish training data from held-out evaluation data.
- Compute next-token loss, perplexity, and accuracy on held-out toy sequences.
- Explain multiple-choice scoring by log-probability.
- Interpret before/after fine-tuning metrics without overclaiming general ability.
- Name key limits: overlap, contamination, prompt sensitivity, and single-score summaries.

## The question

After training or fine-tuning, how do we know the model improved at the intended use instead of merely fitting the examples it already saw?

## Evaluation starts with a split

A model should be measured on data it did not train on. The seen data guides learning; held-out data tests whether the learned pattern transfers. Reporting only training loss can hide memorization.

```mermaid
graph TD
    M[Model] --> S[Held-out set]
    S --> I[Loss and perplexity]
    S --> A[Task accuracy]
    S --> G[Generated samples]
    G --> H[Human inspection]
```

## Three metric families

**Intrinsic next-token metrics** come from the same loss used in training: mean cross-entropy, its exponential (**perplexity**), and argmax accuracy. Loss rewards calibrated probabilities; accuracy only checks the top choice. Perplexity is comparable only under the same tokenizer, vocabulary, and data distribution.

**Task metrics** score behavior the user cares about: exact-match answers, classification labels, code tests, or multiple-choice selections. Many benchmarks score options by log-probability without asking the model to generate freely; MMLU is a broad multiple-choice benchmark of this kind ([Hendrycks et al., 2020](https://arxiv.org/abs/2009.03300)). GPT-3 also popularized few-shot prompting as an evaluation setting ([Brown et al., 2020](https://arxiv.org/abs/2005.14165)).

**Generation inspection** reads actual samples. HELM argues for evaluating across many scenarios and metrics rather than one aggregate score ([Liang et al., 2022](https://arxiv.org/abs/2211.09110)). Samples expose repetition, formatting failures, and factual errors that averages can hide.

## A real tiny evaluation

This example reuses the Day 11 toy predictor before and after fine-tuning. It evaluates on two held-out sequences: a base-pattern sentence set and a task-pattern sentence. Python 3.15.2 with NumPy 2.5.4 produced the output shown.

```python
import numpy as np

words = ["the", "cat", "sat", "ran", "."]
base_seq = np.array([0, 1, 2, 4, 0, 1, 3, 4, 0, 1, 2, 4])
task_seq = np.array([0, 1, 3, 4, 0, 1, 3, 4])
heldout_base = np.array([0, 1, 2, 4, 0, 1, 2, 4, 0, 1, 3, 4])
heldout_task = np.array([0, 1, 3, 4])
vocab = len(words)

def pairs(seq):
    return np.eye(vocab)[seq[:-1]], np.eye(vocab)[seq[1:]], seq[1:]

def softmax_rows(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def metrics(W, seq):
    X, Y, y = pairs(seq)
    p = softmax_rows(X @ W)
    loss = float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())
    acc = float((np.argmax(p, axis=1) == y).mean())
    return loss, float(np.exp(loss)), acc

def train(W, seq, steps, lr):
    X, Y, y = pairs(seq)
    for _ in range(steps):
        p = softmax_rows(X @ W)
        W = W - lr * (X.T @ ((p - Y) / len(y)))
    return W

def show(tag, W):
    for name, seq in [("base", heldout_base), ("task", heldout_task)]:
        loss, ppl, acc = metrics(W, seq)
        print(f"{tag} {name:4s}: loss {loss:.4f}  ppl {ppl:.4f}  acc {acc:.4f}")
    p = softmax_rows(W[1:2])[0]
    choice = words[2 + int(np.argmax([p[2], p[3]]))]
    print(f"{tag} MC after 'cat': logp(sat) {np.log(p[2]):.4f}  logp(ran) {np.log(p[3]):.4f}  choice {choice}")

W = train(np.zeros((vocab, vocab)), base_seq, 81, 0.5)
show("before", W)
W = train(W, task_seq, 50, 0.1)
show("after ", W)
```

Actual output:

```text
before base: loss 0.3154  ppl 1.3708  acc 0.9091
before task: loss 0.5755  ppl 1.7781  acc 0.6667
before MC after 'cat': logp(sat) -0.4870  logp(ran) -1.3056  choice sat
after  base: loss 0.3539  ppl 1.4246  acc 0.8182
after  task: loss 0.2813  ppl 1.3248  acc 1.0000
after  MC after 'cat': logp(sat) -1.1669  logp(ran) -0.5376  choice ran
```

Fine-tuning improves the task held-out set: loss `0.5755 → 0.2813`, accuracy `0.6667 → 1.0000`. The base held-out set worsens slightly: loss `0.3154 → 0.3539`, accuracy `0.9091 → 0.8182`. The multiple-choice check after `cat` flips from `sat` to `ran`; if `ran` is the gold continuation, the answer becomes correct. The lesson is not “the model got better” in general. It got better on the evaluated task distribution and worse on the evaluated base distribution.

## Limits

The toy split is sequence-level only; individual transitions overlap with training, unlike a carefully held-out real test set. Real evaluations also face contamination, prompt-format sensitivity, and benchmark saturation. A single score can hide uneven failures, so report the data, scoring rule, and sample outputs alongside the number.

## Further reading

- Hendrycks et al., 2020 — [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300)
- Liang et al., 2022 — [Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110)
- Brown et al., 2020 — [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- Book: [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)
