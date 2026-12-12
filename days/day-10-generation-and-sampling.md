# Day 10 — Generation and Sampling

> Independent learning notes. This is not a chapter summary; it is my own path through the ideas.
> For deeper reading: *Build a Large Language Model (From Scratch)* by Sebastian Raschka (Manning).
> Not affiliated with or endorsed by the author or publisher.

## Learning objectives

By the end of Day 10, you should be able to:

- Describe autoregressive generation as repeated forward passes.
- Explain greedy decoding, temperature, top-k, and top-p.
- Generate tokens from a tiny trained predictor and reproduce the exact output.
- Explain why decoding changes style without changing the model weights.

## The question

Day 8 ended with logits at every position. To make new text, how do we choose the next token — and then the token after that?

## The generation loop

```mermaid
graph TD
    P[Prompt tokens] --> F[Forward pass]
    F --> L[Last-position logits]
    L --> C[Decoding choice]
    C --> A[Append chosen token]
    A --> F
```

The model always predicts the distribution for the *next* token. Generation takes the logits at the last position, chooses one token, appends it, and repeats. Training taught the weights; decoding decides how to spend them.

## Decoding choices

**Greedy decoding** picks the highest-logit token every time. It is deterministic, but it can loop or sound repetitive because the same local choice is made again and again.

**Temperature sampling** divides logits by `T` before softmax. `T < 1` sharpens the distribution toward the top token; `T > 1` flattens it and makes rare tokens more likely. Very low `T` approaches greedy behavior.

**Top-k sampling** keeps only the `k` highest-probability tokens, zeroes the rest, renormalizes, and samples. **Top-p (nucleus) sampling** instead keeps the smallest high-probability set whose cumulative mass reaches `p`; it was proposed to avoid the incoherence of sampling from an unreliable tail ([Holtzman et al., 2020](https://arxiv.org/abs/1904.09751)).

## A real tiny generation example

The model below is the Day 9 idea in miniature: a one-token linear predictor trained with SGD on a short synthetic sequence. It is not a transformer. Its job here is only to produce next-token logits so decoding strategies can be compared. Python 3.15.2 with NumPy 2.5.4 produced the output shown.

```python
import numpy as np

words = ["the", "cat", "sat", "ran", "."]
seq = np.array([0, 1, 2, 4, 0, 1, 3, 4, 0, 1, 2, 4])
vocab = len(words)
X = np.eye(vocab)[seq[:-1]]
Y = np.eye(vocab)[seq[1:]]
W = np.zeros((vocab, vocab))

for _ in range(81):
    logits = X @ W
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    W -= 0.5 * (X.T @ ((probs - Y) / len(Y)))

def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()

def generate(prompt, n, mode="greedy", temperature=1.0, top_k=None, seed=0):
    rng = np.random.default_rng(seed)
    out = list(prompt)
    for _ in range(n):
        logits = W[out[-1]]
        if mode == "greedy":
            nxt = int(np.argmax(logits))
        else:
            p = softmax(logits / temperature)
            if top_k is not None:
                keep = np.argsort(p)[-top_k:]
                q = np.zeros_like(p)
                q[keep] = p[keep]
                p = q / q.sum()
            nxt = int(rng.choice(vocab, p=p))
        out.append(nxt)
    return " ".join(words[i] for i in out)

print("after 'cat':", np.round(softmax(W[1]), 4).tolist())
print("greedy:", generate([0], 8))
print("temp=0.7:", generate([0], 8, "sample", 0.7, seed=1))
print("temp=1.5:", generate([0], 8, "sample", 1.5, seed=1))
print("top_k=2:", generate([0], 8, "sample", 1.0, 2, seed=1))
```

Actual output:

```text
after 'cat': [0.0382, 0.0382, 0.6145, 0.271, 0.0382]
greedy: the cat sat . the cat sat . the
temp=0.7: the cat ran . the cat sat . the
temp=1.5: the cat . the . the cat ran ran
top_k=2: the cat ran . the cat sat . the
```

After `cat`, `sat` has probability `0.6145` and `ran` has `0.271`; greedy always chooses `sat`. Temperature `0.7` samples `ran` once, while `1.5` flattens the distribution enough to produce `cat .` and repeated `ran`. Top-k with `k=2` forbids the low-probability tokens entirely, but still allows variety between the top two.

## Limits

Decoding cannot repair a bad model. Greedy text can be fluent yet repetitive; high temperature adds variety and errors together. The transformer and GPT line of models came from [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) and [Radford et al., 2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), but generation quality still depends on training data, context length, and the decoding rule.

## Further reading

- Vaswani et al., 2017 — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Radford et al., 2019 — [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- Holtzman et al., 2020 — [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)
- Book: [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)
