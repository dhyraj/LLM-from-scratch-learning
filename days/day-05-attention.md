# Day 5 — Attention

> Independent learning notes. This is not a chapter summary; it is my own path through the ideas.
> For deeper reading: *Build a Large Language Model (From Scratch)* by Sebastian Raschka (Manning).
> Not affiliated with or endorsed by the author or publisher.

## Learning objectives

By the end of Day 5, you should be able to:

- Explain why attention exists: every token can directly attend to every other token, with no sequential bottleneck.
- Describe **Query (Q)**, **Key (K)**, and **Value (V)** as a library-lookup metaphor.
- Walk through the four-step computation: score → scale → softmax → weighted sum.
- Run the pure-Python numeric example and reproduce the real output.
- Explain why we scale by `√d_k`, why softmax is used, and what **causal attention** does for GPT.
- Recognize self-attention as the same mechanism applied to every token in a sequence.

## The question

Token embeddings plus positional embeddings turn words into ordered vectors. But those vectors don't yet share information across tokens. How does a token find out which other tokens are relevant to it?

## The problem attention solves

Earlier models like RNNs processed text one word at a time and carried a single hidden state forward. By the end of a long sentence, that state had often "forgotten" the beginning. Attention fixes this by letting **every token directly look at every other token** at the same time, no matter how far apart they are.

No sequential bottleneck, no forgetting, and training can be massively parallelized.

## Attention as a library lookup

Attention works like searching a library:

- **Query (Q):** what am I looking for? — the current token's need.
- **Key (K):** what does this token advertise? — what each token offers.
- **Value (V):** what does this token actually contain? — the information retrieved.

You compare your query against every key, turn the matches into weights, and take a **weighted average** of the values.

```mermaid
graph LR
    Q[Query] --> S[Score: Q · K]
    K[Keys] --> S
    S --> N[Scale by sqrt d_k]
    N --> SM[Softmax]
    SM --> W[Attention weights]
    V[Values] --> O[Weighted sum]
    W --> O
    O --> R[Attended representation]
```

## The four-step computation

For a single token, given its query `q`, all keys `k_j`, and all values `v_j`:

1. **Score** — dot product of `q` with every key: `s_j = q · k_j`.
2. **Scale** — divide by `sqrt(d_k)`, where `d_k` is the key/query dimension: `s_j / sqrt(d_k)`.
3. **Softmax** — turn scores into weights that are positive and sum to 1: `w_j = exp(s_j) / Σ exp(s)`.
4. **Weighted sum** — output `o = Σ w_j · v_j`.

A token attends most to keys similar to its query, and retrieves information from the corresponding values.

## A real numeric example

Here is a tiny, runnable pure-Python attention computation. No PyTorch needed. The output shown is the actual output produced by running it.

```python
import math

def softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

# 3 tokens, embedding dimension 2
queries = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
keys    = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
values  = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]

d_k = len(keys[0])

# Attention for token 0
q = queries[0]
scores = [dot(q, k) / math.sqrt(d_k) for k in keys]
weights = softmax(scores)
output = [
    sum(weights[j] * values[j][d] for j in range(len(values)))
    for d in range(2)
]

print("scores :", [round(s, 4) for s in scores])
# scores : [0.7071, 0.0, 0.7071]
print("weights:", [round(w, 4) for w in weights])
# weights: [0.4011, 0.1978, 0.4011]
print("output :", [round(v, 4) for v in output])
# output : [0.6017, 0.3983]
```

Token 0 attends most to tokens 0 and 2 (score 0.7071 each), less to token 1 (score 0.0), producing a blended output vector.

## Self-attention for every token

We do this for every token in the sequence at once. This is **self-attention**: Q, K, and V all come from the same sequence.

```text
scores  = Q · Kᵀ / sqrt(d_k)
weights = softmax(scores)
output  = weights · V
```

With `n` tokens, `scores` is an `n × n` matrix. Every token produces a new representation containing information from all tokens, weighted by relevance.

## Why scale by `sqrt(d_k)`

Dot products grow in magnitude as dimension `d_k` increases. Large scores push softmax toward extreme values (a single weight near 1, the rest near 0), which makes gradients tiny and slows learning. Dividing by `sqrt(d_k)` keeps scores in a well-behaved range so gradients stay healthy.

## Why softmax

Raw dot products can be any real number. Softmax converts them into a proper probability distribution: every weight is positive and all weights for a token sum to 1. The output is a clean **weighted average** (a convex combination) of the value vectors, which is numerically stable and easy to differentiate.

## Causal attention for GPT

Standard self-attention is bidirectional — a token can see past *and* future tokens. That's fine for understanding a complete sentence, but not for generation. GPT generates one token at a time, so it must only see tokens **before** the current one.

GPT uses **causal attention**: a triangular mask sets future-position scores to negative infinity before softmax, so each token can only attend to itself and earlier tokens. Without this mask, the model would "cheat" by looking at the answer.

## Further reading

- Vaswani et al., 2017 — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Book: [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)
