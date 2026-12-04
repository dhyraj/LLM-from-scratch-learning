# Day 6 — Multi-Head Attention

> Independent learning notes. This is not a chapter summary; it is my own path through the ideas.
> For deeper reading: *Build a Large Language Model (From Scratch)* by Sebastian Raschka (Manning).
> Not affiliated with or endorsed by the author or publisher.

## Learning objectives

By the end of Day 6, you should be able to:

- Explain why one attention head is not always enough.
- Describe how **multi-head attention** splits an embedding into `h` parallel attention heads.
- Track the shapes through splitting, per-head attention, concatenation, and output projection.
- Run a small pure-Python multi-head attention example and reproduce the real output.
- Recognize the learned projections `W_q`, `W_k`, `W_v`, and `W_o`.

## The question

Day 5 gave us one attention head. But a word can participate in many kinds of relationships at once. How can a model attend to syntax, semantics, coreference, and style simultaneously?

## Why multiple heads?

A single attention head produces one weighted summary per token. It learns one pattern. But language has several simultaneous structures:

- `"The cat sat on the mat"` — `"cat"` needs to connect to `"sat"` (subject–verb).
- `"she"` needs to connect to `"Mary"` (coreference).
- `"dog bites man"` vs. `"man bites dog"` needs word order.
- Pronouns, prepositions, and modifiers need different kinds of links.

**Multi-head attention** runs several attention heads in parallel. Each head has its own query/key/value projections, so each can learn a different type of relationship. The outputs are concatenated and projected back to `d_model`.

## How it works

Start with token embeddings `x` of shape `(num_tokens, d_model)`. For `h` heads, choose `d_head = d_model / h` (`d_model` must be divisible by `h`).

1. **Project** each token into Q, K, V using learned matrices `W_q`, `W_k`, `W_v`.
2. **Split** the `d_model` dimension into `h` chunks of size `d_head`.
3. **Apply attention independently** per head.
4. **Concatenate** head outputs back to `d_model`.
5. **Output projection** with a learned matrix `W_o` to mix information across heads.

```mermaid
graph TD
    X[Input token embeddings] --> P[Project Q K V]
    P --> S[Split into h heads]
    S --> H1[Head 1 attention]
    S --> H2[Head 2 attention]
    S --> H3[Head h attention]
    H1 --> C[Concatenate heads]
    H2 --> C
    H3 --> C
    C --> W[Output projection W_o]
    W --> O[Multi-head attention output]
```

### Shape walkthrough

```text
input:             (num_tokens, d_model)
Q, K, V:           (num_tokens, d_model)
split into heads:  (num_heads, num_tokens, d_head)
per-head output:   (num_heads, num_tokens, d_head)
concatenated:      (num_tokens, d_model)
after W_o:         (num_tokens, d_model)
```

In PyTorch, batches add a leading `batch_size`, so shapes are typically `(batch_size, num_tokens, d_model)`. The per-head layout is usually `(batch_size, num_heads, num_tokens, d_head)`.

## A real numeric example

Here is a tiny, runnable pure-Python multi-head attention computation. It uses two tokens, `d_model=4`, `num_heads=2`, and **identity projections** for readability. In a real model, `W_q`, `W_k`, `W_v`, and `W_o` are learned. The output shown is the actual output produced by running it.

```python
import math

def softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def mat_vec(M, v):
    return [dot(row, v) for row in M]

def attention(q_list, k_list, v_list):
    d_k = len(k_list[0])
    outs = []
    for q in q_list:
        scores = [dot(q, k) / math.sqrt(d_k) for k in k_list]
        w = softmax(scores)
        outs.append([
            sum(w[j] * v_list[j][d] for j in range(len(v_list)))
            for d in range(len(v_list[0]))
        ])
    return outs

def identity(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

# 2 tokens, d_model=4
X = [
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
]

num_heads = 2
d_model = 4
d_head = d_model // num_heads

W_q = identity(d_model)
W_k = identity(d_model)
W_v = identity(d_model)
W_o = identity(d_model)

Q = [mat_vec(W_q, x) for x in X]
K = [mat_vec(W_k, x) for x in X]
V = [mat_vec(W_v, x) for x in X]

head_outputs = []
for h in range(num_heads):
    q_h = [q[h*d_head:(h+1)*d_head] for q in Q]
    k_h = [k[h*d_head:(h+1)*d_head] for k in K]
    v_h = [v[h*d_head:(h+1)*d_head] for v in V]
    head_outputs.append(attention(q_h, k_h, v_h))

# Concatenate head outputs per token
concat = []
for token_idx in range(len(X)):
    concat.append([
        head_outputs[h][token_idx][d]
        for h in range(num_heads)
        for d in range(d_head)
    ])

# Output projection W_o (identity in this toy example)
final = [mat_vec(W_o, row) for row in concat]

print("concatenated:", [[round(x, 4) for x in row] for row in concat])
# concatenated: [[0.6698, 0.3302, 0.6698, 0.3302], [0.3302, 0.6698, 0.3302, 0.6698]]
print("final output:", [[round(x, 4) for x in row] for row in final])
# final output: [[0.6698, 0.3302, 0.6698, 0.3302], [0.3302, 0.6698, 0.3302, 0.6698]]
```

## Why the output projection matters

Concatenation restores `d_model`, but the model still needs to **mix information across heads**. `W_o` lets the network learn how to combine what each head learned. Without it, heads would stay separate. In the toy example, `W_o` is identity, so concatenation and final output match. In real transformers, `W_o` is trained.

## Causal masking still applies

Multi-head attention usually includes the same **causal mask** from Day 5 inside each head. Each token in each head can only attend to itself and earlier tokens. GPT uses causal multi-head attention for next-token generation.

## Further reading

- Vaswani et al., 2017 — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Book: [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)
