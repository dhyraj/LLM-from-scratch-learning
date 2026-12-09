# Day 7 — Transformer Blocks

> Independent learning notes. This is not a chapter summary; it is my own path through the ideas.
> For deeper reading: *Build a Large Language Model (From Scratch)* by Sebastian Raschka (Manning).
> Not affiliated with or endorsed by the author or publisher.

## Learning objectives

By the end of Day 7, you should be able to:

- List the parts inside one transformer block.
- Explain **residual connections**, **layer normalization**, and **feed-forward networks**.
- Walk through a **pre-norm** GPT-style transformer block.
- Track shapes through `(batch_size, seq_len, emb_dim)`.
- See why transformer blocks are stacked repeatedly in a GPT model.

## The question

Day 6 gave us one multi-head attention layer. But attention alone is not enough. What wraps attention, what adds capacity, and what keeps a deep network trainable?

## What is a transformer block?

A transformer block is the repeatable unit of a transformer. A GPT model stacks `N` identical blocks.

Each block has **two sublayers**:

1. **Causal multi-head attention** — tokens gather information from earlier tokens.
2. **Position-wise feed-forward network (FFN)** — each token is transformed independently.

Each sublayer is wrapped with:

- **Layer normalization**
- **Residual connection**
- **Dropout** during training

Input shape: `(batch_size, seq_len, emb_dim)`. Output shape: `(batch_size, seq_len, emb_dim)`. The token count and embedding dimension are unchanged; the representations get richer.

## GPT-style pre-norm block

```mermaid
graph TD
    X[Input embeddings] --> N1[LayerNorm 1]
    N1 --> A[Causal Multi-Head Attention]
    A --> D1[Dropout]
    D1 --> R1[Add residual]
    X --> R1
    R1 --> N2[LayerNorm 2]
    N2 --> FF[Feed-Forward Network]
    FF --> D2[Dropout]
    D2 --> R2[Add residual]
    R1 --> R2
    R2 --> O[Output embeddings]
```

Pseudocode for a **pre-norm** GPT-2-style block:

```python
def transformer_block(x, attention, feed_forward, norm1, norm2, dropout):
    # Attention sublayer
    shortcut = x
    x = norm1(x)
    x = attention(x)   # causal multi-head attention
    x = dropout(x)
    x = shortcut + x

    # Feed-forward sublayer
    shortcut = x
    x = norm2(x)
    x = feed_forward(x)
    x = dropout(x)
    x = shortcut + x

    return x
```

## Residual connections

A residual connection is simply `output = input + sublayer(input)`. Instead of replacing the old representation, the model adds a learned change to it.

Why it matters:

- **Gradient flow** — in deep networks, gradients can shrink toward zero. The `input +` path gives gradients a direct route backward.
- **Easier learning** — the sublayer can learn *corrections*, not rebuild everything from scratch.
- **Shape preservation** — `emb_dim` stays constant so blocks can stack.

## Layer normalization

Layer norm normalizes each token's embedding across its `emb_dim` features, independently of other tokens or batch items. Then it applies learned scale and shift.

```text
mean = average(x over emb_dim)
variance = average((x - mean)^2 over emb_dim)
output = ((x - mean) / sqrt(variance + epsilon)) * scale + shift
```

Unlike batch norm, layer norm does not depend on batch size or on other tokens in the sequence. It behaves the same in training and inference.

### Verified output

```python
import math

def layer_norm(x, eps=1e-5):
    mean = sum(x) / len(x)
    var = sum((v - mean) ** 2 for v in x) / len(x)
    inv = 1.0 / math.sqrt(var + eps)
    return [(v - mean) * inv for v in x]

x = [1.0, 2.0, 3.0, 4.0]
n = layer_norm(x)
residual = [a + b for a, b in zip(x, n)]  # n is a toy stand-in for sublayer output

print("x          :", [round(v, 4) for v in x])
print("layer_norm :", [round(v, 4) for v in n])
print("x + output :", [round(v, 4) for v in residual])
```

Actual output:

```text
x          : [1.0, 2.0, 3.0, 4.0]
layer_norm : [-1.3416, -0.4472, 0.4472, 1.3416]
x + output : [-0.3416, 1.5528, 3.4472, 5.3416]
```

Layer norm itself was introduced by [Ba et al., 2016](https://arxiv.org/abs/1607.06450).

## Feed-forward network

The FFN is applied independently to each token. It usually **expands**, **nonlinearity**, then **contracts**:

```text
Linear(emb_dim → 4 * emb_dim)
→ GELU
→ Linear(4 * emb_dim → emb_dim)
```

- `4 * emb_dim` is a common hidden size; other ratios exist.
- **GELU** is a smooth activation used by GPT-style models ([Hendrycks & Gimpel, 2016](https://arxiv.org/abs/1606.08415)).
- The FFN does not mix tokens; attention already mixed information across positions.
- The FFN adds per-token memory and capacity.

## Pre-norm vs. post-norm

- **Pre-norm** (`norm → sublayer → + residual`): GPT-2 style; more stable for deep transformers.
- **Post-norm** (`norm(sublayer + residual)`): used in the original Transformer paper; can be harder to train when very deep.

The original Transformer was introduced by [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762).

## How blocks form GPT

```mermaid
graph LR
    E[Token + positional embeddings] --> B1[Transformer block 1]
    B1 --> B2[Transformer block 2]
    B2 --> BN[Transformer block N]
    BN --> F[Final layer norm]
    F --> H[Output head: emb_dim → vocab_size]
    H --> P[Next-token logits]
```

A full GPT model is mostly repeated transformer blocks. Since every block preserves `(batch_size, seq_len, emb_dim)`, blocks can be stacked. Final layer norm stabilizes outputs; a linear output head maps each token's representation to vocabulary logits.

## Further reading

- Vaswani et al., 2017 — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Ba et al., 2016 — [Layer Normalization](https://arxiv.org/abs/1607.06450)
- He et al., 2016 — [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- Hendrycks & Gimpel, 2016 — [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415)
- Book: [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)
