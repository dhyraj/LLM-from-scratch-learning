# Day 8 — Full GPT Model

> Independent learning notes. This is not a chapter summary; it is my own path through the ideas.
> For deeper reading: *Build a Large Language Model (From Scratch)* by Sebastian Raschka (Manning).
> Not affiliated with or endorsed by the author or publisher.

## Learning objectives

By the end of Day 8, you should be able to:

- Assemble embeddings, transformer blocks, final norm, and output head into a GPT-style model.
- Track shapes from token IDs to vocabulary logits.
- Explain how the same forward pass supports training and generation.
- Run a tiny NumPy forward pass and reproduce its real logits.

## The question

Day 7 gave us one transformer block. How do blocks become a model that predicts the next token?

## The assembly

A GPT-style model has four stages:

1. **Embeddings** — look up a vector for each token ID, then add a positional vector.
2. **Transformer blocks** — repeat the Day 7 block `N` times. Each block uses causal attention, so position `t` only sees positions `≤ t`.
3. **Final layer norm** — normalize the last block's output before prediction.
4. **Output head** — a linear layer from `emb_dim` to `vocab_size`, producing one logit per vocabulary token at each position.

```mermaid
graph TD
    T[Token IDs] --> TE[Token embeddings]
    P[Position IDs] --> PE[Positional embeddings]
    TE --> ADD[Add]
    PE --> ADD
    ADD --> B1[Transformer block 1]
    B1 --> B2[Transformer block 2]
    B2 --> BN[Transformer block N]
    BN --> LN[Final layer norm]
    LN --> HEAD[Output head]
    HEAD --> LOGITS[Logits over vocabulary]
    LOGITS --> PROB[Next-token probabilities]
```

### Shape trace

```text
token IDs:          (batch, seq_len)
token embeddings:   (batch, seq_len, emb_dim)
positional vectors: (seq_len, emb_dim), broadcast over batch
after N blocks:     (batch, seq_len, emb_dim)
after final norm:   (batch, seq_len, emb_dim)
logits:             (batch, seq_len, vocab_size)
```

The head is linear and does **not** apply softmax. PyTorch's cross-entropy loss expects raw logits.

## Training: predict the next token

For an input sequence `t0 t1 t2`, the targets are shifted by one position:

```text
input:  t0  t1  t2
target: t1  t2  t3
```

The model produces logits at every position. Training compares each position's logits with its target token using cross-entropy. Because attention is causal, position `t` cannot peek at `t+1`, so the target is a genuine future token.

## Generation: reuse the forward pass

To generate text, we run the same model, take the logits at the **last** position, and choose a token:

- **Greedy:** pick the highest logit.
- **Sampling:** sample from the softmax distribution.
- **Top-k / temperature:** reshape the distribution before sampling.

Append the token and repeat. Training and generation share the architecture; only the selection rule differs.

## A real tiny forward pass

The following complete NumPy example is a **shape and pipeline check**, not a trained model. It uses one block, one attention head, and fixed random weights. Python 3.15.2 with NumPy 2.5.4 produced the output shown.

```python
import numpy as np
np.random.seed(0)

vocab_size, emb_dim, seq_len = 6, 4, 3
ids = np.array([1, 2, 3])

tok_emb = np.random.randn(vocab_size, emb_dim)
pos_emb = np.random.randn(seq_len, emb_dim)
Wq, Wk, Wv, Wo = (np.random.randn(emb_dim, emb_dim) for _ in range(4))
W1 = np.random.randn(emb_dim, 8)
b1 = np.zeros(8)
W2 = np.random.randn(8, emb_dim)
b2 = np.zeros(emb_dim)
Wout = np.random.randn(emb_dim, vocab_size)

def layer_norm(x, eps=1e-5):
    mean = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

x = tok_emb[ids] + pos_emb
print("embeddings:", x.shape)

# One pre-norm block with causal single-head attention and an FFN
h = layer_norm(x)
Q, K, V = h @ Wq, h @ Wk, h @ Wv
scores = Q @ K.T / np.sqrt(emb_dim)
mask = np.triu(np.ones((seq_len, seq_len)), k=1).astype(bool)
scores = np.where(mask, -1e9, scores)
x = x + softmax(scores) @ V @ Wo

h = layer_norm(x)
ffn = gelu(h @ W1 + b1) @ W2 + b2
x = x + ffn
print("after block:", x.shape)

x = layer_norm(x)
logits = x @ Wout
print("logits:", logits.shape)
print("last-token logits:", np.round(logits[-1], 4))
probs = softmax(logits[-1])
print("next-token id:", int(probs.argmax()), "probability:", round(float(probs.max()), 4))
```

Actual output:

```text
embeddings: (3, 4)
after block: (3, 4)
logits: (3, 6)
last-token logits: [ 0.1931 -4.1769  1.9624 -1.2201 -2.4262  0.4273]
next-token id: 2 probability: 0.6935
```

The predicted token is meaningless because the weights are random. What matters is the pipeline: token IDs become embeddings, blocks preserve shape, and the head produces `(3, 6)` logits.

## What scales

The recipe stays the same as models grow. GPT-2 ranges from 117M to 1.5B parameters; GPT-3 is 175B ([Radford et al., 2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf); [Brown et al., 2020](https://arxiv.org/abs/2005.14165)). More layers, wider embeddings, and more data increase capacity, but the forward pass still ends in vocabulary logits.

## Limits

Architecture is necessary but not sufficient. Tokenization, data quality, training time, and compute shape the final model. A randomly initialized GPT has the right shape and no language ability. Generation also predicts one token at a time; longer coherence comes from repetition, not planning.

## Further reading

- Vaswani et al., 2017 — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Radford et al., 2019 — [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- Brown et al., 2020 — [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- Book: [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)
