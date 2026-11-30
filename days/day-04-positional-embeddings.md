# Day 4 — Positional Embeddings

> Independent learning notes. This is not a chapter summary; it is my own path through the ideas.
> For deeper reading: *Build a Large Language Model (From Scratch)* by Sebastian Raschka (Manning).
> Not affiliated with or endorsed by the author or publisher.

## The question

Token embeddings turn words into vectors, but they have no sense of order. The sentences *"dog bites man"* and *"man bites dog"* would produce the same set of token embeddings. How does a transformer know which word came first?

## Why position matters

Self-attention compares every token against every other token at the same time. It has no built-in notion of first, second, or last — it sees a sequence as a set, not an ordered list. Without position information, the model cannot distinguish:

```text
The cat chased the dog.
The dog chased the cat.
```

To fix this, we add **positional embeddings** to the token embeddings:

```text
input embedding = token embedding + positional embedding
```

The addition is element-wise, so both vectors must have the same dimension.

## Absolute positional embeddings

OpenAI's GPT models use **learned absolute positional embeddings**. The model keeps a table with one row per position, up to a maximum `context_length` (1024 for GPT-2). During training, these vectors are learned just like token embeddings.

For a sequence of length `n`:

```python
context_length = 1024
embedding_dim = 768

pos_embedding_layer = torch.nn.Embedding(context_length, embedding_dim)

pos_ids = torch.arange(n)  # [0, 1, 2, ..., n-1]
pos_embeddings = pos_embedding_layer(pos_ids)
```

Each token gets the positional vector matching its index. Token 0 gets row 0, token 1 gets row 1, and so on.

### A concrete example

```python
token_embeddings = [
    [0.2, -0.1, 0.4],   # "dog"
    [0.5, 0.3, -0.2],   # "bites"
    [0.1, 0.7, -0.3],   # "man"
]

position_embeddings = [
    [0.0, 0.1, 0.0],    # position 0
    [0.1, 0.2, 0.1],    # position 1
    [0.2, 0.3, 0.2],    # position 2
]

input_embeddings = [
    [t + p for t, p in zip(token, position)]
    for token, position in zip(token_embeddings, position_embeddings)
]
# [[0.2, 0.0, 0.4], [0.6, 0.5, -0.1], [0.3, 1.0, -0.1]]
```

Now the same word in a different position gets a different input embedding because its positional vector differs.

## Absolute vs. relative positions

| Type | Idea | Strength |
|---|---|---|
| **Absolute** | Give each position (0, 1, 2, ...) its own vector | Simple; used by GPT models |
| **Relative** | Encode the distance between tokens | Better generalization to unseen sequence lengths |

- **Absolute** embeddings say "this token is at index 5." They are straightforward but can struggle if the model sees a longer sequence at inference than during training.
- **Relative** embeddings say "these two tokens are 3 apart." A model trained on relative positions can generalize better to sequence lengths it has not seen ([Shaw et al., 2018](https://arxiv.org/abs/1803.02155)).

Many modern LLMs use rotary position embeddings (RoPE), a relative scheme introduced in [Su et al., 2021](https://arxiv.org/abs/2104.09864). The GPT-2 style implementation in this book uses learned absolute positions instead.

## Context length

`context_length` is the maximum number of positions the model supports. The positional embedding table has one row per position:

```text
(context_length, embedding_dimension)
```

GPT-2 uses 1024 positions. A sequence longer than `context_length` cannot be represented because the table has no rows for positions beyond that. If you need longer inputs, you need a model trained with a larger context length or a relative position scheme that does not rely on a fixed table.

## The full input pipeline

```mermaid
graph TD
    A[Text] --> B[Tokenizer]
    B --> C[Token IDs]
    C --> D[Token embeddings]
    E[Position IDs] --> F[Positional embeddings]
    D --> G[Add element-wise]
    F --> G
    G --> H[Input embeddings]
    H --> I[Transformer]
```

## Further reading

- Vaswani et al., 2017 — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Shaw et al., 2018 — [Self-Attention with Relative Position Representations](https://arxiv.org/abs/1803.02155)
- Su et al., 2021 — [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- Radford et al., 2019 — [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- Book: [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)
