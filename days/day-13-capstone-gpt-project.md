# Day 13 — Capstone GPT Project

> Independent learning notes. This is not a chapter summary; it is my own path through the ideas.
> For deeper reading: *Build a Large Language Model (From Scratch)* by Sebastian Raschka (Manning).
> Not affiliated with or endorsed by the author or publisher.

## Learning objectives

By the end of Day 13, you should be able to:

- Scope a small end-to-end GPT project that fits the available compute.
- Build a data, tokenizer, and split pipeline with roundtrip and leakage checks.
- Establish a simple baseline before training a transformer.
- Replace the baseline with the Day 8 GPT model while keeping the same training, generation, and evaluation harness.
- Document data, seeds, versions, metrics, and failures.

## The question

Days 1–12 built the pieces separately. How do they become one project I can run, inspect, compare, and evaluate?

## Scope the capstone small

Use a character- or word-level GPT on a small amount of text you have the right to use: your own writing, synthetic text, or public-domain text. The goal is a working learning loop and an honest baseline comparison, not a frontier-scale model.

```mermaid
graph LR
    T[Text] --> Tok[Tokenizer]
    Tok --> IDs[Token IDs]
    IDs --> Split[Train Val Test]
    Split --> Base[Bigram baseline]
    Split --> GPT[GPT model]
    Base --> Eval[Evaluate]
    GPT --> Train[Training loop]
    Train --> Gen[Generation]
    Gen --> Eval
```

## Milestones

1. **Data record** — save the raw text source and note its license or origin.
2. **Tokenizer check** — encode, decode, and verify the text round-trips. Record vocabulary size and unknown-token handling.
3. **Leakage-resistant splits** — split by sentence or document, not random tokens, so validation text is genuinely unseen.
4. **Baseline** — train a bigram next-token model. Record held-out loss/perplexity and a few samples.
5. **GPT smoke test, then short run** — run the Day 8 shape check, then train briefly while logging loss at fixed step intervals.
6. **Evaluate and report** — compare held-out metrics with the baseline, inspect greedy and sampled generations with fixed prompts/seeds, and keep representative failures.

## Real pipeline smoke test

Before training a transformer, run the same pipeline with a word-bigram baseline. This checks data handling, token IDs, splitting, held-out scoring, and generation in one small script. Python 3.15.2 with NumPy 2.5.4 produced the output shown.

```python
import numpy as np

train_text = "the cat sat . the cat ran . the dog sat . the dog ran . "
val_text = "the dog ran . the cat sat . "
words = ["the", "cat", "dog", "sat", "ran", "."]
stoi = {w: i for i, w in enumerate(words)}
itos = {i: w for w, i in stoi.items()}
vocab = len(words)

def encode(s):
    return np.array([stoi[w] for w in s.split()], dtype=np.int64)

def decode(ids):
    return " ".join(itos[int(i)] for i in ids)

train_ids = encode(train_text)
val_ids = encode(val_text)

counts = np.full((vocab, vocab), 0.1)  # smoothing for unseen transitions
for a, b in zip(train_ids[:-1], train_ids[1:]):
    counts[a, b] += 1
probs = counts / counts.sum(axis=1, keepdims=True)

loss = float(-np.log(probs[val_ids[:-1], val_ids[1:]]).mean())
print("train tokens:", len(train_ids), "val tokens:", len(val_ids))
print("roundtrip ok:", decode(train_ids) == train_text.strip())
print(f"val loss {loss:.4f}  ppl {np.exp(loss):.4f}")

rng = np.random.default_rng(5)
out = [stoi["the"]]
for _ in range(11):
    out.append(int(rng.choice(vocab, p=probs[out[-1]])))
print("sample:", decode(out))
```

Actual output:

```text
train tokens: 16 val tokens: 8
roundtrip ok: True
val loss 0.5522  ppl 1.7371
sample: the dog ran . the cat sat . the cat . the
```

The pipeline works end to end: tokenization round-trips, held-out perplexity is computable, and generation follows taught sentence patterns with local errors. For the GPT milestone, replace transition counts with learned embeddings, causal multi-head attention, the Day 9 training loop, Day 10 decoding, and Day 12 evaluation. Keep the data split and scoring fixed so comparisons mean something.

## Limits

Tiny synthetic text proves mechanics, not language ability. Random token splits would leak nearby context between train and validation. With real text, tokenizer choice, data rights, compute, and contamination become central constraints. A successful capstone is a reproducible loop, a baseline comparison, and honest failure examples.

## Further reading

- Vaswani et al., 2017 — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Radford et al., 2019 — [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- Book: [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)
