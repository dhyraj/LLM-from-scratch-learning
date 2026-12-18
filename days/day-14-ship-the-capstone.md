# Day 14 — Ship the Capstone

> Independent learning notes. This is not a chapter summary; it is my own path through the ideas.
> For deeper reading: *Build a Large Language Model (From Scratch)* by Sebastian Raschka (Manning).
> Not affiliated with or endorsed by the author or publisher.

## Learning objectives

By the end of Day 14, you should be able to:

- Package a trained capstone model with its tokenizer, config, and metadata.
- Verify that a saved artifact loads and reproduces the expected output.
- Document data rights, limitations, and intended use.
- Write a release note that separates measured results from claims.
- Run a clean-room check from saved files without retraining.

## The question

The capstone can run in my notebook. What else must exist before someone else can load it, reproduce a result, and understand its limits?

## Ship the bundle, not just weights

A usable release contains more than a checkpoint:

```mermaid
graph LR
    A[Saved weights] --> L[Loader]
    T[Tokenizer and vocab] --> L
    C[Config and metadata] --> L
    L --> G[Generate and evaluate]
    G --> R[Release note]
```

- **Weights/checkpoint** — the trained parameters.
- **Tokenizer/vocabulary** — exact token mapping and unknown-token behavior.
- **Config** — architecture sizes, context length, decoding defaults, and preprocessing assumptions.
- **Metadata** — data source and rights, split rule, random seeds, library versions, training steps, and known limits.
- **Evaluation record** — baseline comparison, held-out metrics, fixed prompts/sample outputs, and representative failures.

Keep large or licensed artifacts out of git when needed, but record where they live, how large they are, and a checksum.

## Real save/load check

The check below saves a small NumPy array and a JSON metadata record, then reloads both and verifies the array round-trips. Python 3.15.2 with NumPy 2.5.4 produced the output shown.

```python
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

out = Path("capstone_release")
out.mkdir(exist_ok=True)
model = out / "model.npy"
meta = out / "metadata.json"

weights = np.arange(6)
np.save(model, weights)
record = {
    "python": sys.version.split()[0],
    "numpy": np.__version__,
    "platform": platform.machine(),
    "artifact_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
    "vocab": ["the", "cat", "dog", "sat", "ran", "."],
}
meta.write_text(json.dumps(record, indent=2) + "\n")

loaded = np.load(model)
print("saved:", model.name, model.stat().st_size, "bytes")
print("loaded_first:", int(loaded[0]), int(loaded[-1]))
print("roundtrip_ok:", bool(np.array_equal(loaded, weights)))
print("metadata_keys:", sorted(record.keys()))
print("sha256_prefix:", record["artifact_sha256"][:16])
```

Actual output:

```text
saved: model.npy 176 bytes
loaded_first: 0 5
roundtrip_ok: True
metadata_keys: ['artifact_sha256', 'numpy', 'platform', 'python', 'vocab']
sha256_prefix: 6d08883eb5b05b9d
```

The array `0..5` is a stand-in: a real release stores the trained GPT weights this way, excluding private data and secrets.

Why record a checksum? `sha256_prefix` lets a reader confirm they downloaded the same artifact. Metadata such as Python/NumPy versions and platform explain why a sampler may still produce a different token sequence across libraries.

## Release-note checklist

Before publishing, write down:

- **What changed** — base model, fine-tuning data/steps, and decoding defaults.
- **What was measured** — held-out set, scoring rule, baseline, and fixed-seed samples.
- **What failed** — representative bad generations and groups/contexts where the model is weak.
- **What not to use it for** — unsupported tasks, languages, or factual reliance beyond the training data.
- **How to reproduce** — install versions, load command, prompt examples, and expected metric/sample caveats.

## Limits

Shipping does not improve the model. A clean load proves packaging, not capability. Tiny synthetic data supports mechanics only; real releases need data rights, privacy review, contamination checks, and broader evaluation. Transformers and GPT-style pretraining are described by [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) and [Radford et al., 2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf); reproducible reporting is what makes a capstone trustworthy.

## Further reading

- Vaswani et al., 2017 — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Radford et al., 2019 — [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- Book: [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)
