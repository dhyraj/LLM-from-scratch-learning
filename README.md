# LLM from Scratch — Learning Notes

An independent, project-driven path through LLM fundamentals. These notes are inspired by *Build a Large Language Model (From Scratch)* by Sebastian Raschka, but they follow their own day-by-day flow and use original examples.

## Index

| Day | Topic | Notes |
|---:|---|---|
| 1 | Introduction to LLMs | [Day 1 — Introduction to LLMs](days/day-01-introduction-to-llms.md) |
| 2 | From Text to Token IDs | [Day 2 — From Text to Token IDs](days/day-02-from-text-to-token-ids.md) |
| 3 | From Token IDs to Input Embeddings | [Day 3 — From Token IDs to Input Embeddings](days/day-03-from-token-ids-to-input-embeddings.md) |
| 4 | Positional Embeddings | [Day 4 — Positional Embeddings](days/day-04-positional-embeddings.md) |
| 5 | Attention | [Day 5 — Attention](days/day-05-attention.md) |
| 6 | Multi-Head Attention | [Day 6 — Multi-Head Attention](days/day-06-multi-head-attention.md) |
| 7 | Transformer Blocks | [Day 7 — Transformer Blocks](days/day-07-transformer-blocks.md) |
| 8 | Full GPT Model | [Day 8 — Full GPT Model](days/day-08-full-gpt-model.md) |
| 9 | Training Loop | [Day 9 — Training Loop](days/day-09-training-loop.md) |
| 10 | Generation and Sampling | [Day 10 — Generation and Sampling](days/day-10-generation-and-sampling.md) |
| 11 | Fine-Tuning | [Day 11 — Fine-Tuning](days/day-11-fine-tuning.md) |
| 12 | Evaluation | [Day 12 — Evaluation](days/day-12-evaluation.md) |
| 13 | Capstone GPT Project | [Day 13 — Capstone GPT Project](days/day-13-capstone-gpt-project.md) |
| 14 | Ship the Capstone | [Day 14 — Ship the Capstone](days/day-14-ship-the-capstone.md) |

## Learning path

```mermaid
graph LR
    D1[Day 1: Introduction to LLMs] --> D2[Day 2: Text to Token IDs]
    D2 --> D3[Day 3: Input Embeddings]
    D3 --> D4[Day 4: Positional Embeddings]
    D4 --> D5[Day 5: Attention]
    D5 --> D6[Day 6: Multi-Head Attention]
    D6 --> D7[Day 7: Transformer Blocks]
    D7 --> D8[Day 8: Full GPT Model]
    D8 --> D9[Day 9: Training Loop]
    D9 --> D10[Day 10: Generation and Sampling]
    D10 --> D11[Day 11: Fine-Tuning]
    D11 --> D12[Day 12: Evaluation]
    D12 --> D13[Day 13: Capstone GPT Project]
    D13 --> D14[Day 14: Ship the Capstone]
```

## How this repo works

- Each day is a short, self-contained note.
- Examples are real and reproducible, and public papers are linked and checked.
- Flow diagrams use Mermaid and render directly on GitHub.
- The book is a reference for deeper reading, not the structure of the notes.
- See [instruction.md](instruction.md) for the writing, citation, and URL-checking policy.

## Source

- Book: [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch) by Sebastian Raschka (Manning).
- Official code: [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) (Apache-2.0).

These notes are independent study material and are not affiliated with or endorsed by the author or publisher.
