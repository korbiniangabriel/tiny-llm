# tiny-llm

A character-level GPT-style transformer, built from scratch in pure PyTorch.
Trains on Tiny Shakespeare in ~5 minutes on a laptop CPU. The notebook walks
through every mechanical piece of a small language model — tokenizer, batched
next-token prediction, single-head causal attention, multi-head attention,
transformer blocks, training loop, autoregressive generation, and a KV-cache
implementation with measured speedup.

No `HuggingFace`, no `nn.Transformer`, no `nn.MultiheadAttention` — every
operation visible, every tensor shape printed.

## Results

| Metric | Value |
|--------|-------|
| Total parameters | 215,873 |
| Architecture | 4 transformer blocks · 4 heads · n_embd=64 · ctx=128 |
| Optimizer | AdamW, lr=3e-4 |
| Training iterations | 5,000 |
| Training time (CPU, 8 threads) | ~5 min |
| Random-init loss | 4.17 |
| Bigram baseline final loss | ~2.46 |
| **Mini-GPT final train loss** | **1.86** |
| **Mini-GPT final val loss** | **1.96** |
| KV-cache speedup at generation | ~2.5–3.5× (CPU, varies by run) |

## What's inside

| File | Purpose |
|------|---------|
| `transformer_from_scratch.ipynb` | The full notebook, executed top-to-bottom (cell outputs included). |
| `build_notebook.py` | Programmatic builder for the notebook. Edit and regenerate. |
| `input.txt` | Tiny Shakespeare corpus (cached on first run). |
| `pyproject.toml` / `uv.lock` | Pinned dependencies (PyTorch, NumPy, Matplotlib, Jupyter). |

## Notebook contents

1. PyTorch + deep-learning primer (tensors, `nn.Module`, autograd, optimizers, shapes).
2. Setup, data ingestion, character-level tokenizer.
3. Train/val split, batched window sampling with shifted-by-1 targets.
4. Bigram baseline — the loss floor (~2.46).
5. Single attention head from scratch — Q, K, V projections, scaled dot-product, causal mask, weight-matrix visualization.
6. Multi-head attention.
7. Transformer block — pre-LayerNorm attention + residual, position-wise FFN + residual.
8. Mini-GPT — token + positional embeddings, stacked blocks, final LayerNorm, linear head.
9. Training loop with AdamW and periodic train/val evaluation.
10. Naive autoregressive generation with temperature.
11. **Bonus: KV cache** — implementation, growing-cache demo, greedy correctness check, measured speedup.

Each section has a Q&A panel for PyTorch / DL fundamentals (logits,
cross-entropy, `@torch.no_grad()`, `.to(device)`, `loss.backward()`, residual
connections, etc.).

## Run it

Requires [`uv`](https://github.com/astral-sh/uv).

```bash
uv sync
uv run jupyter notebook transformer_from_scratch.ipynb
```

To regenerate the notebook from the build script and re-execute end-to-end:

```bash
uv run python build_notebook.py
uv run jupyter nbconvert --to notebook --execute --inplace transformer_from_scratch.ipynb
```

## What this implementation deliberately does NOT use

- `HuggingFace transformers`
- `torch.nn.Transformer`, `torch.nn.MultiheadAttention`, `F.scaled_dot_product_attention`
- GPU (everything on CPU; laptop-friendly model sizing)
- BPE / SentencePiece tokenization (character-level keeps the vocab visible)
- Learning-rate schedules, dropout, mixed precision, FlashAttention, distributed training

These are all listed as next-step experiments inside the notebook.

## Acknowledgements

Pedagogy follows Andrej Karpathy's [*Let's build GPT*](https://www.youtube.com/watch?v=kCc8FmEb1nY) lecture and [`nanoGPT`](https://github.com/karpathy/nanoGPT). Architecture from
Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017).
