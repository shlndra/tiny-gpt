# tiny-gpt

Minimal Pre-LN decoder-only GPT implemented in TypeScript over flat `Float32Array` buffers. Performs tokenization (character or BPE), forward inference, analytical backpropagation, AdamW updates, and checkpoint serialization directly in the browser without external ML frameworks or remote inference APIs.

**Live workbench:** https://tiny-gpt-swart.vercel.app

## Architecture

Follows the GPT-2 Pre-LayerNorm formulation with weight-tied output embeddings and zero biases on attention projections:

```text
tokens [T] ─► wte[tok] + wpe[pos] ─────────────────────────────────► x₀ [T, C]
                                                                        │
   ┌────────────────────────────────────────────────────────────────────┘
   │  repeat nLayer times:
   ▼
  LN₁ ─► QKV [C, 3C] ─► causal scaled dot-product attn (nHead) ─► Wo ─► (+)
                                                                        │
  LN₂ ─► fc₁ [C, 4C] ─► tanh-GELU ─► fc₂ [4C, C] ────────────────────► (+)
                                                                        │
   ┌────────────────────────────────────────────────────────────────────┘
   ▼
  LN_f ─► logits = x · wteᵀ [T, V] ─► softmax / cross-entropy
```

- **Attention:** `softmax(Q Kᵀ / √d_head + M) V` where `M[i, j] = -∞` for `j > i`.
- **Activation:** `0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))`.
- **Initialization:** `N(0, 0.02)` with residual projection weights (`wo`, `fc2`) scaled by `1 / √(2 * nLayer)`.
- **Optimizer:** Decoupled AdamW (`β₁=0.9, β₂=0.999, ε=1e-8`) with weight decay restricted to 2D parameter matrices, global L2 gradient clipping (`1.0`), linear warmup, and cosine LR decay.

## Bundled Checkpoints

Trained with [`scripts/pretrain.ts`](scripts/pretrain.ts) using deterministic seeds (`Mulberry32`):

| Preset | Corpus chars | Tokenizer | Config (`L/H/d/ctx`) | Params | Steps | Train loss | Val loss | Binary size |
|---|---:|---|---|---:|---:|---:|---:|---:|
| `shakespeare` | 12,435 | char (`V=61`) | `2 / 4 / 48 / 48` | 61,488 | 650 | 2.201 | 2.153 | 240.7 KB |
| `proverbs` | 4,546 | char (`V=48`) | `2 / 4 / 48 / 48` | 60,864 | 550 | 1.853 | 2.245 | 238.3 KB |
| `typescript` | 6,013 | char (`V=72`) | `2 / 4 / 48 / 48` | 62,016 | 600 | 0.924 | 1.961 | 242.8 KB |

## Binary Checkpoint Format (`TGPT` v1)

Implemented in [`src/gpt/checkpoint.ts`](src/gpt/checkpoint.ts) for bit-exact export/import without JSON float rounding:

| Byte offset | Type | Description |
|---|---|---|
| `0..4` | ASCII | Magic bytes `"TGPT"` |
| `4..8` | `uint32 LE` | Byte length `L` of UTF-8 metadata header |
| `8..8+L` | UTF-8 JSON | `version`, `config`, `tokenizer` (vocab + merges), loss metadata |
| `align4(8+L)..EOF` | `Float32 LE[]` | Contiguous flattened parameter tensors matching `TinyGPT.params` order |

## Running & Reproducing

```bash
npm ci
npm run typecheck    # tsc --noEmit
npm run test:gpt     # unit tests + finite-difference gradient check
npm run pretrain     # regenerate public/weights/*.bin and manifest
npm run dev          # http://localhost:3000
```

## Verification

`npm run test:gpt` ([`src/gpt/__tests__/gpt.test.ts`](src/gpt/__tests__/gpt.test.ts)) checks:

1. Analytical vs. central finite-difference gradients across every tensor (`wte`, `wpe`, `ln1`, `wqkv`, `wo`, `ln2`, `w1`, `b1`, `w2`, `b2`, `lnf`).
2. Strict causal invariance: modifying token `t+1` changes logits at positions `≤ t` by `< 1e-6`.
3. Overfitting convergence on a short sequence.
4. Character and BPE tokenizer round-trip fidelity (and sequence compression for BPE).
5. Softmax numerical stability, greedy decoding, and top-k/top-p filtering.
6. Bit-exact `TGPT` binary checkpoint round-trip.

## Design Tradeoffs & Limitations

- **Single-threaded CPU `Float32Array`:** Keeps the engine dependency-free and portable across every browser without WebGPU adapters, at the cost of limiting practical browser training to ~30K–150K parameter models.
- **No KV cache or dropout:** At `blockSize ≤ 64`, recomputing full attention per token takes single-digit milliseconds and simplifies gradient verification; dropout is omitted for deterministic finite-difference checks.
- **Small built-in corpora:** Preset weights demonstrate architecture behavior (syntax, line structure, punctuation clustering in `wte`), not general language modeling fluency.
- **Finite-difference precision:** Central differences on `Float32Array` weights use `ε = 2e-3` to balance truncation error against floating-point cancellation.

## Repository Layout

```text
src/gpt/
  model.ts        # Pre-LN Transformer forward, analytical backward, AdamW, cosine LR
  tokenizer.ts    # Character-level and trainable BPE tokenizers
  sampling.ts     # Temperature, top-k, and nucleus (top-p) sampling
  checkpoint.ts   # TGPT v1 aligned binary encoder/decoder
  trainer.ts      # Batch sampling, loss eval, synchronous trainer
  worker.ts       # Web Worker entry point for non-blocking browser training
  corpora.ts      # Built-in Shakespeare, Proverbs, and TypeScript texts
  rng.ts          # Seeded Mulberry32 PRNG and Box-Muller Gaussian sampler
  __tests__/      # Node test runner suite
scripts/
  pretrain.ts     # CLI trainer for bundled preset weights
```

## License

MIT
