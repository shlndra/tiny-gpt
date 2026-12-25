# tiny-gpt

A real **decoder-only GPT Transformer** built from scratch in pure TypeScript (`Float32Array`) — zero ML libraries, zero API keys, runs and trains directly inside the browser.

## What's Inside

- **Decoder-Only Pre-LN GPT (`src/gpt/model.ts`)**
  - Token (`wte`) + learned positional (`wpe`) embeddings
  - Causal Multi-Head Self-Attention with fused QKV projection and scaled dot-product mask
  - Pre-LayerNorm and Final LayerNorm (`eps = 1e-5`)
  - 4× expansion Feed-Forward MLP with tanh-GELU activation
  - Weight-tied LM head (`logits = lnf(x) @ wteᵀ`)
  - Analytical backpropagation across every layer & decoupled AdamW optimizer with bias correction and L2 gradient clipping
  - Cosine learning rate decay with linear warmup
- **Dual Tokenizer (`src/gpt/tokenizer.ts`)**
  - Character-level tokenizer (clean, interpretable attention maps)
  - Trainable Byte-Pair Encoding (`Mini-BPE`) subword tokenizer
- **Binary Checkpoints (`src/gpt/checkpoint.ts`)**
  - Bit-exact `TGPT` v1 binary format (JSON metadata header + aligned `Float32Array` weights)
  - Export/import `.bin` checkpoints straight from the UI
- **Pre-trained Presets (`public/weights/`)**
  - `shakespeare.bin` — plays, soliloquies, and sonnets
  - `proverbs.bin` — classic short aphorisms and maxims
  - `typescript.bin` — idiomatic TypeScript functions, types, and algorithms
- **Interactive Studio UI (`src/components/`)**
  - **Generate** — streaming decoding, **Step +1** single-token decoding, interactive token-level probability inspector (raw vs filtered by temperature / top-k / top-p), tokenization chip view
  - **Train Live** — non-blocking Web Worker training on built-in or custom pasted corpora with live train/val loss curve, uniform random baseline `ln(V)`, gradient norm, throughput, and sample evolution snapshots
  - **Inspect** — high-DPI causal self-attention heatmaps per layer/head (plus averaged), heuristic head labels, architecture parameter breakdown, and `wte` cosine-similarity nearest neighbors

## Local Development

```bash
npm install
npm run test:gpt    # Runs tokenizer, causal mask, overfitting, checkpoint & finite-difference gradient checks
npm run pretrain    # Re-trains public/weights/*.bin and src/gpt/pretrained-manifest.json
npm run dev         # Starts Next.js dev server at http://localhost:3000
```

## Verification

`npm run test:gpt` verifies analytical gradients against central finite differences across every parameter tensor (`wte`, `wpe`, `ln1`, `wqkv`, `wo`, `ln2`, `w1`, `b1`, `w2`, `b2`, `lnf`), strict causal masking invariance, loss reduction on memorization, BPE/char round-trip tokenization, sampling constraints, and bit-exact binary checkpoint serialization.

## Project Structure

```text
src/
  gpt/
    types.ts              # Shared config, trace, attention, and checkpoint types
    rng.ts                # Deterministic Mulberry32 PRNG + Box-Muller Gaussian
    tokenizer.ts          # Char & trainable Mini-BPE tokenizer
    model.ts              # Pre-LN GPT Transformer forward/backward/AdamW
    sampling.ts           # Softmax, temperature, top-k, and top-p decoding
    checkpoint.ts         # Bit-exact TGPT binary checkpoint encoder/decoder
    corpora.ts            # Built-in Shakespeare, Proverbs, and TypeScript corpora
    trainer.ts            # Shared batch sampler, evaluator, and training step logic
    worker.ts             # Browser Web Worker for non-blocking live training
    pretrained-manifest.json
    __tests__/gpt.test.ts
  components/
    TinyGPTStudio.tsx
    GenerateView.tsx
    TrainView.tsx
    InspectView.tsx
    LossChart.tsx
    AttentionCanvas.tsx
scripts/
  pretrain.ts             # Node.js pretraining script for default checkpoints
public/weights/
  shakespeare.bin
  proverbs.bin
  typescript.bin
```
