import { SeededRNG, formatTokenDisplay } from "./rng";
import type {
  AttentionHeadSummary,
  EmbeddingNeighbor,
  ForwardInspection,
  GPTConfig,
  ParameterBreakdown,
} from "./types";

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);
const GELU_COEFF = 0.044715;

export interface Param {
  name: string;
  data: Float32Array;
  grad: Float32Array;
  m: Float32Array; // AdamW 1st moment
  v: Float32Array; // AdamW 2nd moment
  rows: number;
  cols: number;
  decay: boolean; // Decoupled weight decay (true for 2D weights, false for norms/biases)
}

interface LayerParams {
  ln1g: Param;
  ln1b: Param;
  wqkv: Param; // [C, 3C]
  wo: Param; // [C, C]
  ln2g: Param;
  ln2b: Param;
  w1: Param; // [C, 4C]
  b1: Param; // [4C]
  w2: Param; // [4C, C]
  b2: Param; // [C]
}

interface LayerCache {
  xIn: Float32Array;
  ln1Mean: Float32Array;
  ln1Rstd: Float32Array;
  ln1Out: Float32Array;
  qkv: Float32Array;
  probs: Float32Array; // [nHead * T * T]
  attnOut: Float32Array;
  xMid: Float32Array;
  ln2Mean: Float32Array;
  ln2Rstd: Float32Array;
  ln2Out: Float32Array;
  fc1Pre: Float32Array;
  fc1Act: Float32Array;
}

function makeParam(name: string, rows: number, cols: number, decay: boolean): Param {
  const size = rows * cols;
  return {
    name,
    data: new Float32Array(size),
    grad: new Float32Array(size),
    m: new Float32Array(size),
    v: new Float32Array(size),
    rows,
    cols,
    decay,
  };
}

function makeLayerCache(T: number, C: number, nHead: number): LayerCache {
  const ffn = 4 * C;
  return {
    xIn: new Float32Array(T * C),
    ln1Mean: new Float32Array(T),
    ln1Rstd: new Float32Array(T),
    ln1Out: new Float32Array(T * C),
    qkv: new Float32Array(T * 3 * C),
    probs: new Float32Array(nHead * T * T),
    attnOut: new Float32Array(T * C),
    xMid: new Float32Array(T * C),
    ln2Mean: new Float32Array(T),
    ln2Rstd: new Float32Array(T),
    ln2Out: new Float32Array(T * C),
    fc1Pre: new Float32Array(T * ffn),
    fc1Act: new Float32Array(T * ffn),
  };
}

/**
 * Real decoder-only Pre-LN GPT Transformer implemented from scratch in TypeScript.
 *
 * Architecture per layer (weight-tied lm_head = wte^T):
 *   x = x + MultiHeadCausalAttention(LayerNorm(x))
 *   x = x + MLP_GELU(LayerNorm(x))
 *   logits = LayerNorm(x) @ wte^T
 */
export class TinyGPT {
  readonly config: GPTConfig;
  readonly headDim: number;
  readonly ffnDim: number;

  readonly wte: Param;
  readonly wpe: Param;
  readonly layers: LayerParams[];
  readonly lnfg: Param;
  readonly lnfb: Param;
  readonly params: Param[];

  private adamStep = 0;

  // Scratchpad buffers sized lazily for sequence length T during training/backward
  private cacheT = 0;
  private layerCaches: LayerCache[] = [];
  private xBuf = new Float32Array(0);
  private lnfMean = new Float32Array(0);
  private lnfRstd = new Float32Array(0);
  private lnfOut = new Float32Array(0);
  private logitsBuf = new Float32Array(0);
  private probsBuf = new Float32Array(0);
  private dLogits = new Float32Array(0);
  private dX = new Float32Array(0);
  private dNext = new Float32Array(0);
  private dNormOut = new Float32Array(0);
  private dFfn = new Float32Array(0);
  private dAttnOut = new Float32Array(0);
  private dQkv = new Float32Array(0);
  private dProbsRow = new Float32Array(0);
  private dScoresRow = new Float32Array(0);

  constructor(config: GPTConfig) {
    if (config.nEmbd % config.nHead !== 0) {
      throw new Error(`nEmbd (${config.nEmbd}) must be divisible by nHead (${config.nHead}).`);
    }
    if (config.vocabSize < 1 || config.blockSize < 1 || config.nLayer < 1) {
      throw new Error("vocabSize, blockSize, and nLayer must be positive integers.");
    }

    this.config = { ...config };
    this.headDim = config.nEmbd / config.nHead;
    this.ffnDim = 4 * config.nEmbd;

    const V = config.vocabSize;
    const B = config.blockSize;
    const C = config.nEmbd;
    const F = this.ffnDim;

    this.wte = makeParam("wte", V, C, true);
    this.wpe = makeParam("wpe", B, C, true);
    this.layers = [];
    this.params = [this.wte, this.wpe];

    for (let l = 0; l < config.nLayer; l++) {
      const layer: LayerParams = {
        ln1g: makeParam(`h.${l}.ln1.g`, 1, C, false),
        ln1b: makeParam(`h.${l}.ln1.b`, 1, C, false),
        wqkv: makeParam(`h.${l}.attn.qkv`, C, 3 * C, true),
        wo: makeParam(`h.${l}.attn.proj`, C, C, true),
        ln2g: makeParam(`h.${l}.ln2.g`, 1, C, false),
        ln2b: makeParam(`h.${l}.ln2.b`, 1, C, false),
        w1: makeParam(`h.${l}.mlp.fc1`, C, F, true),
        b1: makeParam(`h.${l}.mlp.b1`, 1, F, false),
        w2: makeParam(`h.${l}.mlp.fc2`, F, C, true),
        b2: makeParam(`h.${l}.mlp.b2`, 1, C, false),
      };
      this.layers.push(layer);
      this.params.push(
        layer.ln1g,
        layer.ln1b,
        layer.wqkv,
        layer.wo,
        layer.ln2g,
        layer.ln2b,
        layer.w1,
        layer.b1,
        layer.w2,
        layer.b2
      );
    }

    this.lnfg = makeParam("lnf.g", 1, C, false);
    this.lnfb = makeParam("lnf.b", 1, C, false);
    this.params.push(this.lnfg, this.lnfb);

    this.initWeights(config.seed ?? 42);
  }

  /** GPT-2 initialization: N(0, 0.02), residual projections scaled by 1/sqrt(2*nLayer). */
  initWeights(seed = 42): void {
    const rng = new SeededRNG(seed);
    const std = 0.02;
    const residualStd = 0.02 / Math.sqrt(2 * this.config.nLayer);

    for (const p of this.params) {
      if (p.name.endsWith(".g")) {
        p.data.fill(1);
      } else if (p.name.endsWith(".b") || p.name.endsWith(".b1") || p.name.endsWith(".b2")) {
        p.data.fill(0);
      } else {
        const s = p.name.endsWith(".proj") || p.name.endsWith(".fc2") ? residualStd : std;
        for (let i = 0; i < p.data.length; i++) {
          p.data[i] = rng.nextGaussian() * s;
        }
      }
      p.grad.fill(0);
      p.m.fill(0);
      p.v.fill(0);
    }
    this.adamStep = 0;
  }

  get totalParams(): number {
    let total = 0;
    for (const p of this.params) total += p.data.length;
    return total;
  }

  parameterBreakdown(): ParameterBreakdown {
    const { vocabSize: V, blockSize: B, nLayer: L, nEmbd: C } = this.config;
    const tokenEmbedding = V * C;
    const positionEmbedding = B * C;
    const attention = L * (C * 3 * C + C * C);
    const mlp = L * (C * 4 * C + 4 * C + 4 * C * C + C);
    const layerNorm = (2 * L + 1) * (2 * C);
    const lmHead = 0; // Weight-tied to wte
    const total = tokenEmbedding + positionEmbedding + attention + mlp + layerNorm + lmHead;
    return { tokenEmbedding, positionEmbedding, attention, mlp, layerNorm, lmHead, total };
  }

  getAdamStep(): number {
    return this.adamStep;
  }

  setAdamStep(step: number): void {
    this.adamStep = step;
  }

  private ensureCache(T: number): void {
    if (T <= this.cacheT) return;
    const C = this.config.nEmbd;
    const V = this.config.vocabSize;
    const F = this.ffnDim;
    const H = this.config.nHead;
    this.cacheT = T;
    this.layerCaches = Array.from({ length: this.config.nLayer }, () => makeLayerCache(T, C, H));
    this.xBuf = new Float32Array(T * C);
    this.lnfMean = new Float32Array(T);
    this.lnfRstd = new Float32Array(T);
    this.lnfOut = new Float32Array(T * C);
    this.logitsBuf = new Float32Array(T * V);
    this.probsBuf = new Float32Array(T * V);
    this.dLogits = new Float32Array(T * V);
    this.dX = new Float32Array(T * C);
    this.dNext = new Float32Array(T * C);
    this.dNormOut = new Float32Array(T * C);
    this.dFfn = new Float32Array(T * F);
    this.dAttnOut = new Float32Array(T * C);
    this.dQkv = new Float32Array(T * 3 * C);
    this.dProbsRow = new Float32Array(T);
    this.dScoresRow = new Float32Array(T);
  }

  private layerNormForward(
    x: Float32Array,
    gamma: Float32Array,
    beta: Float32Array,
    out: Float32Array,
    means: Float32Array,
    rstds: Float32Array,
    T: number,
    C: number
  ): void {
    const eps = this.config.eps;
    for (let t = 0; t < T; t++) {
      const off = t * C;
      let mean = 0;
      for (let c = 0; c < C; c++) mean += x[off + c];
      mean /= C;
      means[t] = mean;

      let variance = 0;
      for (let c = 0; c < C; c++) {
        const diff = x[off + c] - mean;
        variance += diff * diff;
      }
      variance /= C;
      const rstd = 1 / Math.sqrt(variance + eps);
      rstds[t] = rstd;

      for (let c = 0; c < C; c++) {
        const xhat = (x[off + c] - mean) * rstd;
        out[off + c] = xhat * gamma[c] + beta[c];
      }
    }
  }

  private layerNormBackward(
    x: Float32Array,
    gamma: Float32Array,
    means: Float32Array,
    rstds: Float32Array,
    dOut: Float32Array,
    dX: Float32Array,
    dGamma: Float32Array,
    dBeta: Float32Array,
    T: number,
    C: number
  ): void {
    for (let t = 0; t < T; t++) {
      const off = t * C;
      const mean = means[t];
      const rstd = rstds[t];
      let sum1 = 0;
      let sum2 = 0;
      for (let c = 0; c < C; c++) {
        const xhat = (x[off + c] - mean) * rstd;
        const doVal = dOut[off + c];
        dGamma[c] += doVal * xhat;
        dBeta[c] += doVal;
        const dxhat = doVal * gamma[c];
        sum1 += dxhat;
        sum2 += dxhat * xhat;
      }
      const scale = rstd / C;
      for (let c = 0; c < C; c++) {
        const xhat = (x[off + c] - mean) * rstd;
        const dxhat = dOut[off + c] * gamma[c];
        dX[off + c] += scale * (C * dxhat - sum1 - xhat * sum2);
      }
    }
  }

  /**
   * Forward pass over token IDs (length T <= blockSize).
   * Writes activations into internal scratch buffers and returns logits slice [T * V].
   */
  forward(tokens: ArrayLike<number>): Float32Array {
    const T = tokens.length;
    if (T < 1 || T > this.config.blockSize) {
      throw new Error(`Sequence length ${T} must be in [1, ${this.config.blockSize}].`);
    }
    this.ensureCache(T);

    const C = this.config.nEmbd;
    const V = this.config.vocabSize;
    const H = this.config.nHead;
    const hd = this.headDim;
    const F = this.ffnDim;
    const attnScale = 1 / Math.sqrt(hd);
    const wte = this.wte.data;
    const wpe = this.wpe.data;
    const xBuf = this.xBuf;

    // 1. Token + positional embedding lookup
    for (let t = 0; t < T; t++) {
      const tok = tokens[t];
      if (tok < 0 || tok >= V) {
        throw new Error(`Token ID ${tok} out of bounds for vocabSize ${V}.`);
      }
      const tokOff = tok * C;
      const posOff = t * C;
      for (let c = 0; c < C; c++) {
        xBuf[posOff + c] = wte[tokOff + c] + wpe[posOff + c];
      }
    }

    // 2. Transformer layers
    const C3 = 3 * C;
    for (let l = 0; l < this.config.nLayer; l++) {
      const p = this.layers[l];
      const cache = this.layerCaches[l];

      // Save input for residual and LN1 backward
      cache.xIn.set(xBuf.subarray(0, T * C), 0);

      // LN1
      this.layerNormForward(
        cache.xIn,
        p.ln1g.data,
        p.ln1b.data,
        cache.ln1Out,
        cache.ln1Mean,
        cache.ln1Rstd,
        T,
        C
      );

      // QKV projection: [T, C] @ [C, 3C] -> [T, 3C]
      const ln1Out = cache.ln1Out;
      const wqkv = p.wqkv.data;
      const qkv = cache.qkv;
      for (let t = 0; t < T; t++) {
        const xOff = t * C;
        const qOff = t * C3;
        qkv.fill(0, qOff, qOff + C3);
        for (let c = 0; c < C; c++) {
          const xv = ln1Out[xOff + c];
          const wOff = c * C3;
          for (let j = 0; j < C3; j++) {
            qkv[qOff + j] += xv * wqkv[wOff + j];
          }
        }
      }

      // Causal Multi-Head Self-Attention
      const probs = cache.probs;
      const attnOut = cache.attnOut;
      attnOut.fill(0, 0, T * C);

      for (let h = 0; h < H; h++) {
        const hs = h * hd;
        const hProbOff = h * T * T;
        for (let t = 0; t < T; t++) {
          const qOff = t * C3 + hs;
          const pRow = hProbOff + t * T;

          // Compute scaled dot products for causal keys s <= t
          let maxScore = -Infinity;
          for (let s = 0; s <= t; s++) {
            const kOff = s * C3 + C + hs;
            let dot = 0;
            for (let d = 0; d < hd; d++) {
              dot += qkv[qOff + d] * qkv[kOff + d];
            }
            const score = dot * attnScale;
            probs[pRow + s] = score;
            if (score > maxScore) maxScore = score;
          }

          // Masked softmax over s <= t
          let sumExp = 0;
          for (let s = 0; s <= t; s++) {
            const e = Math.exp(probs[pRow + s] - maxScore);
            probs[pRow + s] = e;
            sumExp += e;
          }
          const invSum = 1 / sumExp;
          for (let s = 0; s <= t; s++) {
            probs[pRow + s] *= invSum;
          }
          for (let s = t + 1; s < T; s++) {
            probs[pRow + s] = 0;
          }

          // Weighted sum of values
          const outOff = t * C + hs;
          for (let s = 0; s <= t; s++) {
            const w = probs[pRow + s];
            const vOff = s * C3 + 2 * C + hs;
            for (let d = 0; d < hd; d++) {
              attnOut[outOff + d] += w * qkv[vOff + d];
            }
          }
        }
      }

      // Output projection + residual: xMid = xIn + attnOut @ wo
      const wo = p.wo.data;
      const xMid = cache.xMid;
      for (let t = 0; t < T; t++) {
        const off = t * C;
        for (let c = 0; c < C; c++) xMid[off + c] = cache.xIn[off + c];
        for (let c = 0; c < C; c++) {
          const av = attnOut[off + c];
          const wOff = c * C;
          for (let j = 0; j < C; j++) {
            xMid[off + j] += av * wo[wOff + j];
          }
        }
      }

      // LN2
      this.layerNormForward(
        xMid,
        p.ln2g.data,
        p.ln2b.data,
        cache.ln2Out,
        cache.ln2Mean,
        cache.ln2Rstd,
        T,
        C
      );

      // MLP FC1 + GELU tanh approximation
      const ln2Out = cache.ln2Out;
      const w1 = p.w1.data;
      const b1 = p.b1.data;
      const fc1Pre = cache.fc1Pre;
      const fc1Act = cache.fc1Act;
      for (let t = 0; t < T; t++) {
        const xOff = t * C;
        const fOff = t * F;
        for (let j = 0; j < F; j++) fc1Pre[fOff + j] = b1[j];
        for (let c = 0; c < C; c++) {
          const xv = ln2Out[xOff + c];
          const wOff = c * F;
          for (let j = 0; j < F; j++) {
            fc1Pre[fOff + j] += xv * w1[wOff + j];
          }
        }
        for (let j = 0; j < F; j++) {
          const x = fc1Pre[fOff + j];
          const u = SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x);
          fc1Act[fOff + j] = 0.5 * x * (1 + Math.tanh(u));
        }
      }

      // MLP FC2 + residual: xBuf = xMid + fc1Act @ w2 + b2
      const w2 = p.w2.data;
      const b2 = p.b2.data;
      for (let t = 0; t < T; t++) {
        const off = t * C;
        const fOff = t * F;
        for (let c = 0; c < C; c++) xBuf[off + c] = xMid[off + c] + b2[c];
        for (let j = 0; j < F; j++) {
          const hv = fc1Act[fOff + j];
          const wOff = j * C;
          for (let c = 0; c < C; c++) {
            xBuf[off + c] += hv * w2[wOff + c];
          }
        }
      }
    }

    // 3. Final LayerNorm
    this.layerNormForward(
      xBuf,
      this.lnfg.data,
      this.lnfb.data,
      this.lnfOut,
      this.lnfMean,
      this.lnfRstd,
      T,
      C
    );

    // 4. Weight-tied LM head: logits = lnfOut @ wte^T -> [T, V]
    const logits = this.logitsBuf;
    const lnfOut = this.lnfOut;
    for (let t = 0; t < T; t++) {
      const xOff = t * C;
      const lOff = t * V;
      for (let v = 0; v < V; v++) {
        const wOff = v * C;
        let dot = 0;
        for (let c = 0; c < C; c++) {
          dot += lnfOut[xOff + c] * wte[wOff + c];
        }
        logits[lOff + v] = dot;
      }
    }

    return logits.subarray(0, T * V);
  }

  /** Forward pass that also extracts a standalone snapshot of all attention maps & head summaries. */
  inspect(tokens: ArrayLike<number>, tokenStrings: string[]): ForwardInspection {
    const T = tokens.length;
    const logitsView = this.forward(tokens);
    const logits = new Float32Array(logitsView);
    const H = this.config.nHead;
    const attentions: Float32Array[][] = [];
    const headSummaries: AttentionHeadSummary[] = [];

    for (let l = 0; l < this.config.nLayer; l++) {
      const layerAttn: Float32Array[] = [];
      const probs = this.layerCaches[l].probs;
      for (let h = 0; h < H; h++) {
        const off = h * T * T;
        const mat = new Float32Array(probs.subarray(off, off + T * T));
        layerAttn.push(mat);

        // Compute behavioral summary stats for this head (skip t=0 for prev-token score)
        let totalEnt = 0;
        let entCount = 0;
        let prevSum = 0;
        let prevCount = 0;
        let firstSum = 0;
        let selfSum = 0;

        for (let t = 0; t < T; t++) {
          const row = t * T;
          firstSum += mat[row];
          selfSum += mat[row + t];
          if (t >= 1) {
            prevSum += mat[row + t - 1];
            prevCount += 1;
            let ent = 0;
            for (let s = 0; s <= t; s++) {
              const p = mat[row + s];
              if (p > 1e-12) ent -= p * Math.log(p);
            }
            const maxEnt = Math.log(t + 1);
            totalEnt += maxEnt > 0 ? ent / maxEnt : 0;
            entCount += 1;
          }
        }

        const entropy = entCount > 0 ? totalEnt / entCount : 0;
        const prevTokenScore = prevCount > 0 ? prevSum / prevCount : 0;
        const firstTokenScore = T > 0 ? firstSum / T : 0;
        const selfScore = T > 0 ? selfSum / T : 0;

        let label = "Balanced context";
        if (prevTokenScore > 0.45) label = "Previous-token head";
        else if (firstTokenScore > 0.5) label = "BOS / anchor head";
        else if (selfScore > 0.48) label = "Self-focus head";
        else if (entropy < 0.45) label = "Sharp pattern head";
        else if (entropy > 0.82) label = "Broad context head";

        headSummaries.push({ layer: l, head: h, entropy, prevTokenScore, firstTokenScore, selfScore, label });
      }
      attentions.push(layerAttn);
    }

    return {
      tokens: Array.from(tokens),
      tokenStrings: [...tokenStrings],
      logits,
      attentions,
      headSummaries,
    };
  }

  /** Compute average cross-entropy loss without running backward. */
  computeLoss(inputs: ArrayLike<number>, targets: ArrayLike<number>): number {
    const T = inputs.length;
    const V = this.config.vocabSize;
    const logits = this.forward(inputs);
    let loss = 0;
    for (let t = 0; t < T; t++) {
      const off = t * V;
      let maxLogit = -Infinity;
      for (let v = 0; v < V; v++) {
        const val = logits[off + v];
        if (val > maxLogit) maxLogit = val;
      }
      let sumExp = 0;
      for (let v = 0; v < V; v++) {
        sumExp += Math.exp(logits[off + v] - maxLogit);
      }
      const target = targets[t];
      loss += Math.log(sumExp) - (logits[off + target] - maxLogit);
    }
    return loss / T;
  }

  zeroGrad(): void {
    for (const p of this.params) {
      p.grad.fill(0);
    }
  }

  /**
   * Forward + exact analytical backward pass for one sequence, accumulating gradients
   * scaled by `batchScale` (typically `1 / batchSize`). Returns sequence mean cross-entropy loss.
   */
  forwardBackward(
    tokens: ArrayLike<number>,
    targets: ArrayLike<number>,
    batchScale = 1
  ): number {
    const T = tokens.length;
    const C = this.config.nEmbd;
    const V = this.config.vocabSize;
    const H = this.config.nHead;
    const hd = this.headDim;
    const F = this.ffnDim;
    const C3 = 3 * C;
    const attnScale = 1 / Math.sqrt(hd);

    const logits = this.forward(tokens);
    const probs = this.probsBuf;
    const dLogits = this.dLogits;
    const posScale = batchScale / T;

    // 1. Softmax + cross-entropy loss + dLogits
    let totalLoss = 0;
    for (let t = 0; t < T; t++) {
      const off = t * V;
      let maxLogit = -Infinity;
      for (let v = 0; v < V; v++) {
        const val = logits[off + v];
        if (val > maxLogit) maxLogit = val;
      }
      let sumExp = 0;
      for (let v = 0; v < V; v++) {
        const e = Math.exp(logits[off + v] - maxLogit);
        probs[off + v] = e;
        sumExp += e;
      }
      const invSum = 1 / sumExp;
      const target = targets[t];
      for (let v = 0; v < V; v++) {
        const p = probs[off + v] * invSum;
        probs[off + v] = p;
        dLogits[off + v] = (v === target ? p - 1 : p) * posScale;
      }
      totalLoss += -Math.log(Math.max(probs[off + target], 1e-30));
    }

    // 2. Weight-tied LM head backward: logits = lnfOut @ wte^T
    const wteData = this.wte.data;
    const wteGrad = this.wte.grad;
    const lnfOut = this.lnfOut;
    const dNormOut = this.dNormOut;
    dNormOut.fill(0, 0, T * C);

    for (let t = 0; t < T; t++) {
      const lOff = t * V;
      const xOff = t * C;
      for (let v = 0; v < V; v++) {
        const dl = dLogits[lOff + v];
        const wOff = v * C;
        for (let c = 0; c < C; c++) {
          dNormOut[xOff + c] += dl * wteData[wOff + c];
          wteGrad[wOff + c] += dl * lnfOut[xOff + c];
        }
      }
    }

    // 3. Final LayerNorm backward
    const dX = this.dX;
    dX.fill(0, 0, T * C);
    this.layerNormBackward(
      this.xBuf,
      this.lnfg.data,
      this.lnfMean,
      this.lnfRstd,
      dNormOut,
      dX,
      this.lnfg.grad,
      this.lnfb.grad,
      T,
      C
    );

    // 4. Transformer layers backward (reverse order)
    const dNext = this.dNext;
    const dFfn = this.dFfn;
    const dAttnOut = this.dAttnOut;
    const dQkv = this.dQkv;
    const dProbsRow = this.dProbsRow;
    const dScoresRow = this.dScoresRow;

    for (let l = this.config.nLayer - 1; l >= 0; l--) {
      const p = this.layers[l];
      const cache = this.layerCaches[l];

      // Residual after MLP: dNext holds grad w.r.t. xMid
      dNext.set(dX.subarray(0, T * C), 0);

      // MLP FC2 backward: y = fc1Act @ w2 + b2
      const w2Data = p.w2.data;
      const w2Grad = p.w2.grad;
      const b2Grad = p.b2.grad;
      const fc1Act = cache.fc1Act;
      dFfn.fill(0, 0, T * F);

      for (let t = 0; t < T; t++) {
        const off = t * C;
        const fOff = t * F;
        for (let c = 0; c < C; c++) {
          b2Grad[c] += dX[off + c];
        }
        for (let j = 0; j < F; j++) {
          const wOff = j * C;
          const hv = fc1Act[fOff + j];
          let gradA = 0;
          for (let c = 0; c < C; c++) {
            const dy = dX[off + c];
            gradA += dy * w2Data[wOff + c];
            w2Grad[wOff + c] += hv * dy;
          }
          dFfn[fOff + j] = gradA;
        }
      }

      // GELU backward
      const fc1Pre = cache.fc1Pre;
      for (let i = 0; i < T * F; i++) {
        const x = fc1Pre[i];
        const x2 = x * x;
        const u = SQRT_2_OVER_PI * (x + GELU_COEFF * x * x2);
        const th = Math.tanh(u);
        const sech2 = 1 - th * th;
        const du = SQRT_2_OVER_PI * (1 + 3 * GELU_COEFF * x2);
        const geluGrad = 0.5 * (1 + th) + 0.5 * x * sech2 * du;
        dFfn[i] *= geluGrad;
      }

      // MLP FC1 backward: pre = ln2Out @ w1 + b1
      const w1Data = p.w1.data;
      const w1Grad = p.w1.grad;
      const b1Grad = p.b1.grad;
      const ln2Out = cache.ln2Out;
      dNormOut.fill(0, 0, T * C);

      for (let t = 0; t < T; t++) {
        const xOff = t * C;
        const fOff = t * F;
        for (let j = 0; j < F; j++) {
          b1Grad[j] += dFfn[fOff + j];
        }
        for (let c = 0; c < C; c++) {
          const xv = ln2Out[xOff + c];
          const wOff = c * F;
          let gx = 0;
          for (let j = 0; j < F; j++) {
            const dh = dFfn[fOff + j];
            gx += dh * w1Data[wOff + j];
            w1Grad[wOff + j] += xv * dh;
          }
          dNormOut[xOff + c] = gx;
        }
      }

      // LN2 backward accumulates into dNext (grad w.r.t. xMid)
      this.layerNormBackward(
        cache.xMid,
        p.ln2g.data,
        cache.ln2Mean,
        cache.ln2Rstd,
        dNormOut,
        dNext,
        p.ln2g.grad,
        p.ln2b.grad,
        T,
        C
      );

      // Residual after attention: dX will now accumulate grad w.r.t. xIn
      dX.set(dNext.subarray(0, T * C), 0);

      // Attention output projection backward: y = attnOut @ wo
      const woData = p.wo.data;
      const woGrad = p.wo.grad;
      const attnOut = cache.attnOut;
      dAttnOut.fill(0, 0, T * C);

      for (let t = 0; t < T; t++) {
        const off = t * C;
        for (let c = 0; c < C; c++) {
          const av = attnOut[off + c];
          const wOff = c * C;
          let ga = 0;
          for (let j = 0; j < C; j++) {
            const dy = dNext[off + j];
            ga += dy * woData[wOff + j];
            woGrad[wOff + j] += av * dy;
          }
          dAttnOut[off + c] = ga;
        }
      }

      // Causal Multi-Head Self-Attention backward
      const qkv = cache.qkv;
      const attnProbs = cache.probs;
      dQkv.fill(0, 0, T * C3);

      for (let h = 0; h < H; h++) {
        const hs = h * hd;
        const hProbOff = h * T * T;
        for (let t = 0; t < T; t++) {
          const pRow = hProbOff + t * T;
          const outOff = t * C + hs;

          // dProbs and dV
          for (let s = 0; s <= t; s++) {
            const w = attnProbs[pRow + s];
            const vOff = s * C3 + 2 * C + hs;
            let dp = 0;
            for (let d = 0; d < hd; d++) {
              const dao = dAttnOut[outOff + d];
              dp += dao * qkv[vOff + d];
              dQkv[vOff + d] += w * dao;
            }
            dProbsRow[s] = dp;
          }

          // Softmax backward
          let dot = 0;
          for (let s = 0; s <= t; s++) {
            dot += attnProbs[pRow + s] * dProbsRow[s];
          }
          for (let s = 0; s <= t; s++) {
            dScoresRow[s] = attnProbs[pRow + s] * (dProbsRow[s] - dot);
          }

          // dQ and dK
          const qOff = t * C3 + hs;
          for (let s = 0; s <= t; s++) {
            const coeff = dScoresRow[s] * attnScale;
            const kOff = s * C3 + C + hs;
            for (let d = 0; d < hd; d++) {
              dQkv[qOff + d] += coeff * qkv[kOff + d];
              dQkv[kOff + d] += coeff * qkv[qOff + d];
            }
          }
        }
      }

      // QKV projection backward: qkv = ln1Out @ wqkv
      const wqkvData = p.wqkv.data;
      const wqkvGrad = p.wqkv.grad;
      const ln1Out = cache.ln1Out;
      dNormOut.fill(0, 0, T * C);

      for (let t = 0; t < T; t++) {
        const xOff = t * C;
        const qOff = t * C3;
        for (let c = 0; c < C; c++) {
          const xv = ln1Out[xOff + c];
          const wOff = c * C3;
          let gx = 0;
          for (let j = 0; j < C3; j++) {
            const dq = dQkv[qOff + j];
            gx += dq * wqkvData[wOff + j];
            wqkvGrad[wOff + j] += xv * dq;
          }
          dNormOut[xOff + c] = gx;
        }
      }

      // LN1 backward accumulates into dX (grad w.r.t. xIn)
      this.layerNormBackward(
        cache.xIn,
        p.ln1g.data,
        cache.ln1Mean,
        cache.ln1Rstd,
        dNormOut,
        dX,
        p.ln1g.grad,
        p.ln1b.grad,
        T,
        C
      );
    }

    // 5. Token + positional embedding backward
    const wpeGrad = this.wpe.grad;
    for (let t = 0; t < T; t++) {
      const tokOff = tokens[t] * C;
      const posOff = t * C;
      for (let c = 0; c < C; c++) {
        const g = dX[posOff + c];
        wteGrad[tokOff + c] += g;
        wpeGrad[posOff + c] += g;
      }
    }

    return totalLoss / T;
  }

  /** Global L2 gradient clipping. Returns pre-clip gradient norm. */
  clipGradNorm(maxNorm = 1.0): number {
    let normSq = 0;
    for (const p of this.params) {
      const g = p.grad;
      for (let i = 0; i < g.length; i++) normSq += g[i] * g[i];
    }
    const norm = Math.sqrt(normSq);
    if (maxNorm > 0 && norm > maxNorm && Number.isFinite(norm)) {
      const scale = maxNorm / (norm + 1e-6);
      for (const p of this.params) {
        const g = p.grad;
        for (let i = 0; i < g.length; i++) g[i] *= scale;
      }
    }
    return norm;
  }

  /** Decoupled AdamW update with bias correction. */
  stepAdamW(
    lr: number,
    beta1 = 0.9,
    beta2 = 0.999,
    eps = 1e-8,
    weightDecay = 0.01
  ): void {
    this.adamStep += 1;
    const bc1 = 1 - Math.pow(beta1, this.adamStep);
    const bc2 = 1 - Math.pow(beta2, this.adamStep);
    const oneMinusB1 = 1 - beta1;
    const oneMinusB2 = 1 - beta2;

    for (const p of this.params) {
      const data = p.data;
      const grad = p.grad;
      const m = p.m;
      const v = p.v;
      const wd = p.decay ? lr * weightDecay : 0;

      for (let i = 0; i < data.length; i++) {
        const g = grad[i];
        const mi = beta1 * m[i] + oneMinusB1 * g;
        const vi = beta2 * v[i] + oneMinusB2 * g * g;
        m[i] = mi;
        v[i] = vi;
        const mHat = mi / bc1;
        const vHat = vi / bc2;
        if (wd !== 0) {
          data[i] -= wd * data[i];
        }
        data[i] -= lr * (mHat / (Math.sqrt(vHat) + eps));
      }
    }
  }

  /** Find nearest tokens in learned wte embedding space by cosine similarity. */
  nearestEmbeddings(tokenId: number, vocab: string[], topN = 8): EmbeddingNeighbor[] {
    const V = this.config.vocabSize;
    const C = this.config.nEmbd;
    if (tokenId < 0 || tokenId >= V) return [];

    const wte = this.wte.data;
    const targetOff = tokenId * C;
    let targetNormSq = 0;
    for (let c = 0; c < C; c++) {
      const x = wte[targetOff + c];
      targetNormSq += x * x;
    }
    const targetNorm = Math.sqrt(targetNormSq) || 1;

    const results: EmbeddingNeighbor[] = [];
    for (let v = 0; v < V; v++) {
      if (v === tokenId) continue;
      const off = v * C;
      let dot = 0;
      let normSq = 0;
      for (let c = 0; c < C; c++) {
        const a = wte[targetOff + c];
        const b = wte[off + c];
        dot += a * b;
        normSq += b * b;
      }
      const norm = Math.sqrt(normSq) || 1;
      const token = vocab[v] ?? "";
      results.push({
        id: v,
        token,
        display: formatTokenDisplay(token),
        similarity: dot / (targetNorm * norm),
      });
    }

    results.sort((a, b) => b.similarity - a.similarity);
    return results.slice(0, topN);
  }

  /** Flatten all parameter Float32Arrays contiguously into one buffer (exact copy). */
  getFlatWeights(): Float32Array {
    const out = new Float32Array(this.totalParams);
    let offset = 0;
    for (const p of this.params) {
      out.set(p.data, offset);
      offset += p.data.length;
    }
    return out;
  }

  /** Load contiguous Float32Array weights into model parameters. */
  setFlatWeights(flat: Float32Array): void {
    const expected = this.totalParams;
    if (flat.length !== expected) {
      throw new Error(`Weight buffer length mismatch: expected ${expected}, got ${flat.length}.`);
    }
    let offset = 0;
    for (const p of this.params) {
      p.data.set(flat.subarray(offset, offset + p.data.length), 0);
      offset += p.data.length;
    }
  }
}

export function cosineLearningRate(
  step: number,
  maxSteps: number,
  maxLr: number,
  warmupRatio: number,
  minLrRatio: number
): number {
  const minLr = maxLr * minLrRatio;
  const warmupSteps = Math.max(1, Math.floor(maxSteps * warmupRatio));
  if (step < warmupSteps) {
    return maxLr * ((step + 1) / warmupSteps);
  }
  if (step >= maxSteps) {
    return minLr;
  }
  const progress = (step - warmupSteps) / Math.max(1, maxSteps - warmupSteps);
  const coeff = 0.5 * (1 + Math.cos(Math.PI * progress));
  return minLr + coeff * (maxLr - minLr);
}
