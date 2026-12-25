import { formatTokenDisplay } from "./rng";
import type { SamplingConfig, TokenCandidate } from "./types";

export function softmax(logits: ArrayLike<number>): Float32Array {
  const n = logits.length;
  const out = new Float32Array(n);
  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(logits[i] - maxVal);
    out[i] = e;
    sum += e;
  }
  const inv = 1 / (sum || 1);
  for (let i = 0; i < n; i++) out[i] *= inv;
  return out;
}

/**
 * Sample the next token from logits using temperature, top-K, and top-P (nucleus) filtering.
 * Returns both raw probabilities (softmax at T=1) and filtered probabilities for UI inspection.
 */
export function sampleNextToken(
  logits: ArrayLike<number>,
  vocab: string[],
  config: SamplingConfig,
  randomFn: () => number = Math.random,
  inspectTopN = 8
): { tokenId: number; chosenProb: number; candidates: TokenCandidate[] } {
  const V = logits.length;
  const rawProbs = softmax(logits);

  // Greedy decoding when temperature <= 0 or topK === 1
  if (config.temperature <= 0 || config.topK === 1) {
    let bestId = 0;
    let bestLogit = -Infinity;
    for (let i = 0; i < V; i++) {
      if (logits[i] > bestLogit) {
        bestLogit = logits[i];
        bestId = i;
      }
    }

    const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => rawProbs[b] - rawProbs[a]);
    const topSlice = order.slice(0, Math.min(inspectTopN, V));
    if (!topSlice.includes(bestId)) topSlice[topSlice.length - 1] = bestId;

    const candidates: TokenCandidate[] = topSlice.map((id) => {
      const token = vocab[id] ?? "";
      return {
        id,
        token,
        display: formatTokenDisplay(token),
        logit: logits[id],
        rawProb: rawProbs[id],
        filteredProb: id === bestId ? 1 : 0,
        kept: id === bestId,
        chosen: id === bestId,
      };
    });
    return { tokenId: bestId, chosenProb: rawProbs[bestId], candidates };
  }

  // Temperature scaling
  const invT = 1 / Math.max(config.temperature, 0.01);
  const scaled = new Float32Array(V);
  for (let i = 0; i < V; i++) scaled[i] = logits[i] * invT;
  const tempProbs = softmax(scaled);

  // Rank descending by temperature-scaled probability
  const ranked = Array.from({ length: V }, (_, i) => i).sort((a, b) => tempProbs[b] - tempProbs[a]);

  // Apply Top-K cutoff
  const effectiveK = config.topK > 0 ? Math.min(config.topK, V) : V;
  const keptFlags = new Uint8Array(V);
  const keptIds: number[] = [];

  // Apply Top-P (nucleus) cutoff on the Top-K set (always keep at least 1 token)
  const targetP = Math.max(0.01, Math.min(1, config.topP));
  let cumProb = 0;
  for (let r = 0; r < effectiveK; r++) {
    const id = ranked[r];
    keptFlags[id] = 1;
    keptIds.push(id);
    cumProb += tempProbs[id];
    if (cumProb >= targetP && keptIds.length >= 1) break;
  }

  // Renormalize filtered distribution
  const filteredProbs = new Float32Array(V);
  let keptSum = 0;
  for (const id of keptIds) keptSum += tempProbs[id];
  const invKept = 1 / (keptSum || 1);
  for (const id of keptIds) filteredProbs[id] = tempProbs[id] * invKept;

  // Categorical draw
  const u = randomFn();
  let acc = 0;
  let chosenId = keptIds[keptIds.length - 1];
  for (const id of keptIds) {
    acc += filteredProbs[id];
    if (u <= acc) {
      chosenId = id;
      break;
    }
  }

  // Build top candidate rows for visualization (ensure chosen token is always visible)
  const topIds = ranked.slice(0, Math.min(inspectTopN, V));
  if (!topIds.includes(chosenId)) {
    topIds[topIds.length - 1] = chosenId;
  }

  const candidates: TokenCandidate[] = topIds.map((id) => {
    const token = vocab[id] ?? "";
    return {
      id,
      token,
      display: formatTokenDisplay(token),
      logit: logits[id],
      rawProb: rawProbs[id],
      filteredProb: filteredProbs[id],
      kept: keptFlags[id] === 1,
      chosen: id === chosenId,
    };
  });

  return { tokenId: chosenId, chosenProb: filteredProbs[chosenId], candidates };
}
