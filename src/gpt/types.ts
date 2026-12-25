export type TokenizerMode = "char" | "bpe";

export type PresetId = "shakespeare" | "proverbs" | "typescript" | "custom";

export interface GPTConfig {
  vocabSize: number;
  blockSize: number;
  nLayer: number;
  nHead: number;
  nEmbd: number;
  /** LayerNorm epsilon */
  eps: number;
  /** Optional random seed for deterministic weight initialization */
  seed?: number;
}

export interface SerializedTokenizer {
  mode: TokenizerMode;
  vocab: string[];
  /** Ordered BPE merge pairs as [leftTokenId, rightTokenId, mergedTokenId] */
  merges?: Array<[number, number, number]>;
}

export interface ParameterBreakdown {
  tokenEmbedding: number;
  positionEmbedding: number;
  attention: number;
  mlp: number;
  layerNorm: number;
  lmHead: number; // 0 when weight-tied to wte
  total: number;
}

export interface SamplingConfig {
  temperature: number; // 0 = greedy argmax
  topK: number; // 0 or >= vocabSize disables top-K
  topP: number; // 1.0 disables nucleus filtering
  seed?: number; // undefined = random each run
}

export interface TokenCandidate {
  id: number;
  token: string;
  display: string;
  logit: number;
  rawProb: number;
  filteredProb: number;
  kept: boolean;
  chosen: boolean;
}

export interface AttentionHeadSummary {
  layer: number;
  head: number;
  /** Average normalized attention entropy (0 = sharp focus, 1 = uniform) */
  entropy: number;
  /** Fraction of weight attending to the immediately previous token (j = i - 1) */
  prevTokenScore: number;
  /** Fraction of weight attending to position 0 (BOS / anchor) */
  firstTokenScore: number;
  /** Fraction of weight attending to self (j = i) */
  selfScore: number;
  label: string;
}

export interface ForwardInspection {
  tokens: number[];
  tokenStrings: string[];
  logits: Float32Array; // [T * V]
  /** Attention matrices: [layer][head] -> Float32Array of length T * T (row-major query x key) */
  attentions: Float32Array[][];
  headSummaries: AttentionHeadSummary[];
}

export interface GenerationStepTrace {
  position: number;
  contextTokens: number[];
  contextStrings: string[];
  chosenId: number;
  chosenToken: string;
  chosenDisplay: string;
  chosenProb: number;
  candidates: TokenCandidate[];
}

export interface CheckpointMetadata {
  version: 1;
  name: string;
  presetId: PresetId;
  config: GPTConfig;
  tokenizer: SerializedTokenizer;
  trainedSteps: number;
  trainLoss: number | null;
  valLoss: number | null;
  paramCount: number;
  createdAt: string;
}

export interface TrainHyperparams {
  steps: number;
  batchSize: number;
  learningRate: number;
  minLearningRateRatio: number;
  warmupRatio: number;
  weightDecay: number;
  gradClip: number;
  evalInterval: number;
  evalBatches: number;
  sampleInterval: number;
  valSplit: number;
  seed: number;
}

export interface TrainPoint {
  step: number;
  trainLoss: number;
  valLoss: number | null;
  lr: number;
  gradNorm: number;
  tokensPerSec: number;
  elapsedMs: number;
}

export interface EmbeddingNeighbor {
  id: number;
  token: string;
  display: string;
  similarity: number;
}

export interface PresetManifest {
  id: Exclude<PresetId, "custom">;
  label: string;
  tagline: string;
  weightsUrl: string;
  samplePrompts: string[];
  config: GPTConfig;
  paramCount: number;
  trainedSteps: number;
  trainLoss: number;
  valLoss: number;
  tokenizerMode: TokenizerMode;
  vocabSize: number;
}
