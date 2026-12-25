import { TinyGPT, cosineLearningRate } from "./model";
import { SeededRNG } from "./rng";
import { sampleNextToken } from "./sampling";
import { Tokenizer } from "./tokenizer";
import type { SamplingConfig, TrainHyperparams, TrainPoint } from "./types";

export interface SplitDataset {
  trainIds: Int32Array;
  valIds: Int32Array;
}

export function splitEncodedCorpus(ids: number[], valSplit = 0.1, minBlock = 2): SplitDataset {
  if (ids.length < minBlock * 2) {
    // Tiny custom texts: use full sequence for both train and val with warning handled by UI
    const arr = Int32Array.from(ids);
    return { trainIds: arr, valIds: arr };
  }
  const splitIdx = Math.max(
    minBlock + 1,
    Math.min(ids.length - minBlock - 1, Math.floor(ids.length * (1 - valSplit)))
  );
  return {
    trainIds: Int32Array.from(ids.slice(0, splitIdx)),
    valIds: Int32Array.from(ids.slice(splitIdx)),
  };
}

export function sampleBatch(
  data: Int32Array,
  blockSize: number,
  batchSize: number,
  rng: SeededRNG
): { inputs: Int32Array[]; targets: Int32Array[] } {
  const maxT = Math.min(blockSize, data.length - 1);
  if (maxT < 1) {
    throw new Error("Dataset must contain at least 2 tokens to sample a batch.");
  }
  const maxStart = data.length - maxT - 1;
  const inputs: Int32Array[] = new Array(batchSize);
  const targets: Int32Array[] = new Array(batchSize);

  for (let b = 0; b < batchSize; b++) {
    const start = maxStart > 0 ? rng.nextInt(maxStart + 1) : 0;
    inputs[b] = data.subarray(start, start + maxT);
    targets[b] = data.subarray(start + 1, start + 1 + maxT);
  }
  return { inputs, targets };
}

export function evaluateLoss(
  model: TinyGPT,
  data: Int32Array,
  batchSize: number,
  evalBatches: number,
  seed = 999
): number {
  const rng = new SeededRNG(seed);
  let total = 0;
  let count = 0;
  for (let i = 0; i < evalBatches; i++) {
    const { inputs, targets } = sampleBatch(data, model.config.blockSize, batchSize, rng);
    for (let b = 0; b < batchSize; b++) {
      total += model.computeLoss(inputs[b], targets[b]);
      count += 1;
    }
  }
  return count > 0 ? total / count : 0;
}

export function generatePreview(
  model: TinyGPT,
  tokenizer: Tokenizer,
  prompt: string,
  maxNewTokens = 72,
  sampling: SamplingConfig = { temperature: 0.75, topK: 16, topP: 0.9, seed: 42 }
): string {
  const rng = new SeededRNG(sampling.seed ?? 42);
  let ids = tokenizer.encode(prompt);
  if (ids.length === 0) ids = [0];
  const promptLen = ids.length;
  const blockSize = model.config.blockSize;
  const V = model.config.vocabSize;

  for (let i = 0; i < maxNewTokens; i++) {
    const ctx = ids.length > blockSize ? ids.slice(ids.length - blockSize) : ids;
    const logits = model.forward(ctx);
    const lastOffset = (ctx.length - 1) * V;
    const lastLogits = logits.subarray(lastOffset, lastOffset + V);
    const { tokenId } = sampleNextToken(lastLogits, tokenizer.vocab, sampling, () => rng.next(), 4);
    ids.push(tokenId);
  }

  return tokenizer.decode(ids.slice(promptLen));
}

export function runTrainingStep(
  model: TinyGPT,
  dataset: SplitDataset,
  hyper: TrainHyperparams,
  step: number,
  rng: SeededRNG
): { trainLoss: number; lr: number; gradNorm: number; tokensProcessed: number } {
  const lr = cosineLearningRate(
    step,
    hyper.steps,
    hyper.learningRate,
    hyper.warmupRatio,
    hyper.minLearningRateRatio
  );
  const { inputs, targets } = sampleBatch(dataset.trainIds, model.config.blockSize, hyper.batchSize, rng);

  model.zeroGrad();
  const invB = 1 / hyper.batchSize;
  let trainLoss = 0;
  let tokensProcessed = 0;
  for (let b = 0; b < hyper.batchSize; b++) {
    trainLoss += model.forwardBackward(inputs[b], targets[b], invB) * invB;
    tokensProcessed += inputs[b].length;
  }

  const gradNorm = model.clipGradNorm(hyper.gradClip);
  model.stepAdamW(lr, 0.9, 0.999, 1e-8, hyper.weightDecay);

  return { trainLoss, lr, gradNorm, tokensProcessed };
}

export interface TrainCallbackEvent {
  point: TrainPoint;
  sample?: string;
}

/** Synchronous full training helper (used by Node pretrain script & tests). */
export function trainSync(
  model: TinyGPT,
  tokenizer: Tokenizer,
  dataset: SplitDataset,
  hyper: TrainHyperparams,
  previewPrompt: string,
  onProgress?: (event: TrainCallbackEvent) => void
): { points: TrainPoint[]; finalTrainLoss: number; finalValLoss: number } {
  const rng = new SeededRNG(hyper.seed);
  const points: TrainPoint[] = [];
  const startTime = Date.now();
  let lastValLoss = evaluateLoss(model, dataset.valIds, Math.min(4, hyper.batchSize), hyper.evalBatches, 999);
  let lastTrainLoss = lastValLoss;

  for (let step = 0; step < hyper.steps; step++) {
    const stepStart = Date.now();
    const res = runTrainingStep(model, dataset, hyper, step, rng);
    const stepMs = Math.max(0.1, Date.now() - stepStart);
    lastTrainLoss = res.trainLoss;

    const isEval = step === 0 || (step + 1) % hyper.evalInterval === 0 || step === hyper.steps - 1;
    let valLoss: number | null = null;
    if (isEval) {
      valLoss = evaluateLoss(model, dataset.valIds, Math.min(4, hyper.batchSize), hyper.evalBatches, 999);
      lastValLoss = valLoss;
    }

    const point: TrainPoint = {
      step: step + 1,
      trainLoss: res.trainLoss,
      valLoss,
      lr: res.lr,
      gradNorm: res.gradNorm,
      tokensPerSec: (res.tokensProcessed / stepMs) * 1000,
      elapsedMs: Date.now() - startTime,
    };

    if (isEval || (step + 1) % 25 === 0) {
      points.push(point);
      let sample: string | undefined;
      if (hyper.sampleInterval > 0 && ((step + 1) % hyper.sampleInterval === 0 || step === hyper.steps - 1)) {
        sample = generatePreview(model, tokenizer, previewPrompt, 80, {
          temperature: 0.75,
          topK: 16,
          topP: 0.9,
          seed: 42,
        });
      }
      onProgress?.({ point, sample });
    }
  }

  return { points, finalTrainLoss: lastTrainLoss, finalValLoss: lastValLoss };
}
