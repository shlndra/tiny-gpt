import { decodeCheckpoint, encodeCheckpoint } from "./checkpoint";
import { TinyGPT } from "./model";
import { SeededRNG } from "./rng";
import { Tokenizer } from "./tokenizer";
import { evaluateLoss, generatePreview, runTrainingStep, splitEncodedCorpus, type SplitDataset } from "./trainer";
import type { GPTConfig, PresetId, TokenizerMode, TrainHyperparams, TrainPoint } from "./types";

export type WorkerInboundMessage =
  | {
      type: "start";
      corpus: string;
      tokenizerMode: TokenizerMode;
      bpeVocabSize: number;
      config: Omit<GPTConfig, "vocabSize">;
      hyper: TrainHyperparams;
      previewPrompt: string;
      presetId: PresetId;
      /** Optional existing checkpoint bytes to resume/fine-tune instead of fresh random init */
      resumeCheckpoint?: ArrayBuffer;
      startStep?: number;
    }
  | { type: "pause" }
  | { type: "resume" }
  | { type: "stop" }
  | { type: "export" };

export type WorkerOutboundMessage =
  | {
      type: "initialized";
      vocabSize: number;
      paramCount: number;
      corpusTokens: number;
      trainTokens: number;
      valTokens: number;
      baselineLoss: number;
      tokenizer: ReturnType<Tokenizer["serialize"]>;
      config: GPTConfig;
    }
  | {
      type: "progress";
      point: TrainPoint;
      sample?: string;
      weights?: ArrayBuffer;
    }
  | {
      type: "checkpoint";
      buffer: ArrayBuffer;
      trainedSteps: number;
      trainLoss: number;
      valLoss: number;
    }
  | {
      type: "done";
      trainedSteps: number;
      trainLoss: number;
      valLoss: number;
      buffer: ArrayBuffer;
    }
  | { type: "paused"; step: number }
  | { type: "stopped"; step: number }
  | { type: "error"; message: string };

let model: TinyGPT | null = null;
let tokenizer: Tokenizer | null = null;
let dataset: SplitDataset | null = null;
let activeHyper: TrainHyperparams | null = null;
let activePrompt = "";
let activePreset: PresetId = "custom";
let rng = new SeededRNG(42);

let running = false;
let paused = false;
let currentStep = 0;
let startTime = 0;
let lastTrainLoss = 0;
let lastValLoss = 0;

function post(msg: WorkerOutboundMessage, transfer?: Transferable[]) {
  if (transfer && transfer.length > 0) {
    (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg, transfer);
  } else {
    (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg);
  }
}

function makeCheckpointBuffer(): ArrayBuffer {
  if (!model || !tokenizer) {
    throw new Error("Model is not initialized.");
  }
  const bytes = encodeCheckpoint(model, tokenizer, {
    name: `tiny-gpt-${activePreset}`,
    presetId: activePreset,
    trainedSteps: currentStep,
    trainLoss: lastTrainLoss,
    valLoss: lastValLoss,
    createdAt: new Date().toISOString(),
  });
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}

function pumpLoop() {
  if (!running || paused || !model || !tokenizer || !dataset || !activeHyper) return;

  const hyper = activeHyper;
  const totalSteps = hyper.steps;
  // Run a short chunk so pause/stop messages stay snappy
  const chunkEnd = Math.min(totalSteps, currentStep + 4);
  const chunkStart = performance.now();
  let chunkTokens = 0;

  while (currentStep < chunkEnd && running && !paused) {
    const res = runTrainingStep(model, dataset, hyper, currentStep, rng);
    currentStep += 1;
    lastTrainLoss = res.trainLoss;
    chunkTokens += res.tokensProcessed;

    const elapsedMs = performance.now() - startTime;
    const isEval =
      currentStep === 1 ||
      currentStep % hyper.evalInterval === 0 ||
      currentStep === totalSteps;
    const shouldEmit = isEval || currentStep % 5 === 0;

    if (shouldEmit) {
      let valLoss: number | null = null;
      if (isEval) {
        valLoss = evaluateLoss(
          model,
          dataset.valIds,
          Math.min(4, hyper.batchSize),
          Math.max(2, hyper.evalBatches),
          999
        );
        lastValLoss = valLoss;
      }

      const chunkElapsedSec = Math.max(0.001, (performance.now() - chunkStart) / 1000);
      const point: TrainPoint = {
        step: currentStep,
        trainLoss: res.trainLoss,
        valLoss,
        lr: res.lr,
        gradNorm: res.gradNorm,
        tokensPerSec: chunkTokens / chunkElapsedSec,
        elapsedMs,
      };

      let sample: string | undefined;
      if (
        hyper.sampleInterval > 0 &&
        (currentStep === 1 || currentStep % hyper.sampleInterval === 0 || currentStep === totalSteps)
      ) {
        sample = generatePreview(model, tokenizer, activePrompt, 72, {
          temperature: 0.75,
          topK: 16,
          topP: 0.9,
          seed: 42,
        });
      }

      post({ type: "progress", point, sample });
    }
  }

  if (currentStep >= totalSteps) {
    running = false;
    paused = false;
    const buffer = makeCheckpointBuffer();
    post(
      {
        type: "done",
        trainedSteps: currentStep,
        trainLoss: lastTrainLoss,
        valLoss: lastValLoss,
        buffer,
      },
      [buffer]
    );
    return;
  }

  if (running && !paused) {
    setTimeout(pumpLoop, 0);
  }
}

self.onmessage = (event: MessageEvent<WorkerInboundMessage>) => {
  const msg = event.data;
  try {
    if (msg.type === "start") {
      running = false;
      paused = false;
      activeHyper = msg.hyper;
      activePreset = msg.presetId;
      activePrompt = msg.previewPrompt || msg.corpus.slice(0, 12);
      rng = new SeededRNG(msg.hyper.seed);

      if (msg.resumeCheckpoint) {
        const loaded = decodeCheckpoint(msg.resumeCheckpoint);
        tokenizer = loaded.tokenizer;
        model = loaded.model;
        currentStep = msg.startStep ?? loaded.metadata.trainedSteps;
      } else {
        tokenizer = Tokenizer.train(msg.corpus, msg.tokenizerMode, msg.bpeVocabSize);
        const cfg: GPTConfig = {
          ...msg.config,
          vocabSize: tokenizer.vocabSize,
        };
        model = new TinyGPT(cfg);
        currentStep = 0;
      }

      const encoded = tokenizer.encode(msg.corpus);
      if (encoded.length < 8) {
        throw new Error("Corpus is too short after tokenization. Provide at least a couple of sentences.");
      }
      dataset = splitEncodedCorpus(encoded, msg.hyper.valSplit, Math.min(model.config.blockSize, 4));
      lastValLoss = evaluateLoss(model, dataset.valIds, 2, 2, 999);
      lastTrainLoss = lastValLoss;

      post({
        type: "initialized",
        vocabSize: tokenizer.vocabSize,
        paramCount: model.totalParams,
        corpusTokens: encoded.length,
        trainTokens: dataset.trainIds.length,
        valTokens: dataset.valIds.length,
        baselineLoss: Math.log(tokenizer.vocabSize),
        tokenizer: tokenizer.serialize(),
        config: model.config,
      });

      startTime = performance.now();
      running = true;
      setTimeout(pumpLoop, 0);
    } else if (msg.type === "pause") {
      paused = true;
      post({ type: "paused", step: currentStep });
    } else if (msg.type === "resume") {
      if (running && paused) {
        paused = false;
        setTimeout(pumpLoop, 0);
      }
    } else if (msg.type === "stop") {
      running = false;
      paused = false;
      post({ type: "stopped", step: currentStep });
    } else if (msg.type === "export") {
      if (model && tokenizer) {
        const buffer = makeCheckpointBuffer();
        post({
          type: "progress",
          point: {
            step: currentStep,
            trainLoss: lastTrainLoss,
            valLoss: lastValLoss,
            lr: activeHyper ? activeHyper.learningRate * activeHyper.minLearningRateRatio : 0,
            gradNorm: 0,
            tokensPerSec: 0,
            elapsedMs: performance.now() - startTime,
          },
        });
        post(
          {
            type: "checkpoint",
            buffer,
            trainedSteps: currentStep,
            trainLoss: lastTrainLoss,
            valLoss: lastValLoss,
          },
          [buffer]
        );
      }
    }
  } catch (err) {
    running = false;
    paused = false;
    post({
      type: "error",
      message: err instanceof Error ? err.message : "Training worker failed.",
    });
  }
};
