import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { encodeCheckpoint } from "../src/gpt/checkpoint";
import { BUILT_IN_CORPORA } from "../src/gpt/corpora";
import { TinyGPT } from "../src/gpt/model";
import { Tokenizer } from "../src/gpt/tokenizer";
import { generatePreview, splitEncodedCorpus, trainSync } from "../src/gpt/trainer";
import type { PresetId, PresetManifest } from "../src/gpt/types";

interface PresetTrainSpec {
  id: Exclude<PresetId, "custom">;
  nLayer: number;
  nHead: number;
  nEmbd: number;
  blockSize: number;
  steps: number;
  batchSize: number;
  learningRate: number;
  weightDecay: number;
  seed: number;
}

const SPECS: PresetTrainSpec[] = [
  {
    id: "shakespeare",
    nLayer: 2,
    nHead: 4,
    nEmbd: 48,
    blockSize: 48,
    steps: 650,
    batchSize: 8,
    learningRate: 8e-3,
    weightDecay: 0.04,
    seed: 1337,
  },
  {
    id: "proverbs",
    nLayer: 2,
    nHead: 4,
    nEmbd: 48,
    blockSize: 48,
    steps: 550,
    batchSize: 8,
    learningRate: 8e-3,
    weightDecay: 0.04,
    seed: 2026,
  },
  {
    id: "typescript",
    nLayer: 2,
    nHead: 4,
    nEmbd: 48,
    blockSize: 48,
    steps: 600,
    batchSize: 8,
    learningRate: 8e-3,
    weightDecay: 0.03,
    seed: 777,
  },
];

const weightsDir = path.resolve(process.cwd(), "public/weights");
const manifestPath = path.resolve(process.cwd(), "src/gpt/pretrained-manifest.json");
mkdirSync(weightsDir, { recursive: true });

const args = process.argv.slice(2);
const onlyPreset = args.includes("--preset") ? args[args.indexOf("--preset") + 1] : null;
const mergeOnly = args.includes("--merge-only");

if (mergeOnly) {
  const merged: PresetManifest[] = [];
  for (const spec of SPECS) {
    const p = path.join(weightsDir, `${spec.id}.manifest.json`);
    if (!existsSync(p)) {
      throw new Error(`Missing per-preset manifest: ${p}`);
    }
    merged.push(JSON.parse(readFileSync(p, "utf8")) as PresetManifest);
  }
  writeFileSync(manifestPath, JSON.stringify(merged, null, 2) + "\n");
  console.log(`Merged ${merged.length} manifests into ${manifestPath}`);
  process.exit(0);
}

const targets = onlyPreset ? SPECS.filter((s) => s.id === onlyPreset) : SPECS;
if (targets.length === 0) {
  throw new Error(`Unknown preset "${onlyPreset}"`);
}

for (const spec of targets) {
  const corpus = BUILT_IN_CORPORA[spec.id];
  const tokenizer = Tokenizer.trainChar(corpus.text);
  const encoded = tokenizer.encode(corpus.text);
  const dataset = splitEncodedCorpus(encoded, 0.1, spec.blockSize);

  const model = new TinyGPT({
    vocabSize: tokenizer.vocabSize,
    blockSize: spec.blockSize,
    nLayer: spec.nLayer,
    nHead: spec.nHead,
    nEmbd: spec.nEmbd,
    eps: 1e-5,
    seed: spec.seed,
  });

  console.log(
    `\n=== Training [${spec.id}] | chars=${corpus.text.length} vocab=${tokenizer.vocabSize} params=${model.totalParams.toLocaleString()} steps=${spec.steps} ===`
  );

  const t0 = Date.now();
  const result = trainSync(
    model,
    tokenizer,
    dataset,
    {
      steps: spec.steps,
      batchSize: spec.batchSize,
      learningRate: spec.learningRate,
      minLearningRateRatio: 0.06,
      warmupRatio: 0.06,
      weightDecay: spec.weightDecay,
      gradClip: 1.0,
      evalInterval: 100,
      evalBatches: 3,
      sampleInterval: 0,
      valSplit: 0.1,
      seed: spec.seed,
    },
    corpus.samplePrompts[0],
    ({ point }) => {
      if (point.valLoss !== null) {
        console.log(
          `  [${spec.id}] step ${String(point.step).padStart(4)}/${spec.steps} | train=${point.trainLoss.toFixed(3)} val=${point.valLoss.toFixed(3)} lr=${point.lr.toExponential(2)} | ${(point.elapsedMs / 1000).toFixed(1)}s`
        );
      }
    }
  );

  const durationSec = ((Date.now() - t0) / 1000).toFixed(1);
  const prompt = corpus.samplePrompts[0];
  const sample = generatePreview(model, tokenizer, prompt, 140, {
    temperature: 0.7,
    topK: 12,
    topP: 0.9,
    seed: 101,
  });
  console.log(`  [${spec.id}] Finished in ${durationSec}s | sample:\n  >>> ${prompt}${sample.replaceAll("\n", "\n      ")}\n`);

  const checkpointBytes = encodeCheckpoint(model, tokenizer, {
    name: `tiny-gpt-${spec.id}`,
    presetId: spec.id,
    trainedSteps: spec.steps,
    trainLoss: Number(result.finalTrainLoss.toFixed(4)),
    valLoss: Number(result.finalValLoss.toFixed(4)),
    createdAt: new Date().toISOString(),
  });

  const binPath = path.join(weightsDir, `${spec.id}.bin`);
  writeFileSync(binPath, checkpointBytes);
  console.log(`  Saved ${binPath} (${(checkpointBytes.byteLength / 1024).toFixed(1)} KB)`);

  const entry: PresetManifest = {
    id: spec.id,
    label: corpus.label,
    tagline: corpus.tagline,
    weightsUrl: `/weights/${spec.id}.bin`,
    samplePrompts: corpus.samplePrompts,
    config: model.config,
    paramCount: model.totalParams,
    trainedSteps: spec.steps,
    trainLoss: Number(result.finalTrainLoss.toFixed(4)),
    valLoss: Number(result.finalValLoss.toFixed(4)),
    tokenizerMode: tokenizer.mode,
    vocabSize: tokenizer.vocabSize,
  };

  if (onlyPreset) {
    writeFileSync(path.join(weightsDir, `${spec.id}.manifest.json`), JSON.stringify(entry, null, 2) + "\n");
  }
}

if (!onlyPreset) {
  const merged: PresetManifest[] = [];
  for (const spec of SPECS) {
    const corpus = BUILT_IN_CORPORA[spec.id];
    const binPath = path.join(weightsDir, `${spec.id}.bin`);
    const raw = readFileSync(binPath);
    const jsonLen = raw.readUInt32LE(4);
    const meta = JSON.parse(raw.subarray(8, 8 + jsonLen).toString("utf8"));
    merged.push({
      id: spec.id,
      label: corpus.label,
      tagline: corpus.tagline,
      weightsUrl: `/weights/${spec.id}.bin`,
      samplePrompts: corpus.samplePrompts,
      config: meta.config,
      paramCount: meta.paramCount,
      trainedSteps: meta.trainedSteps,
      trainLoss: meta.trainLoss,
      valLoss: meta.valLoss,
      tokenizerMode: meta.tokenizer.mode,
      vocabSize: meta.tokenizer.vocab.length,
    });
  }
  writeFileSync(manifestPath, JSON.stringify(merged, null, 2) + "\n");
  console.log(`\nWrote manifest to ${manifestPath}`);
}
