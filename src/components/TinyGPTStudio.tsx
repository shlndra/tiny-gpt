"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Download,
  Eye,
  Github,
  Sparkles,
  Upload,
} from "lucide-react";
import { decodeCheckpoint, encodeCheckpoint } from "@/gpt/checkpoint";
import { BUILT_IN_CORPORA, MODEL_SIZE_PRESETS } from "@/gpt/corpora";
import type { TinyGPT } from "@/gpt/model";
import manifestJson from "@/gpt/pretrained-manifest.json";
import { SeededRNG, formatTokenDisplay } from "@/gpt/rng";
import { sampleNextToken } from "@/gpt/sampling";
import type { Tokenizer } from "@/gpt/tokenizer";
import type {
  CheckpointMetadata,
  ForwardInspection,
  GenerationStepTrace,
  PresetId,
  PresetManifest,
  SamplingConfig,
  TokenCandidate,
  TokenizerMode,
  TrainHyperparams,
  TrainPoint,
} from "@/gpt/types";
import type { WorkerInboundMessage, WorkerOutboundMessage } from "@/gpt/worker";
import { GenerateView } from "./GenerateView";
import { InspectView } from "./InspectView";
import { TrainView, type TrainSnapshot } from "./TrainView";

type TabId = "generate" | "train" | "inspect";

const PRESET_MANIFESTS = manifestJson as PresetManifest[];

const DEFAULT_HYPER: TrainHyperparams = {
  steps: 250,
  batchSize: 4,
  learningRate: 0.008,
  minLearningRateRatio: 0.1,
  warmupRatio: 0.08,
  weightDecay: 0.04,
  gradClip: 1.0,
  evalInterval: 25,
  evalBatches: 3,
  sampleInterval: 50,
  valSplit: 0.1,
  seed: 42,
};

export function TinyGPTStudio() {
  const [activeTab, setActiveTab] = useState<TabId>("generate");
  const [activePreset, setActivePreset] = useState<PresetId>("shakespeare");
  const [loadingPreset, setLoadingPreset] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  // Active model state
  const [model, setModel] = useState<TinyGPT | null>(null);
  const [tokenizer, setTokenizer] = useState<Tokenizer | null>(null);
  const [metadata, setMetadata] = useState<CheckpointMetadata | null>(null);

  // Generation state
  const [prompt, setPrompt] = useState<string>(BUILT_IN_CORPORA.shakespeare.samplePrompts[0]);
  const [generatedTokens, setGeneratedTokens] = useState<GenerationStepTrace[]>([]);
  const [selectedStepIdx, setSelectedStepIdx] = useState<number | null>(null);
  const [isGenerating, setIsGenerating] = useState<boolean>(false);
  const [maxNewTokens, setMaxNewTokens] = useState<number>(80);
  const [sampling, setSampling] = useState<SamplingConfig>({
    temperature: 0.75,
    topK: 16,
    topP: 0.9,
    seed: undefined,
  });

  // Inspection state
  const [inspectText, setInspectText] = useState<string>(BUILT_IN_CORPORA.shakespeare.samplePrompts[0]);

  // Training lab state
  const [corpus, setCorpus] = useState<string>(BUILT_IN_CORPORA.shakespeare.text);
  const [tokenizerMode, setTokenizerMode] = useState<TokenizerMode>("char");
  const [bpeVocabSize, setBpeVocabSize] = useState<number>(128);
  const [sizePresetId, setSizePresetId] = useState<string>("micro");
  const [customArch, setCustomArch] = useState<{
    nLayer: number;
    nHead: number;
    nEmbd: number;
    blockSize: number;
  }>({
    nLayer: MODEL_SIZE_PRESETS[0].nLayer,
    nHead: MODEL_SIZE_PRESETS[0].nHead,
    nEmbd: MODEL_SIZE_PRESETS[0].nEmbd,
    blockSize: MODEL_SIZE_PRESETS[0].blockSize,
  });
  const [hyper, setHyper] = useState<TrainHyperparams>(DEFAULT_HYPER);
  const [trainStatus, setTrainStatus] = useState<"idle" | "running" | "paused" | "done" | "error">("idle");
  const [trainError, setTrainError] = useState<string | null>(null);
  const [trainPoints, setTrainPoints] = useState<TrainPoint[]>([]);
  const [baselineLoss, setBaselineLoss] = useState<number | null>(null);
  const [corpusStats, setCorpusStats] = useState<{
    vocabSize: number;
    tokenCount: number;
    trainTokens: number;
    valTokens: number;
    paramCount: number;
  } | null>(null);
  const [snapshots, setSnapshots] = useState<TrainSnapshot[]>([]);

  const workerRef = useRef<Worker | null>(null);
  const genTimerRef = useRef<number | null>(null);
  const genCancelledRef = useRef<boolean>(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Clean up timers & worker on unmount
  useEffect(() => {
    return () => {
      genCancelledRef.current = true;
      if (genTimerRef.current !== null) window.clearTimeout(genTimerRef.current);
      workerRef.current?.terminate();
    };
  }, []);

  const stopGeneration = useCallback(() => {
    genCancelledRef.current = true;
    if (genTimerRef.current !== null) {
      window.clearTimeout(genTimerRef.current);
      genTimerRef.current = null;
    }
    setIsGenerating(false);
  }, []);

  // Load pre-trained checkpoint binary for selected built-in preset
  const loadPreset = useCallback(
    async (presetId: Exclude<PresetId, "custom">) => {
      stopGeneration();
      setActivePreset(presetId);
      setLoadingPreset(true);
      setLoadError(null);
      setGeneratedTokens([]);
      setSelectedStepIdx(null);

      const corpusObj = BUILT_IN_CORPORA[presetId];
      const nextPrompt = corpusObj.samplePrompts[0];
      setPrompt(nextPrompt);
      setInspectText(nextPrompt);
      setCorpus(corpusObj.text);

      try {
        const res = await fetch(`/weights/${presetId}.bin`);
        if (!res.ok) {
          throw new Error(`Failed to fetch weights (${res.status}).`);
        }
        const buf = await res.arrayBuffer();
        const loaded = decodeCheckpoint(buf);
        setModel(loaded.model);
        setTokenizer(loaded.tokenizer);
        setMetadata(loaded.metadata);
      } catch (err) {
        setLoadError(err instanceof Error ? err.message : "Could not load model checkpoint.");
      } finally {
        setLoadingPreset(false);
      }
    },
    [stopGeneration]
  );

  // Initial load
  useEffect(() => {
    void loadPreset("shakespeare");
  }, [loadPreset]);

  // Compute live next-token forecast for the current prompt when no generated tokens are present
  const nextPreviewCandidates = useMemo<TokenCandidate[]>(() => {
    if (!model || !tokenizer) return [];
    let ids = tokenizer.encode(prompt);
    if (ids.length === 0) ids = [0];
    const ctx = ids.length > model.config.blockSize ? ids.slice(ids.length - model.config.blockSize) : ids;
    const logits = model.forward(ctx);
    const V = model.config.vocabSize;
    const last = logits.subarray((ctx.length - 1) * V, ctx.length * V);
    return sampleNextToken(last, tokenizer.vocab, sampling, () => 0.0, 8).candidates;
  }, [model, tokenizer, prompt, sampling]);

  // Compute attention inspection snapshot for inspectText
  const inspection = useMemo<ForwardInspection | null>(() => {
    if (!model || !tokenizer) return null;
    const ids = tokenizer.encode(inspectText);
    if (ids.length === 0) return null;
    const ctx = ids.length > model.config.blockSize ? ids.slice(ids.length - model.config.blockSize) : ids;
    const strs = ctx.map((id) => tokenizer.tokenString(id));
    return model.inspect(ctx, strs);
  }, [model, tokenizer, inspectText]);

  const decodeSingleToken = useCallback(
    (
      activeModel: TinyGPT,
      activeTok: Tokenizer,
      currentIds: number[],
      currentStepPos: number,
      rngFn: () => number
    ): { nextId: number; trace: GenerationStepTrace } => {
      const ctx =
        currentIds.length > activeModel.config.blockSize
          ? currentIds.slice(currentIds.length - activeModel.config.blockSize)
          : currentIds;
      const logits = activeModel.forward(ctx);
      const V = activeModel.config.vocabSize;
      const last = logits.subarray((ctx.length - 1) * V, ctx.length * V);
      const sampled = sampleNextToken(last, activeTok.vocab, sampling, rngFn, 8);
      const chosenToken = activeTok.tokenString(sampled.tokenId);
      const trace: GenerationStepTrace = {
        position: currentStepPos,
        contextTokens: [...ctx],
        contextStrings: ctx.map((id) => activeTok.tokenString(id)),
        chosenId: sampled.tokenId,
        chosenToken,
        chosenDisplay: formatTokenDisplay(chosenToken),
        chosenProb: sampled.chosenProb,
        candidates: sampled.candidates,
      };
      return { nextId: sampled.tokenId, trace };
    },
    [sampling]
  );

  // Step +1 single token
  const handleStepOne = useCallback(() => {
    if (!model || !tokenizer || isGenerating) return;
    let ids = tokenizer.encode(prompt);
    if (ids.length === 0) ids = [0];
    for (const g of generatedTokens) ids.push(g.chosenId);

    const rng = sampling.seed !== undefined ? new SeededRNG(sampling.seed + generatedTokens.length) : null;
    const { trace } = decodeSingleToken(
      model,
      tokenizer,
      ids,
      generatedTokens.length,
      rng ? () => rng.next() : Math.random
    );

    const updated = [...generatedTokens, trace];
    setGeneratedTokens(updated);
    setSelectedStepIdx(updated.length - 1);
    setInspectText(
      (prompt + updated.map((t) => t.chosenToken).join("")).slice(-Math.min(model.config.blockSize, 40))
    );
  }, [model, tokenizer, isGenerating, prompt, generatedTokens, sampling.seed, decodeSingleToken]);

  // Smooth streaming autoregressive generation
  const handleGenerate = useCallback(() => {
    if (!model || !tokenizer) return;
    stopGeneration();
    genCancelledRef.current = false;
    setIsGenerating(true);

    let ids = tokenizer.encode(prompt);
    if (ids.length === 0) ids = [0];
    const traces: GenerationStepTrace[] = [];
    setGeneratedTokens([]);
    setSelectedStepIdx(null);

    const rng = sampling.seed !== undefined ? new SeededRNG(sampling.seed) : null;
    const rngFn = rng ? () => rng.next() : Math.random;
    let step = 0;

    const tick = () => {
      if (genCancelledRef.current || step >= maxNewTokens) {
        setIsGenerating(false);
        const tail = (prompt + traces.map((t) => t.chosenToken).join("")).slice(
          -Math.min(model.config.blockSize, 40)
        );
        setInspectText(tail);
        return;
      }

      const { nextId, trace } = decodeSingleToken(model, tokenizer, ids, step, rngFn);
      ids.push(nextId);
      traces.push(trace);
      step += 1;

      setGeneratedTokens([...traces]);
      setSelectedStepIdx(traces.length - 1);

      genTimerRef.current = window.setTimeout(tick, 22);
    };

    tick();
  }, [model, tokenizer, stopGeneration, prompt, sampling.seed, maxNewTokens, decodeSingleToken]);

  // Training Web Worker management
  const ensureWorker = useCallback(() => {
    if (workerRef.current) {
      workerRef.current.terminate();
    }
    const worker = new Worker(new URL("../gpt/worker.ts", import.meta.url));
    workerRef.current = worker;

    worker.onmessage = (event: MessageEvent<WorkerOutboundMessage>) => {
      const msg = event.data;
      if (msg.type === "initialized") {
        setBaselineLoss(msg.baselineLoss);
        setCorpusStats({
          vocabSize: msg.vocabSize,
          tokenCount: msg.corpusTokens,
          trainTokens: msg.trainTokens,
          valTokens: msg.valTokens,
          paramCount: msg.paramCount,
        });
      } else if (msg.type === "progress") {
        setTrainPoints((prev) => [...prev, msg.point]);
        if (msg.sample !== undefined) {
          setSnapshots((prev) => [
            { step: msg.point.step, text: msg.sample as string },
            ...prev.slice(0, 11),
          ]);
        }
      } else if (msg.type === "paused") {
        setTrainStatus("paused");
      } else if (msg.type === "stopped") {
        setTrainStatus("idle");
      } else if (msg.type === "error") {
        setTrainStatus("error");
        setTrainError(msg.message);
      } else if (msg.type === "done" || msg.type === "checkpoint") {
        const loaded = decodeCheckpoint(msg.buffer);
        setModel(loaded.model);
        setTokenizer(loaded.tokenizer);
        setMetadata(loaded.metadata);
        setActivePreset(loaded.metadata.presetId);
        setGeneratedTokens([]);
        setSelectedStepIdx(null);
        const seedSnippet = corpus.slice(0, 16);
        setPrompt(seedSnippet);
        setInspectText(seedSnippet);
        if (msg.type === "done") {
          setTrainStatus("done");
        }
      }
    };

    worker.onerror = (err) => {
      setTrainStatus("error");
      setTrainError(err.message || "Unexpected worker error.");
    };

    return worker;
  }, [corpus]);

  const previewPrompt = useMemo(() => {
    const clean = corpus.trimStart().slice(0, 16);
    return clean || "The ";
  }, [corpus]);

  const startTraining = useCallback(
    (fineTune: boolean) => {
      stopGeneration();
      setTrainError(null);
      setTrainPoints([]);
      setSnapshots([]);
      setTrainStatus("running");

      const worker = ensureWorker();
      let resumeBuffer: ArrayBuffer | undefined;
      if (fineTune && model && tokenizer) {
        const bytes = encodeCheckpoint(model, tokenizer, {
          name: metadata?.name ?? "tiny-gpt-custom",
          presetId: activePreset,
          trainedSteps: metadata?.trainedSteps ?? 0,
          trainLoss: metadata?.trainLoss ?? null,
          valLoss: metadata?.valLoss ?? null,
          createdAt: new Date().toISOString(),
        });
        resumeBuffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
      }

      const payload: WorkerInboundMessage = {
        type: "start",
        corpus,
        tokenizerMode,
        bpeVocabSize,
        config: {
          blockSize: customArch.blockSize,
          nLayer: customArch.nLayer,
          nHead: customArch.nHead,
          nEmbd: customArch.nEmbd,
          eps: 1e-5,
          seed: hyper.seed,
        },
        hyper,
        previewPrompt,
        presetId: "custom",
        resumeCheckpoint: resumeBuffer,
      };

      if (resumeBuffer) {
        worker.postMessage(payload, [resumeBuffer]);
      } else {
        worker.postMessage(payload);
      }
    },
    [
      stopGeneration,
      ensureWorker,
      model,
      tokenizer,
      metadata,
      activePreset,
      corpus,
      tokenizerMode,
      bpeVocabSize,
      customArch,
      hyper,
      previewPrompt,
    ]
  );

  const handlePauseResume = useCallback(() => {
    if (!workerRef.current) return;
    if (trainStatus === "running") {
      workerRef.current.postMessage({ type: "pause" });
    } else if (trainStatus === "paused") {
      setTrainStatus("running");
      workerRef.current.postMessage({ type: "resume" });
    }
  }, [trainStatus]);

  const handleStopTraining = useCallback(() => {
    if (!workerRef.current) return;
    workerRef.current.postMessage({ type: "export" });
    workerRef.current.postMessage({ type: "stop" });
  }, []);

  const handleExportCheckpoint = useCallback(() => {
    if (!model || !tokenizer) return;
    const bytes = encodeCheckpoint(model, tokenizer, {
      name: metadata?.name ?? `tiny-gpt-${activePreset}`,
      presetId: activePreset,
      trainedSteps: metadata?.trainedSteps ?? 0,
      trainLoss: metadata?.trainLoss ?? null,
      valLoss: metadata?.valLoss ?? null,
      createdAt: new Date().toISOString(),
    });
    const blob = new Blob([bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer], {
      type: "application/octet-stream",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${metadata?.name ?? `tiny-gpt-${activePreset}`}.bin`;
    a.click();
    URL.revokeObjectURL(url);
  }, [model, tokenizer, metadata, activePreset]);

  const handleImportFile = useCallback(async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const buf = await file.arrayBuffer();
      const loaded = decodeCheckpoint(buf);
      setModel(loaded.model);
      setTokenizer(loaded.tokenizer);
      setMetadata(loaded.metadata);
      setActivePreset("custom");
      setGeneratedTokens([]);
      setSelectedStepIdx(null);
      setLoadError(null);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Failed to import checkpoint.");
    } finally {
      e.target.value = "";
    }
  }, []);

  const activeSamplePrompts =
    activePreset !== "custom"
      ? BUILT_IN_CORPORA[activePreset].samplePrompts
      : [previewPrompt];

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Studio Header */}
      <header className="sticky top-0 z-30 border-b border-white/[0.07] bg-[#090b10]/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1280px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-[#f09a4e]/40 bg-gradient-to-br from-[#f09a4e]/25 to-[#5c8ef5]/20 font-mono text-sm font-bold text-[#f7be85]">
              μ
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-semibold tracking-tight text-[#f2efe9]">
                  tiny-gpt
                </h1>
                {metadata && (
                  <span className="hidden sm:inline-flex items-center rounded-full border border-white/[0.1] bg-[#151924] px-2.5 py-0.5 font-mono text-[10.5px] text-[#939bae]">
                    {metadata.paramCount.toLocaleString()} params ·{" "}
                    {metadata.valLoss !== null ? `val ${metadata.valLoss.toFixed(2)}` : `${metadata.trainedSteps} steps`}
                  </span>
                )}
              </div>
              <p className="text-[11px] text-[#6d758a]">
                Pre-LN Transformer built from scratch in TypeScript · zero API keys
              </p>
            </div>
          </div>

          {/* Pre-trained preset switcher */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex rounded-xl border border-white/[0.08] bg-[#10131b] p-1">
              {PRESET_MANIFESTS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  disabled={trainStatus === "running"}
                  onClick={() => void loadPreset(p.id)}
                  className={`rounded-lg px-3 py-1.5 text-xs font-medium transition disabled:opacity-45 ${
                    activePreset === p.id
                      ? "bg-[#1d2333] text-[#f2efe9] shadow-sm"
                      : "text-[#8e95a6] hover:text-[#f2efe9]"
                  }`}
                >
                  {p.label}
                </button>
              ))}
              {activePreset === "custom" && (
                <span className="rounded-lg bg-[#3fd1a0]/15 px-3 py-1.5 text-xs font-medium text-[#3fd1a0]">
                  Custom
                </span>
              )}
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={handleExportCheckpoint}
                disabled={!model}
                title="Download active checkpoint (.bin)"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-white/[0.08] bg-[#10131b] text-[#939bae] transition hover:border-white/20 hover:text-[#f2efe9] disabled:opacity-35"
              >
                <Download className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                title="Upload checkpoint (.bin)"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-white/[0.08] bg-[#10131b] text-[#939bae] transition hover:border-white/20 hover:text-[#f2efe9]"
              >
                <Upload className="h-3.5 w-3.5" />
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".bin"
                onChange={(e) => void handleImportFile(e)}
                className="hidden"
              />
              <a
                href="https://github.com/shlndra/tiny-gpt"
                target="_blank"
                rel="noreferrer"
                title="View source on GitHub"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-white/[0.08] bg-[#10131b] text-[#939bae] transition hover:border-white/20 hover:text-[#f2efe9]"
              >
                <Github className="h-3.5 w-3.5" />
              </a>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto w-full max-w-[1280px] flex-1 px-4 py-6 sm:px-6 space-y-6">
        {/* Compact Mode Tabs + Active Model Summary */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="inline-flex rounded-xl border border-white/[0.08] bg-[#10131b] p-1">
            {[
              { id: "generate" as const, label: "Generate", icon: Sparkles },
              { id: "train" as const, label: "Train Live", icon: Activity },
              { id: "inspect" as const, label: "Inspect", icon: Eye },
            ].map((tab) => {
              const Icon = tab.icon;
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition ${
                    active
                      ? "bg-[#f09a4e]/15 text-[#f7be85] ring-1 ring-[#f09a4e]/35"
                      : "text-[#939bae] hover:text-[#f2efe9]"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  {tab.label}
                  {tab.id === "train" && trainStatus === "running" && (
                    <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#3fd1a0]" />
                  )}
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[11px] text-[#7b8396]">
            {loadingPreset ? (
              <span className="text-[#f09a4e]">Loading checkpoint weights…</span>
            ) : model ? (
              <>
                <span>
                  {model.config.nLayer}L · {model.config.nHead}H · d={model.config.nEmbd} · ctx={model.config.blockSize}
                </span>
                <span className="text-[#3fd1a0]">
                  {tokenizer?.mode === "bpe" ? "Mini-BPE" : "Char"} V={tokenizer?.vocabSize}
                </span>
                {metadata && (
                  <span>
                    trained {metadata.trainedSteps} steps
                  </span>
                )}
              </>
            ) : null}
          </div>
        </div>

        {loadError && (
          <div className="rounded-xl border border-[#f26c7d]/35 bg-[#f26c7d]/10 px-4 py-3 text-xs text-[#f69aa6]">
            {loadError}
          </div>
        )}

        {/* Active View */}
        {activeTab === "generate" && (
          <GenerateView
            prompt={prompt}
            onPromptChange={(val) => {
              setPrompt(val);
              setGeneratedTokens([]);
              setSelectedStepIdx(null);
            }}
            samplePrompts={activeSamplePrompts}
            tokenizer={tokenizer}
            blockSize={model?.config.blockSize ?? 64}
            generatedTokens={generatedTokens}
            selectedStepIdx={selectedStepIdx}
            onSelectStep={(idx) => setSelectedStepIdx(idx)}
            nextPreviewCandidates={nextPreviewCandidates}
            isGenerating={isGenerating}
            sampling={sampling}
            onSamplingChange={setSampling}
            maxNewTokens={maxNewTokens}
            onMaxNewTokensChange={setMaxNewTokens}
            onGenerate={handleGenerate}
            onStepOne={handleStepOne}
            onStop={stopGeneration}
            onResetOutput={() => {
              setGeneratedTokens([]);
              setSelectedStepIdx(null);
            }}
            disabled={!model || !tokenizer || loadingPreset}
          />
        )}

        {activeTab === "train" && (
          <TrainView
            corpus={corpus}
            onCorpusChange={setCorpus}
            tokenizerMode={tokenizerMode}
            onTokenizerModeChange={setTokenizerMode}
            bpeVocabSize={bpeVocabSize}
            onBpeVocabSizeChange={setBpeVocabSize}
            sizePresetId={sizePresetId}
            onSizePresetChange={setSizePresetId}
            customArch={customArch}
            onCustomArchChange={setCustomArch}
            hyper={hyper}
            onHyperChange={setHyper}
            status={trainStatus}
            errorMessage={trainError}
            points={trainPoints}
            baselineLoss={baselineLoss}
            corpusStats={corpusStats}
            snapshots={snapshots}
            previewPrompt={previewPrompt}
            onStartFresh={() => startTraining(false)}
            onFineTuneCurrent={() => startTraining(true)}
            onPauseResume={handlePauseResume}
            onStop={handleStopTraining}
            onGoGenerate={() => setActiveTab("generate")}
            canFineTune={!!model && !!tokenizer}
          />
        )}

        {activeTab === "inspect" && (
          <InspectView
            model={model}
            tokenizer={tokenizer}
            inspectText={inspectText}
            onInspectTextChange={setInspectText}
            inspection={inspection}
          />
        )}
      </main>

      {/* Quiet Footer */}
      <footer className="border-t border-white/[0.06] py-4">
        <div className="mx-auto flex max-w-[1280px] flex-wrap items-center justify-between gap-2 px-4 text-[11px] text-[#666e82] sm:px-6">
          <span className="font-mono">
            Forward pass, backpropagation, AdamW, BPE &amp; attention run 100% client-side in Float32Array.
          </span>
          <a
            href="https://github.com/shlndra/tiny-gpt"
            target="_blank"
            rel="noreferrer"
            className="hover:text-[#f2efe9] transition"
          >
            github.com/shlndra/tiny-gpt
          </a>
        </div>
      </footer>
    </div>
  );
}
