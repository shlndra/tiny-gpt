"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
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

  const [model, setModel] = useState<TinyGPT | null>(null);
  const [tokenizer, setTokenizer] = useState<Tokenizer | null>(null);
  const [metadata, setMetadata] = useState<CheckpointMetadata | null>(null);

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

  const [inspectText, setInspectText] = useState<string>(BUILT_IN_CORPORA.shakespeare.samplePrompts[0]);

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
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const buf = await res.arrayBuffer();
        const loaded = decodeCheckpoint(buf);
        setModel(loaded.model);
        setTokenizer(loaded.tokenizer);
        setMetadata(loaded.metadata);
      } catch (err) {
        setLoadError(err instanceof Error ? err.message : "Failed to load checkpoint.");
      } finally {
        setLoadingPreset(false);
      }
    },
    [stopGeneration]
  );

  useEffect(() => {
    void loadPreset("shakespeare");
  }, [loadPreset]);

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

  const ensureWorker = useCallback(() => {
    if (workerRef.current) workerRef.current.terminate();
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
        setTrainPoints((prev) => {
          if (prev.at(-1)?.step === msg.point.step) return prev;
          return [...prev, msg.point];
        });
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
        if (msg.type === "done") setTrainStatus("done");
      }
    };

    worker.onerror = (err) => {
      setTrainStatus("error");
      setTrainError(err.message || "Unexpected worker error.");
    };

    return worker;
  }, [corpus]);

  const previewPrompt = useMemo(() => corpus.trimStart().slice(0, 16) || "The ", [corpus]);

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

      if (resumeBuffer) worker.postMessage(payload, [resumeBuffer]);
      else worker.postMessage(payload);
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
    if (trainStatus === "running") workerRef.current.postMessage({ type: "pause" });
    else if (trainStatus === "paused") {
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
    const blob = new Blob(
      [bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer],
      { type: "application/octet-stream" }
    );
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
    <div className="min-h-screen flex flex-col bg-[#f9f8f6] text-[#171717]">
      {/* Minimal engineering top bar */}
      <header className="border-b border-[#e2e0da] bg-white">
        <div className="mx-auto flex max-w-[1200px] flex-wrap items-center justify-between gap-2.5 px-3.5 py-3 sm:gap-3 sm:px-6">
          <div className="flex min-w-0 flex-wrap items-baseline gap-x-3 gap-y-0.5">
            <h1 className="font-mono text-[14.5px] font-semibold tracking-tight text-[#171717]">
              <span className="text-[#78776f] font-normal">shlndra/</span>tiny-gpt
            </h1>
            <span className="font-mono text-[10.5px] sm:text-[11px] text-[#78776f]">
              Pre-LN decoder-only Transformer · TypeScript / Float32Array
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 sm:gap-2 font-mono text-[11px]">
            <div className="flex flex-wrap border border-[#d8d5ce]">
              {PRESET_MANIFESTS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  disabled={trainStatus === "running"}
                  onClick={() => void loadPreset(p.id)}
                  className={`px-2.5 py-1.5 sm:py-1 transition disabled:opacity-45 ${
                    activePreset === p.id
                      ? "bg-[#171717] text-white"
                      : "text-[#52524e] hover:bg-[#f3f2ee] hover:text-[#171717]"
                  }`}
                >
                  {p.id}
                </button>
              ))}
              {activePreset === "custom" && (
                <span className="bg-[#fbf2ee] px-2.5 py-1.5 sm:py-1 text-[#b84a27]">custom</span>
              )}
            </div>

            <button
              type="button"
              onClick={handleExportCheckpoint}
              disabled={!model}
              className="border border-[#d8d5ce] px-2 py-1.5 sm:py-1 text-[#52524e] hover:bg-[#f3f2ee] hover:text-[#171717] disabled:opacity-40"
            >
              export.bin
            </button>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="border border-[#d8d5ce] px-2 py-1.5 sm:py-1 text-[#52524e] hover:bg-[#f3f2ee] hover:text-[#171717]"
            >
              load.bin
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
              className="px-1.5 py-1 text-[#52524e] underline decoration-[#cfcbc2] underline-offset-4 hover:text-[#171717]"
            >
              source
            </a>
          </div>
        </div>

        {/* Underline navigation + active checkpoint metadata */}
        <div className="mx-auto flex max-w-[1200px] flex-wrap items-center justify-between gap-x-4 gap-y-1 px-3.5 sm:px-6 border-t border-[#efede8]">
          <nav className="flex max-w-full gap-4 overflow-x-auto whitespace-nowrap sm:gap-5" aria-label="Workspace sections">
            {[
              { id: "generate" as const, label: "Inference" },
              { id: "train" as const, label: "Training" },
              { id: "inspect" as const, label: "Internals" },
            ].map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`border-b-2 py-2.5 text-[13px] font-medium transition ${
                    active
                      ? "border-[#b84a27] text-[#171717]"
                      : "border-transparent text-[#78776f] hover:text-[#171717]"
                  }`}
                >
                  {tab.label}
                  {tab.id === "train" && trainStatus === "running" && (
                    <span className="ml-1.5 font-mono text-[10px] text-[#b84a27]">[active]</span>
                  )}
                </button>
              );
            })}
          </nav>

          <div className="py-1.5 sm:py-2 font-mono text-[10.5px] sm:text-[11px] leading-relaxed text-[#52524e] tabular-nums">
            {loadingPreset ? (
              "loading checkpoint..."
            ) : model && metadata ? (
              <>
                {metadata.paramCount.toLocaleString()} params · {model.config.nLayer}L{" "}
                {model.config.nHead}H d={model.config.nEmbd} ctx={model.config.blockSize} ·{" "}
                {tokenizer?.mode} V={tokenizer?.vocabSize} · step {metadata.trainedSteps}
                {metadata.valLoss !== null ? ` · val=${metadata.valLoss.toFixed(3)}` : ""}
              </>
            ) : null}
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-[1200px] flex-1 px-3.5 py-4 sm:px-6 sm:py-5">
        {loadError && (
          <div className="mb-4 border border-[#eac9bc] bg-[#fbf2ee] px-3 py-2 font-mono text-[11.5px] text-[#b84a27]">
            checkpoint load error: {loadError}
          </div>
        )}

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

      <footer className="border-t border-[#e2e0da] bg-white">
        <div className="mx-auto flex max-w-[1200px] flex-wrap items-center justify-between gap-2 px-4 py-3 font-mono text-[10.5px] text-[#78776f] sm:px-6">
          <span>
            Pre-LN GPT · weight-tied lm_head · AdamW · client-side Web Worker training · MIT License
          </span>
          <a
            href="https://github.com/shlndra/tiny-gpt"
            target="_blank"
            rel="noreferrer"
            className="hover:text-[#171717]"
          >
            github.com/shlndra/tiny-gpt
          </a>
        </div>
      </footer>
    </div>
  );
}
