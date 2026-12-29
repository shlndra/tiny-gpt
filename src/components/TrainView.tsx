"use client";

import React from "react";
import { BUILT_IN_CORPORA, MODEL_SIZE_PRESETS } from "@/gpt/corpora";
import type { TokenizerMode, TrainHyperparams, TrainPoint } from "@/gpt/types";
import { LossChart } from "./LossChart";

export interface TrainSnapshot {
  step: number;
  text: string;
}

interface TrainViewProps {
  corpus: string;
  onCorpusChange: (text: string) => void;
  tokenizerMode: TokenizerMode;
  onTokenizerModeChange: (mode: TokenizerMode) => void;
  bpeVocabSize: number;
  onBpeVocabSizeChange: (n: number) => void;
  sizePresetId: string;
  onSizePresetChange: (id: string) => void;
  customArch: { nLayer: number; nHead: number; nEmbd: number; blockSize: number };
  onCustomArchChange: (next: { nLayer: number; nHead: number; nEmbd: number; blockSize: number }) => void;
  hyper: TrainHyperparams;
  onHyperChange: (next: TrainHyperparams) => void;
  status: "idle" | "running" | "paused" | "done" | "error";
  errorMessage: string | null;
  points: TrainPoint[];
  baselineLoss: number | null;
  corpusStats: { vocabSize: number; tokenCount: number; trainTokens: number; valTokens: number; paramCount: number } | null;
  snapshots: TrainSnapshot[];
  previewPrompt: string;
  onStartFresh: () => void;
  onFineTuneCurrent: () => void;
  onPauseResume: () => void;
  onStop: () => void;
  onGoGenerate: () => void;
  canFineTune: boolean;
}

export function TrainView({
  corpus,
  onCorpusChange,
  tokenizerMode,
  onTokenizerModeChange,
  bpeVocabSize,
  onBpeVocabSizeChange,
  sizePresetId,
  onSizePresetChange,
  customArch,
  onCustomArchChange,
  hyper,
  onHyperChange,
  status,
  errorMessage,
  points,
  baselineLoss,
  corpusStats,
  snapshots,
  previewPrompt,
  onStartFresh,
  onFineTuneCurrent,
  onPauseResume,
  onStop,
  onGoGenerate,
  canFineTune,
}: TrainViewProps) {
  const latest = points.at(-1) ?? null;
  const latestVal = [...points].reverse().find((p) => p.valLoss !== null)?.valLoss ?? null;
  const lastNonZeroSpeed = [...points].reverse().find((p) => p.tokensPerSec > 0)?.tokensPerSec ?? null;
  const lastGradNorm = [...points].reverse().find((p) => p.gradNorm > 0)?.gradNorm ?? null;
  const progressPct = latest ? Math.min(100, (latest.step / Math.max(1, hyper.steps)) * 100) : 0;
  const isBusy = status === "running" || status === "paused";
  const uniqueCharCount = new Set(corpus).size;

  return (
    <div className="space-y-4">
      {/* Hairline KPI ledger */}
      <div className="grid grid-cols-2 gap-px border border-[#e2e0da] bg-[#efede8] sm:grid-cols-3 lg:grid-cols-6">
        {[
          { label: "step", value: latest ? `${latest.step}/${hyper.steps}` : `0/${hyper.steps}`, cls: "text-[#171717]" },
          { label: "train_loss", value: latest ? latest.trainLoss.toFixed(3) : "—", cls: "text-[#1e4e8c]" },
          { label: "val_loss", value: latestVal !== null ? latestVal.toFixed(3) : "—", cls: "text-[#b84a27]" },
          {
            label: "perplexity",
            value: latestVal !== null ? Math.exp(latestVal).toFixed(1) : latest ? Math.exp(latest.trainLoss).toFixed(1) : "—",
            cls: "text-[#171717]",
          },
          { label: "grad_norm", value: lastGradNorm !== null ? lastGradNorm.toFixed(2) : "—", cls: "text-[#52524e]" },
          {
            label: "throughput",
            value: lastNonZeroSpeed !== null ? `${Math.round(lastNonZeroSpeed).toLocaleString()} tok/s` : "—",
            cls: "text-[#52524e]",
          },
        ].map((item) => (
          <div key={item.label} className="bg-white px-3 py-2.5 sm:px-3.5">
            <div className="font-mono text-[10px] uppercase tracking-[0.05em] text-[#78776f]">
              {item.label}
            </div>
            <div className={`mt-0.5 font-mono text-[14px] sm:text-[15px] font-semibold tabular-nums ${item.cls}`}>
              {item.value}
            </div>
          </div>
        ))}
      </div>

      <div className="grid gap-4 sm:gap-5 lg:grid-cols-[minmax(0,1.55fr)_minmax(0,1fr)]">
        {/* Left: Loss Chart + Corpus */}
        <div className="min-w-0 space-y-4">
          <section className="border border-[#e2e0da] bg-white p-4">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-4">
                <h2 className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#52524e]">
                  Cross-Entropy Loss Curve
                </h2>
                <div className="flex items-center gap-3 font-mono text-[10.5px]">
                  <span className="inline-flex items-center gap-1.5 text-[#1e4e8c]">
                    <span className="inline-block h-[2px] w-3 bg-[#1e4e8c]" /> train
                  </span>
                  <span className="inline-flex items-center gap-1.5 text-[#b84a27]">
                    <span className="inline-block h-[2px] w-3 bg-[#b84a27]" /> val
                  </span>
                  {corpusStats && (
                    <span className="text-[#78776f] tabular-nums">
                      {corpusStats.paramCount.toLocaleString()} params · V={corpusStats.vocabSize}
                    </span>
                  )}
                </div>
              </div>

              <div className="font-mono text-[10.5px]">
                {status === "running" && <span className="text-[#b84a27]">running in worker</span>}
                {status === "paused" && <span className="text-[#52524e]">paused</span>}
                {status === "done" && (
                  <button
                    type="button"
                    onClick={onGoGenerate}
                    className="underline decoration-[#1f6e56] underline-offset-4 text-[#1f6e56] hover:text-[#171717]"
                  >
                    open weights in inference →
                  </button>
                )}
              </div>
            </div>

            {isBusy && (
              <div className="mb-2 h-[2px] w-full bg-[#efede8]">
                <div
                  className="h-full bg-[#b84a27] transition-all duration-150"
                  style={{ width: `${progressPct}%` }}
                />
              </div>
            )}

            <LossChart points={points} baselineLoss={baselineLoss} totalSteps={hyper.steps} />

            {errorMessage && (
              <p className="mt-2 font-mono text-[11px] text-[#b84a27]">error: {errorMessage}</p>
            )}
          </section>

          <section className="border border-[#e2e0da] bg-white p-4">
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#52524e]">
                  Training Corpus
                </h2>
                <p className="font-mono text-[10.5px] text-[#78776f] tabular-nums">
                  {corpus.length.toLocaleString()} chars · {uniqueCharCount} unique · 90/10 split
                </p>
              </div>
              <div className="flex flex-wrap gap-1">
                {Object.values(BUILT_IN_CORPORA).map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    disabled={isBusy}
                    onClick={() => onCorpusChange(c.text)}
                    className="border border-[#e2e0da] bg-[#f9f8f6] px-2 py-0.5 font-mono text-[10.5px] text-[#52524e] hover:border-[#b5b1a6] hover:text-[#171717] disabled:opacity-40"
                  >
                    {c.label}
                  </button>
                ))}
              </div>
            </div>

            <textarea
              value={corpus}
              disabled={isBusy}
              onChange={(e) => onCorpusChange(e.target.value)}
              rows={8}
              placeholder="Paste raw training text..."
              className="w-full border border-[#d8d5ce] bg-[#fdfcfb] px-3 py-2.5 font-mono text-[11.5px] leading-relaxed text-[#171717] focus:border-[#171717] focus:outline-none disabled:opacity-60"
            />
          </section>
        </div>

        {/* Right: Config + Sample Evolution */}
        <div className="min-w-0 space-y-4">
          <section className="border border-[#e2e0da] bg-white p-4 space-y-4">
            <h2 className="border-b border-[#efede8] pb-2 font-mono text-[11px] uppercase tracking-[0.06em] text-[#52524e]">
              Config · AdamW + Cosine LR
            </h2>

            <div className="grid grid-cols-1 min-[360px]:grid-cols-3 gap-1.5">
              {MODEL_SIZE_PRESETS.map((preset) => {
                const active = sizePresetId === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    disabled={isBusy}
                    onClick={() => {
                      onSizePresetChange(preset.id);
                      onCustomArchChange({
                        nLayer: preset.nLayer,
                        nHead: preset.nHead,
                        nEmbd: preset.nEmbd,
                        blockSize: preset.blockSize,
                      });
                    }}
                    className={`border px-2 py-2 text-left transition disabled:opacity-45 ${
                      active
                        ? "border-[#171717] bg-[#171717] text-white"
                        : "border-[#e2e0da] bg-[#f9f8f6] text-[#171717] hover:border-[#b5b1a6]"
                    }`}
                  >
                    <div className="text-[12px] font-medium">{preset.label}</div>
                    <div
                      className={`font-mono text-[9.5px] tabular-nums ${
                        active ? "text-[#d4d4d0]" : "text-[#78776f]"
                      }`}
                    >
                      {preset.nLayer}L·{preset.nHead}H·{preset.nEmbd}d
                    </div>
                  </button>
                );
              })}
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between font-mono text-[11px]">
                <span className="text-[#52524e]">tokenizer</span>
                <div className="flex border border-[#d8d5ce] text-[10.5px]">
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => onTokenizerModeChange("char")}
                    className={`px-2 py-0.5 ${
                      tokenizerMode === "char" ? "bg-[#171717] text-white" : "text-[#52524e]"
                    }`}
                  >
                    char
                  </button>
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => onTokenizerModeChange("bpe")}
                    className={`px-2 py-0.5 ${
                      tokenizerMode === "bpe" ? "bg-[#171717] text-white" : "text-[#52524e]"
                    }`}
                  >
                    bpe
                  </button>
                </div>
              </div>
              {tokenizerMode === "bpe" && (
                <div className="space-y-1 pt-1">
                  <div className="flex justify-between font-mono text-[10.5px] tabular-nums">
                    <span className="text-[#78776f]">target_vocab</span>
                    <span className="text-[#171717]">{bpeVocabSize}</span>
                  </div>
                  <input
                    type="range"
                    min={Math.max(48, uniqueCharCount + 8)}
                    max={256}
                    step={8}
                    disabled={isBusy}
                    value={Math.max(bpeVocabSize, uniqueCharCount + 8)}
                    onChange={(e) => onBpeVocabSizeChange(Number(e.target.value))}
                    className="w-full"
                  />
                </div>
              )}
            </div>

            <div className="space-y-3 font-mono text-[11px]">
              <div className="space-y-1">
                <div className="flex justify-between tabular-nums">
                  <span className="text-[#52524e]">max_steps</span>
                  <span className="text-[#171717]">{hyper.steps}</span>
                </div>
                <input
                  type="range"
                  min={50}
                  max={800}
                  step={50}
                  disabled={isBusy}
                  value={hyper.steps}
                  onChange={(e) => onHyperChange({ ...hyper, steps: Number(e.target.value) })}
                  className="w-full"
                />
              </div>

              <div className="space-y-1">
                <div className="flex justify-between tabular-nums">
                  <span className="text-[#52524e]">learning_rate</span>
                  <span className="text-[#171717]">{hyper.learningRate.toExponential(1)}</span>
                </div>
                <input
                  type="range"
                  min={0.0005}
                  max={0.02}
                  step={0.0005}
                  disabled={isBusy}
                  value={hyper.learningRate}
                  onChange={(e) =>
                    onHyperChange({ ...hyper, learningRate: Number(e.target.value) })
                  }
                  className="w-full"
                />
              </div>

              <div className="grid grid-cols-2 gap-2.5 pt-1">
                <label className="space-y-1">
                  <span className="block text-[10.5px] text-[#78776f]">batch_size</span>
                  <select
                    disabled={isBusy}
                    value={hyper.batchSize}
                    onChange={(e) =>
                      onHyperChange({ ...hyper, batchSize: Number(e.target.value) })
                    }
                    className="w-full border border-[#d8d5ce] bg-[#fdfcfb] px-2 py-1 text-[11.5px] text-[#171717] focus:outline-none"
                  >
                    <option value={2}>2</option>
                    <option value={4}>4</option>
                    <option value={8}>8</option>
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="block text-[10.5px] text-[#78776f]">block_size</span>
                  <select
                    disabled={isBusy}
                    value={customArch.blockSize}
                    onChange={(e) =>
                      onCustomArchChange({ ...customArch, blockSize: Number(e.target.value) })
                    }
                    className="w-full border border-[#d8d5ce] bg-[#fdfcfb] px-2 py-1 text-[11.5px] text-[#171717] focus:outline-none"
                  >
                    <option value={32}>32</option>
                    <option value={48}>48</option>
                    <option value={64}>64</option>
                  </select>
                </label>
              </div>
            </div>

            <div className="space-y-2 border-t border-[#efede8] pt-3">
              {!isBusy ? (
                <>
                  <button
                    type="button"
                    onClick={onStartFresh}
                    disabled={corpus.trim().length < 24}
                    className="w-full border border-[#171717] bg-[#171717] px-3 py-2 text-[12.5px] font-medium text-white transition hover:bg-[#333333] disabled:opacity-40"
                  >
                    Train from Scratch
                  </button>
                  <button
                    type="button"
                    onClick={onFineTuneCurrent}
                    disabled={!canFineTune || corpus.trim().length < 24}
                    className="w-full border border-[#cfcbc2] bg-white px-3 py-1.5 font-mono text-[11.5px] text-[#171717] transition hover:bg-[#f3f2ee] disabled:opacity-40"
                  >
                    continue fine-tuning weights
                  </button>
                </>
              ) : (
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={onPauseResume}
                    className="border border-[#cfcbc2] bg-white px-3 py-2 font-mono text-[12px] text-[#171717] hover:bg-[#f3f2ee]"
                  >
                    {status === "paused" ? "resume" : "pause"}
                  </button>
                  <button
                    type="button"
                    onClick={onStop}
                    className="border border-[#b84a27] bg-[#b84a27] px-3 py-2 font-mono text-[12px] text-white hover:bg-[#9c3e20]"
                  >
                    stop &amp; save
                  </button>
                </div>
              )}
            </div>
          </section>

          <section className="border border-[#e2e0da] bg-white p-4">
            <h2 className="mb-2.5 border-b border-[#efede8] pb-2 font-mono text-[11px] uppercase tracking-[0.06em] text-[#52524e]">
              Checkpoint Samples
            </h2>
            {snapshots.length === 0 ? (
              <p className="font-mono text-[11px] text-[#78776f]">
                Emitted every {hyper.sampleInterval} optimizer steps (T=0.75).
              </p>
            ) : (
              <div className="max-h-[260px] space-y-2 overflow-y-auto pr-1">
                {snapshots.map((snap) => (
                  <div key={snap.step} className="border border-[#efede8] bg-[#fdfcfb] p-2.5">
                    <div className="mb-1 font-mono text-[10px] text-[#78776f] tabular-nums">
                      step {snap.step}
                    </div>
                    <p className="whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-[#171717]">
                      <span className="text-[#1e4e8c]">{previewPrompt}</span>
                      {snap.text}
                    </p>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
