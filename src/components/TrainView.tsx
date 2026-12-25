"use client";

import React from "react";
import {
  ArrowRight,
  Cpu,
  Pause,
  Play,
  RotateCcw,
  Square,
  Zap,
} from "lucide-react";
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
  const progressPct = latest ? Math.min(100, (latest.step / Math.max(1, hyper.steps)) * 100) : 0;
  const isBusy = status === "running" || status === "paused";
  const uniqueCharCount = new Set(corpus).size;

  return (
    <div className="space-y-5">
      {/* KPI Metrics Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        {[
          {
            label: "Step",
            value: latest ? `${latest.step} / ${hyper.steps}` : `0 / ${hyper.steps}`,
            accent: "text-[#f2efe9]",
          },
          {
            label: "Train Loss",
            value: latest ? latest.trainLoss.toFixed(3) : "—",
            accent: "text-[#5c8ef5]",
          },
          {
            label: "Val Loss",
            value: latestVal !== null ? latestVal.toFixed(3) : "—",
            accent: "text-[#3fd1a0]",
          },
          {
            label: "Perplexity",
            value: latestVal !== null ? Math.exp(latestVal).toFixed(1) : latest ? Math.exp(latest.trainLoss).toFixed(1) : "—",
            accent: "text-[#f09a4e]",
          },
          {
            label: "Grad Norm",
            value: latest ? latest.gradNorm.toFixed(2) : "—",
            accent: "text-[#c7cdd9]",
          },
          {
            label: "Throughput",
            value: latest ? `${Math.round(latest.tokensPerSec).toLocaleString()} tok/s` : "—",
            accent: "text-[#c7cdd9]",
          },
        ].map((item) => (
          <div
            key={item.label}
            className="rounded-xl border border-white/[0.08] bg-[#10131b] px-4 py-3"
          >
            <div className="text-[11px] uppercase tracking-wider text-[#7b8396]">{item.label}</div>
            <div className={`mt-1 font-mono text-lg font-semibold ${item.accent}`}>{item.value}</div>
          </div>
        ))}
      </div>

      {/* Chart + Config Grid */}
      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.55fr)_minmax(310px,1fr)]">
        {/* Left: Live Loss Curve & Sample Evolution */}
        <div className="space-y-5">
          <div className="rounded-2xl border border-white/[0.08] bg-[#10131b] p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-xs font-medium uppercase tracking-wider text-[#939bae]">
                  Live Cross-Entropy Loss
                </h2>
                <div className="mt-1 flex items-center gap-4 text-[11px] font-mono">
                  <span className="inline-flex items-center gap-1.5 text-[#5c8ef5]">
                    <span className="h-2 w-2 rounded-full bg-[#5c8ef5]" /> Train
                  </span>
                  <span className="inline-flex items-center gap-1.5 text-[#3fd1a0]">
                    <span className="h-2 w-2 rounded-full bg-[#3fd1a0]" /> Validation
                  </span>
                  {corpusStats && (
                    <span className="text-[#7b8396]">
                      {corpusStats.paramCount.toLocaleString()} params · {corpusStats.vocabSize} vocab
                    </span>
                  )}
                </div>
              </div>

              <div className="flex items-center gap-2">
                {status === "running" && (
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-[#3fd1a0]/35 bg-[#3fd1a0]/10 px-2.5 py-0.5 text-[11px] font-medium text-[#3fd1a0]">
                    <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#3fd1a0]" />
                    Training in Web Worker
                  </span>
                )}
                {status === "paused" && (
                  <span className="rounded-full border border-[#f09a4e]/35 bg-[#f09a4e]/10 px-2.5 py-0.5 text-[11px] font-medium text-[#f09a4e]">
                    Paused
                  </span>
                )}
                {status === "done" && (
                  <button
                    type="button"
                    onClick={onGoGenerate}
                    className="inline-flex items-center gap-1 rounded-full border border-[#3fd1a0]/40 bg-[#3fd1a0]/15 px-3 py-1 text-[11px] font-semibold text-[#3fd1a0] transition hover:bg-[#3fd1a0]/25"
                  >
                    Use Trained Model <ArrowRight className="h-3 w-3" />
                  </button>
                )}
              </div>
            </div>

            {isBusy && (
              <div className="mb-3 h-1 w-full overflow-hidden rounded-full bg-white/[0.06]">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-[#5c8ef5] to-[#f09a4e] transition-all duration-150"
                  style={{ width: `${progressPct}%` }}
                />
              </div>
            )}

            <LossChart
              points={points}
              baselineLoss={baselineLoss}
              totalSteps={hyper.steps}
            />

            {errorMessage && (
              <div className="mt-3 rounded-lg border border-[#f26c7d]/35 bg-[#f26c7d]/10 px-3 py-2 text-xs text-[#f69aa6]">
                {errorMessage}
              </div>
            )}
          </div>

          {/* Training Corpus Editor */}
          <div className="rounded-2xl border border-white/[0.08] bg-[#10131b] p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-xs font-medium uppercase tracking-wider text-[#939bae]">
                  Training Corpus
                </h2>
                <p className="mt-0.5 font-mono text-[11px] text-[#666e82]">
                  {corpus.length.toLocaleString()} chars · {uniqueCharCount} unique chars · 90/10 train/val split
                </p>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {Object.values(BUILT_IN_CORPORA).map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    disabled={isBusy}
                    onClick={() => onCorpusChange(c.text)}
                    className="rounded-md border border-white/[0.08] bg-[#151924] px-2.5 py-1 text-[11px] text-[#c7cdd9] transition hover:border-[#5c8ef5]/40 hover:text-[#f2efe9] disabled:opacity-40"
                  >
                    Load {c.label}
                  </button>
                ))}
              </div>
            </div>

            <textarea
              value={corpus}
              disabled={isBusy}
              onChange={(e) => onCorpusChange(e.target.value)}
              rows={7}
              placeholder="Paste any text here — poems, notes, lyrics, code — and train your own mini GPT from scratch…"
              className="w-full rounded-xl border border-white/[0.08] bg-[#090b10] px-4 py-3 font-mono text-xs leading-relaxed text-[#d9dce5] placeholder:text-[#565e70] focus:border-[#5c8ef5]/60 focus:outline-none disabled:opacity-60"
            />
          </div>
        </div>

        {/* Right: Architecture + Hyperparameters + Actions + Live Snapshots */}
        <div className="space-y-5">
          <div className="rounded-2xl border border-white/[0.08] bg-[#10131b] p-5 space-y-5">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-[#5c8ef5]" />
              <h2 className="text-xs font-medium uppercase tracking-wider text-[#939bae]">
                Architecture & Hyperparameters
              </h2>
            </div>

            {/* Model size cards */}
            <div className="grid grid-cols-3 gap-2">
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
                    className={`rounded-xl border px-2.5 py-2.5 text-left transition disabled:opacity-45 ${
                      active
                        ? "border-[#f09a4e]/55 bg-[#f09a4e]/10 text-[#f2efe9]"
                        : "border-white/[0.08] bg-[#151924] text-[#939bae] hover:text-[#f2efe9]"
                    }`}
                  >
                    <div className="text-xs font-semibold">{preset.label}</div>
                    <div className="mt-0.5 font-mono text-[10px] text-[#7b8396]">
                      {preset.nLayer}L · {preset.nHead}H · {preset.nEmbd}D
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Tokenizer mode */}
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="text-[#939bae]">Tokenizer</span>
                <div className="flex rounded-lg border border-white/[0.08] bg-[#090b10] p-0.5 text-[11px]">
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => onTokenizerModeChange("char")}
                    className={`rounded-md px-2.5 py-1 transition ${
                      tokenizerMode === "char" ? "bg-[#1b202e] text-[#f2efe9]" : "text-[#7b8396]"
                    }`}
                  >
                    Char
                  </button>
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => onTokenizerModeChange("bpe")}
                    className={`rounded-md px-2.5 py-1 transition ${
                      tokenizerMode === "bpe" ? "bg-[#1b202e] text-[#f2efe9]" : "text-[#7b8396]"
                    }`}
                  >
                    Mini-BPE
                  </button>
                </div>
              </div>
              {tokenizerMode === "bpe" && (
                <div className="space-y-1.5 pt-1">
                  <div className="flex justify-between text-[11px]">
                    <span className="text-[#7b8396]">Target BPE Vocab</span>
                    <span className="font-mono text-[#f2efe9]">{bpeVocabSize}</span>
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

            {/* Sliders */}
            <div className="space-y-3.5 text-xs">
              <div className="space-y-1.5">
                <div className="flex justify-between">
                  <span className="text-[#939bae]">Training Steps</span>
                  <span className="font-mono text-[#f2efe9]">{hyper.steps}</span>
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

              <div className="space-y-1.5">
                <div className="flex justify-between">
                  <span className="text-[#939bae]">Learning Rate (AdamW)</span>
                  <span className="font-mono text-[#f2efe9]">{hyper.learningRate.toExponential(1)}</span>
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

              <div className="grid grid-cols-2 gap-3 pt-1">
                <label className="space-y-1">
                  <span className="text-[11px] text-[#7b8396]">Batch Size</span>
                  <select
                    disabled={isBusy}
                    value={hyper.batchSize}
                    onChange={(e) =>
                      onHyperChange({ ...hyper, batchSize: Number(e.target.value) })
                    }
                    className="w-full rounded-lg border border-white/[0.1] bg-[#090b10] px-2.5 py-1.5 font-mono text-xs text-[#f2efe9] focus:outline-none"
                  >
                    <option value={2}>2</option>
                    <option value={4}>4</option>
                    <option value={8}>8</option>
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="text-[11px] text-[#7b8396]">Context Length</span>
                  <select
                    disabled={isBusy}
                    value={customArch.blockSize}
                    onChange={(e) =>
                      onCustomArchChange({ ...customArch, blockSize: Number(e.target.value) })
                    }
                    className="w-full rounded-lg border border-white/[0.1] bg-[#090b10] px-2.5 py-1.5 font-mono text-xs text-[#f2efe9] focus:outline-none"
                  >
                    <option value={32}>32</option>
                    <option value={48}>48</option>
                    <option value={64}>64</option>
                  </select>
                </label>
              </div>
            </div>

            {/* Buttons */}
            <div className="space-y-2 pt-1">
              {!isBusy ? (
                <>
                  <button
                    type="button"
                    onClick={onStartFresh}
                    disabled={corpus.trim().length < 24}
                    className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#f09a4e] px-4 py-2.5 text-sm font-semibold text-[#090b10] transition hover:bg-[#f5ad6e] disabled:opacity-40"
                  >
                    <Zap className="h-4 w-4 fill-current" />
                    Train Fresh Model
                  </button>
                  <button
                    type="button"
                    onClick={onFineTuneCurrent}
                    disabled={!canFineTune || corpus.trim().length < 24}
                    className="flex w-full items-center justify-center gap-2 rounded-xl border border-white/[0.12] bg-[#151924] px-4 py-2 text-xs font-medium text-[#e5e2dc] transition hover:border-[#3fd1a0]/45 hover:bg-[#1b202e] disabled:opacity-40"
                  >
                    <RotateCcw className="h-3.5 w-3.5 text-[#3fd1a0]" />
                    Continue Fine-Tuning Active Weights
                  </button>
                </>
              ) : (
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={onPauseResume}
                    className="flex items-center justify-center gap-1.5 rounded-xl border border-white/[0.14] bg-[#151924] px-3 py-2.5 text-sm font-medium text-[#f2efe9] hover:bg-[#1b202e]"
                  >
                    {status === "paused" ? (
                      <>
                        <Play className="h-3.5 w-3.5 fill-current text-[#3fd1a0]" /> Resume
                      </>
                    ) : (
                      <>
                        <Pause className="h-3.5 w-3.5 text-[#f09a4e]" /> Pause
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={onStop}
                    className="flex items-center justify-center gap-1.5 rounded-xl bg-[#f26c7d]/20 border border-[#f26c7d]/35 px-3 py-2.5 text-sm font-medium text-[#f69aa6] hover:bg-[#f26c7d]/30"
                  >
                    <Square className="h-3.5 w-3.5 fill-current" /> Stop
                  </button>
                </div>
              )}
            </div>
          </div>

          {/* Live Sample Evolution */}
          <div className="rounded-2xl border border-white/[0.08] bg-[#10131b] p-5">
            <h2 className="mb-3 text-xs font-medium uppercase tracking-wider text-[#939bae]">
              Sample Evolution
            </h2>
            {snapshots.length === 0 ? (
              <p className="text-xs text-[#666e82] leading-relaxed">
                Snapshots appear every {hyper.sampleInterval} steps as the weights evolve from random noise into text matching your corpus.
              </p>
            ) : (
              <div className="space-y-2.5 max-h-[260px] overflow-y-auto pr-1">
                {snapshots.map((snap) => (
                  <div
                    key={snap.step}
                    className="rounded-xl border border-white/[0.06] bg-[#090b10] p-3"
                  >
                    <div className="mb-1 flex items-center justify-between font-mono text-[10px] text-[#7b8396]">
                      <span>step {snap.step}</span>
                      <span className="text-[#f09a4e]">temp 0.75</span>
                    </div>
                    <p className="font-mono text-[11.5px] leading-relaxed text-[#d9dce5] whitespace-pre-wrap break-words">
                      <span className="text-[#7896d6]">{previewPrompt}</span>
                      {snap.text}
                    </p>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
