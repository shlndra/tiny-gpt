"use client";

import React, { useState } from "react";
import {
  AlertCircle,
  Play,
  RotateCcw,
  Shuffle,
  Sparkles,
  Square,
  StepForward,
} from "lucide-react";
import { formatTokenDisplay } from "@/gpt/rng";
import type { Tokenizer } from "@/gpt/tokenizer";
import type {
  GenerationStepTrace,
  SamplingConfig,
  TokenCandidate,
} from "@/gpt/types";

interface GenerateViewProps {
  prompt: string;
  onPromptChange: (val: string) => void;
  samplePrompts: string[];
  tokenizer: Tokenizer | null;
  blockSize: number;
  generatedTokens: GenerationStepTrace[];
  selectedStepIdx: number | null;
  onSelectStep: (idx: number) => void;
  nextPreviewCandidates: TokenCandidate[];
  isGenerating: boolean;
  sampling: SamplingConfig;
  onSamplingChange: (next: SamplingConfig) => void;
  maxNewTokens: number;
  onMaxNewTokensChange: (n: number) => void;
  onGenerate: () => void;
  onStepOne: () => void;
  onStop: () => void;
  onResetOutput: () => void;
  disabled: boolean;
}

export function GenerateView({
  prompt,
  onPromptChange,
  samplePrompts,
  tokenizer,
  blockSize,
  generatedTokens,
  selectedStepIdx,
  onSelectStep,
  nextPreviewCandidates,
  isGenerating,
  sampling,
  onSamplingChange,
  maxNewTokens,
  onMaxNewTokensChange,
  onGenerate,
  onStepOne,
  onStop,
  onResetOutput,
  disabled,
}: GenerateViewProps) {
  const [probMode, setProbMode] = useState<"filtered" | "raw">("filtered");

  const encodedInfo = tokenizer ? tokenizer.encodeWithUnknowns(prompt) : { ids: [], unknownChars: [] };
  const promptIds = encodedInfo.ids;
  const activeTrace =
    selectedStepIdx !== null && generatedTokens[selectedStepIdx]
      ? generatedTokens[selectedStepIdx]
      : generatedTokens.at(-1) ?? null;

  const displayedCandidates = activeTrace ? activeTrace.candidates : nextPreviewCandidates;
  const maxBar = Math.max(
    0.05,
    ...displayedCandidates.map((c) => (probMode === "filtered" ? c.filteredProb : c.rawProb))
  );

  return (
    <div className="grid gap-5 lg:grid-cols-[minmax(0,1.45fr)_minmax(320px,1fr)]">
      {/* Left: Prompt + Live Token Stream + Controls */}
      <div className="space-y-4">
        <div className="rounded-2xl border border-white/[0.08] bg-[#10131b] p-5 shadow-2xl shadow-black/25">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <label htmlFor="gpt-prompt" className="text-xs font-medium uppercase tracking-wider text-[#939bae]">
              Prompt
            </label>
            <div className="flex flex-wrap items-center gap-1.5">
              {samplePrompts.map((p) => (
                <button
                  key={p}
                  type="button"
                  onClick={() => onPromptChange(p)}
                  className="rounded-md border border-white/[0.08] bg-[#151924] px-2.5 py-1 font-mono text-[11px] text-[#c7cdd9] transition hover:border-[#f09a4e]/40 hover:bg-[#1b202e] hover:text-[#f2efe9]"
                >
                  {formatTokenDisplay(p).slice(0, 18)}
                </button>
              ))}
            </div>
          </div>

          <textarea
            id="gpt-prompt"
            value={prompt}
            onChange={(e) => onPromptChange(e.target.value)}
            rows={2}
            placeholder="Enter a prompt to continue…"
            className="w-full resize-none rounded-xl border border-white/[0.09] bg-[#090b10] px-4 py-3 font-mono text-sm leading-relaxed text-[#f2efe9] placeholder:text-[#5b6275] focus:border-[#f09a4e]/60 focus:outline-none"
          />

          {encodedInfo.unknownChars.length > 0 && (
            <div className="mt-2.5 flex items-center gap-2 rounded-lg border border-[#f09a4e]/25 bg-[#f09a4e]/[0.08] px-3 py-1.5 text-xs text-[#f0b984]">
              <AlertCircle className="h-3.5 w-3.5 shrink-0" />
              <span>
                Skipped unseen vocab char{encodedInfo.unknownChars.length > 1 ? "s" : ""}:{" "}
                <span className="font-mono">
                  {encodedInfo.unknownChars.map((c) => formatTokenDisplay(c)).join(", ")}
                </span>
              </span>
            </div>
          )}

          {/* Primary Action Bar */}
          <div className="mt-4 flex flex-wrap items-center gap-2.5">
            {isGenerating ? (
              <button
                type="button"
                onClick={onStop}
                className="inline-flex items-center gap-2 rounded-xl bg-[#f26c7d] px-4 py-2.5 text-sm font-semibold text-[#090b10] transition hover:bg-[#f58594]"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                Stop
              </button>
            ) : (
              <button
                type="button"
                disabled={disabled}
                onClick={onGenerate}
                className="inline-flex items-center gap-2 rounded-xl bg-[#f09a4e] px-5 py-2.5 text-sm font-semibold text-[#090b10] transition hover:bg-[#f5ad6e] disabled:opacity-40"
              >
                <Play className="h-3.5 w-3.5 fill-current" />
                Generate
              </button>
            )}

            <button
              type="button"
              disabled={disabled || isGenerating}
              onClick={onStepOne}
              title="Decode exactly one next token"
              className="inline-flex items-center gap-1.5 rounded-xl border border-white/[0.12] bg-[#151924] px-3.5 py-2.5 text-sm font-medium text-[#e5e2dc] transition hover:border-[#f09a4e]/45 hover:bg-[#1b202e] disabled:opacity-40"
            >
              <StepForward className="h-4 w-4 text-[#f09a4e]" />
              Step +1
            </button>

            <button
              type="button"
              disabled={generatedTokens.length === 0 || isGenerating}
              onClick={onResetOutput}
              className="inline-flex items-center gap-1.5 rounded-xl border border-white/[0.08] bg-transparent px-3 py-2.5 text-sm text-[#939bae] transition hover:bg-[#151924] hover:text-[#f2efe9] disabled:opacity-35"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Clear
            </button>

            <div className="ml-auto font-mono text-[11px] text-[#7b8396]">
              context {Math.min(promptIds.length + generatedTokens.length, blockSize)}/{blockSize} tokens
            </div>
          </div>
        </div>

        {/* Interactive Output Stream */}
        <div className="rounded-2xl border border-white/[0.08] bg-[#10131b] p-5 min-h-[210px]">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-[#f09a4e]" />
              <span className="text-xs font-medium uppercase tracking-wider text-[#939bae]">
                Autoregressive Output
              </span>
            </div>
            <span className="text-[11px] text-[#666e82]">
              {generatedTokens.length > 0
                ? "Click any amber token to inspect its probability distribution"
                : `${generatedTokens.length} generated tokens`}
            </span>
          </div>

          <div className="rounded-xl border border-white/[0.06] bg-[#090b10] p-4 font-mono text-[14.5px] leading-[1.85] whitespace-pre-wrap break-words min-h-[150px]">
            <span className="text-[#a8c0f7]">{prompt}</span>
            {generatedTokens.map((step, idx) => {
              const isSelected = (selectedStepIdx ?? generatedTokens.length - 1) === idx;
              return (
                <button
                  key={`${step.position}-${idx}`}
                  type="button"
                  onClick={() => onSelectStep(idx)}
                  title={`Step ${idx + 1} · "${formatTokenDisplay(step.chosenToken)}" (${(step.chosenProb * 100).toFixed(1)}%)`}
                  className={`inline rounded-[3px] px-[1px] text-left transition ${
                    isSelected
                      ? "bg-[#f09a4e]/30 text-[#fff5e8] ring-1 ring-[#f09a4e]"
                      : "text-[#f2efe9] hover:bg-[#f09a4e]/18"
                  }`}
                >
                  {step.chosenToken === "\n" ? "\u21B5\n" : step.chosenToken}
                </button>
              );
            })}
            {isGenerating && (
              <span className="inline-block h-[1.15em] w-[7px] translate-y-[2px] animate-pulse bg-[#f09a4e] ml-0.5 rounded-[1px]" />
            )}
            {generatedTokens.length === 0 && !isGenerating && (
              <span className="text-[#4a5163] italic">
                {" "}
                — press Generate or Step +1 to decode
              </span>
            )}
          </div>
        </div>

        {/* Compact Sampling Controls */}
        <div className="rounded-2xl border border-white/[0.08] bg-[#10131b] p-5">
          <div className="mb-4 flex items-center justify-between">
            <span className="text-xs font-medium uppercase tracking-wider text-[#939bae]">
              Decoding Parameters
            </span>
            <button
              type="button"
              onClick={() =>
                onSamplingChange({
                  ...sampling,
                  seed: sampling.seed === undefined ? 42 : undefined,
                })
              }
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 font-mono text-[11px] transition ${
                sampling.seed !== undefined
                  ? "border-[#3fd1a0]/35 bg-[#3fd1a0]/10 text-[#3fd1a0]"
                  : "border-white/[0.08] bg-[#151924] text-[#939bae] hover:text-[#f2efe9]"
              }`}
            >
              <Shuffle className="h-3 w-3" />
              {sampling.seed !== undefined ? `Seed ${sampling.seed}` : "Random seed"}
            </button>
          </div>

          <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <span className="text-[#939bae]">Temperature</span>
                <span className="font-mono text-[#f2efe9]">
                  {sampling.temperature === 0 ? "0 (greedy)" : sampling.temperature.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={1.8}
                step={0.05}
                value={sampling.temperature}
                onChange={(e) =>
                  onSamplingChange({ ...sampling, temperature: Number(e.target.value) })
                }
                className="w-full"
              />
            </div>

            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <span className="text-[#939bae]">Top-K</span>
                <span className="font-mono text-[#f2efe9]">
                  {sampling.topK === 0 ? "All" : sampling.topK}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={Math.max(10, tokenizer?.vocabSize ?? 64)}
                step={1}
                value={sampling.topK}
                onChange={(e) =>
                  onSamplingChange({ ...sampling, topK: Number(e.target.value) })
                }
                className="w-full"
              />
            </div>

            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <span className="text-[#939bae]">Top-P (Nucleus)</span>
                <span className="font-mono text-[#f2efe9]">{sampling.topP.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={1}
                step={0.05}
                value={sampling.topP}
                onChange={(e) =>
                  onSamplingChange({ ...sampling, topP: Number(e.target.value) })
                }
                className="w-full"
              />
            </div>

            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <span className="text-[#939bae]">Max New Tokens</span>
                <span className="font-mono text-[#f2efe9]">{maxNewTokens}</span>
              </div>
              <input
                type="range"
                min={16}
                max={200}
                step={8}
                value={maxNewTokens}
                onChange={(e) => onMaxNewTokensChange(Number(e.target.value))}
                className="w-full"
              />
            </div>
          </div>
        </div>
      </div>

      {/* Right: Next-Token Probabilities + Tokenization Chips */}
      <div className="space-y-4">
        <div className="rounded-2xl border border-white/[0.08] bg-[#10131b] p-5">
          <div className="flex items-start justify-between gap-2 mb-4">
            <div>
              <h2 className="text-xs font-medium uppercase tracking-wider text-[#939bae]">
                {activeTrace ? `Token #${activeTrace.position + 1} Distribution` : "Next-Token Forecast"}
              </h2>
              <p className="mt-0.5 text-[11px] text-[#666e82]">
                {activeTrace
                  ? `Picked "${activeTrace.chosenDisplay}" (${(activeTrace.chosenProb * 100).toFixed(1)}%)`
                  : "Live prediction right after your current prompt"}
              </p>
            </div>
            <div className="flex rounded-lg border border-white/[0.08] bg-[#090b10] p-0.5 text-[10px] font-medium">
              <button
                type="button"
                onClick={() => setProbMode("filtered")}
                className={`rounded-md px-2 py-1 transition ${
                  probMode === "filtered" ? "bg-[#1b202e] text-[#f2efe9]" : "text-[#7b8396]"
                }`}
              >
                Filtered
              </button>
              <button
                type="button"
                onClick={() => setProbMode("raw")}
                className={`rounded-md px-2 py-1 transition ${
                  probMode === "raw" ? "bg-[#1b202e] text-[#f2efe9]" : "text-[#7b8396]"
                }`}
              >
                Raw
              </button>
            </div>
          </div>

          <div className="space-y-2.5">
            {displayedCandidates.length === 0 ? (
              <div className="py-8 text-center text-xs text-[#666e82]">
                Waiting for model weights…
              </div>
            ) : (
              displayedCandidates.map((cand) => {
                const prob = probMode === "filtered" ? cand.filteredProb : cand.rawProb;
                const widthPct = Math.max(1.5, (prob / maxBar) * 100);
                return (
                  <div key={cand.id} className="space-y-1">
                    <div className="flex items-center justify-between text-xs font-mono">
                      <div className="flex items-center gap-2 min-w-0">
                        <span
                          className={`inline-flex h-5 min-w-[26px] items-center justify-center rounded border px-1.5 text-[11px] ${
                            cand.chosen
                              ? "border-[#f09a4e]/60 bg-[#f09a4e]/20 text-[#fff5e8] font-semibold"
                              : cand.kept
                              ? "border-white/[0.1] bg-[#151924] text-[#d9dce5]"
                              : "border-white/[0.05] bg-[#0b0e15] text-[#5e6679] line-through"
                          }`}
                        >
                          {cand.display}
                        </span>
                        <span className="text-[10px] text-[#666e82]">
                          logit {cand.logit.toFixed(2)}
                        </span>
                      </div>
                      <span
                        className={
                          cand.chosen
                            ? "text-[#f09a4e] font-semibold"
                            : cand.kept
                            ? "text-[#c7cdd9]"
                            : "text-[#565e70]"
                        }
                      >
                        {(prob * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-white/[0.05]">
                      <div
                        className="h-full rounded-full transition-all duration-200"
                        style={{
                          width: `${prob === 0 ? 0 : widthPct}%`,
                          background: cand.chosen
                            ? "linear-gradient(90deg, #f09a4e, #f7bc81)"
                            : cand.kept
                            ? "linear-gradient(90deg, #3c62b5, #5c8ef5)"
                            : "rgba(255,255,255,0.12)",
                        }}
                      />
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Tokenization Inspector */}
        <div className="rounded-2xl border border-white/[0.08] bg-[#10131b] p-5">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-xs font-medium uppercase tracking-wider text-[#939bae]">
              Prompt Token IDs
            </h2>
            <span className="rounded-full border border-white/[0.08] bg-[#151924] px-2.5 py-0.5 font-mono text-[10px] text-[#939bae]">
              {tokenizer?.mode === "bpe" ? "Mini-BPE" : "Character"} · {tokenizer?.vocabSize ?? 0} vocab
            </span>
          </div>

          <div className="flex flex-wrap gap-1.5 max-h-[168px] overflow-y-auto pr-1">
            {promptIds.length === 0 ? (
              <span className="text-xs text-[#666e82]">Type in the prompt box to inspect tokens.</span>
            ) : (
              promptIds.slice(-blockSize).map((id, idx) => (
                <div
                  key={`${id}-${idx}`}
                  className="inline-flex items-center gap-1 rounded-md border border-[#5c8ef5]/25 bg-[#5c8ef5]/[0.08] px-2 py-0.5 font-mono text-[11px]"
                >
                  <span className="text-[#f2efe9]">
                    {formatTokenDisplay(tokenizer?.tokenString(id) ?? "")}
                  </span>
                  <span className="text-[#7896d6] text-[10px]">{id}</span>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
