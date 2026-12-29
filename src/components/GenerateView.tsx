"use client";

import React, { useState } from "react";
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
    <div className="grid gap-4 sm:gap-5 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
      {/* Left: Prompt + Output + Decoding Parameters */}
      <div className="min-w-0 space-y-4">
        <section className="border border-[#e2e0da] bg-white p-4">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <label
              htmlFor="gpt-prompt"
              className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#52524e]"
            >
              Prompt Input
            </label>
            <div className="flex flex-wrap items-center gap-1">
              {samplePrompts.map((p) => (
                <button
                  key={p}
                  type="button"
                  onClick={() => onPromptChange(p)}
                  className="border border-[#e2e0da] bg-[#f9f8f6] px-2 py-0.5 font-mono text-[11px] text-[#52524e] transition hover:border-[#b5b1a6] hover:text-[#171717]"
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
            placeholder="Seed sequence..."
            className="w-full resize-none border border-[#d8d5ce] bg-[#fdfcfb] px-3 py-2.5 font-mono text-[13px] leading-relaxed text-[#171717] placeholder:text-[#9c9990] focus:border-[#171717] focus:outline-none"
          />

          {encodedInfo.unknownChars.length > 0 && (
            <p className="mt-2 font-mono text-[11px] text-[#b84a27]">
              OOV characters skipped:{" "}
              {encodedInfo.unknownChars.map((c) => formatTokenDisplay(c)).join(", ")}
            </p>
          )}

          <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-[#efede8] pt-3">
            {isGenerating ? (
              <button
                type="button"
                onClick={onStop}
                className="border border-[#b84a27] bg-[#b84a27] px-4 py-1.5 text-[12.5px] font-medium text-white transition hover:bg-[#9c3e20]"
              >
                Stop
              </button>
            ) : (
              <button
                type="button"
                disabled={disabled}
                onClick={onGenerate}
                className="border border-[#171717] bg-[#171717] px-4 py-1.5 text-[12.5px] font-medium text-white transition hover:bg-[#333333] disabled:opacity-40"
              >
                Run Decoding
              </button>
            )}

            <button
              type="button"
              disabled={disabled || isGenerating}
              onClick={onStepOne}
              className="border border-[#cfcbc2] bg-white px-3 py-1.5 font-mono text-[12px] text-[#171717] transition hover:bg-[#f3f2ee] disabled:opacity-40"
            >
              step +1
            </button>

            <button
              type="button"
              disabled={generatedTokens.length === 0 || isGenerating}
              onClick={onResetOutput}
              className="px-2.5 py-1.5 text-[12px] text-[#78776f] transition hover:text-[#171717] disabled:opacity-35"
            >
              Clear
            </button>

            <span className="sm:ml-auto font-mono text-[11px] text-[#78776f] tabular-nums">
              ctx {Math.min(promptIds.length + generatedTokens.length, blockSize)}/{blockSize}
            </span>
          </div>
        </section>

        {/* Output Buffer */}
        <section className="border border-[#e2e0da] bg-white p-4">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <span className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#52524e]">
              Generated Sequence
            </span>
            <span className="font-mono text-[10.5px] text-[#78776f] tabular-nums">
              {generatedTokens.length > 0
                ? `${generatedTokens.length} tokens · click a token to inspect logits`
                : "awaiting decode"}
            </span>
          </div>

          <div className="min-h-[160px] border border-[#e8e6e0] bg-[#fdfcfb] p-3.5 font-mono text-[13.5px] leading-[1.8] whitespace-pre-wrap break-words">
            <span className="text-[#1e4e8c]">{prompt}</span>
            {generatedTokens.map((step, idx) => {
              const isSelected = (selectedStepIdx ?? generatedTokens.length - 1) === idx;
              return (
                <button
                  key={`${step.position}-${idx}`}
                  type="button"
                  onClick={() => onSelectStep(idx)}
                  title={`t=${idx} · "${formatTokenDisplay(step.chosenToken)}" · p=${step.chosenProb.toFixed(3)}`}
                  className={`inline px-[0.5px] text-left transition ${
                    isSelected
                      ? "bg-[#b84a27] text-white"
                      : "text-[#171717] hover:bg-[#fbf2ee] hover:text-[#b84a27]"
                  }`}
                >
                  {step.chosenToken === "\n" ? "\u21B5\n" : step.chosenToken}
                </button>
              );
            })}
            {isGenerating && (
              <span className="ml-0.5 inline-block h-[1em] w-[6px] translate-y-[2px] bg-[#b84a27]" />
            )}
          </div>
        </section>

        {/* Sampling Controls */}
        <section className="border border-[#e2e0da] bg-white p-4">
          <div className="mb-3 flex items-center justify-between">
            <span className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#52524e]">
              Sampling · p(x) = softmax(z / T)
            </span>
            <button
              type="button"
              onClick={() =>
                onSamplingChange({
                  ...sampling,
                  seed: sampling.seed === undefined ? 42 : undefined,
                })
              }
              className={`border px-2 py-0.5 font-mono text-[10.5px] transition ${
                sampling.seed !== undefined
                  ? "border-[#171717] bg-[#171717] text-white"
                  : "border-[#d8d5ce] bg-[#f9f8f6] text-[#52524e] hover:border-[#b5b1a6]"
              }`}
            >
              {sampling.seed !== undefined ? `seed=${sampling.seed}` : "seed=random"}
            </button>
          </div>

          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="space-y-1.5">
              <div className="flex justify-between font-mono text-[11px] tabular-nums">
                <span className="text-[#52524e]">temperature</span>
                <span className="text-[#171717]">
                  {sampling.temperature === 0 ? "0.00 (argmax)" : sampling.temperature.toFixed(2)}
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

            <div className="space-y-1.5">
              <div className="flex justify-between font-mono text-[11px] tabular-nums">
                <span className="text-[#52524e]">top_k</span>
                <span className="text-[#171717]">{sampling.topK === 0 ? "off" : sampling.topK}</span>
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

            <div className="space-y-1.5">
              <div className="flex justify-between font-mono text-[11px] tabular-nums">
                <span className="text-[#52524e]">top_p</span>
                <span className="text-[#171717]">{sampling.topP.toFixed(2)}</span>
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

            <div className="space-y-1.5">
              <div className="flex justify-between font-mono text-[11px] tabular-nums">
                <span className="text-[#52524e]">max_tokens</span>
                <span className="text-[#171717]">{maxNewTokens}</span>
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
        </section>
      </div>

      {/* Right: Logits & Probability Distribution + Token IDs */}
      <div className="min-w-0 space-y-4">
        <section className="border border-[#e2e0da] bg-white p-4">
          <div className="mb-3 flex items-start justify-between gap-2 border-b border-[#efede8] pb-2.5">
            <div>
              <h2 className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#52524e]">
                {activeTrace ? `Token #${activeTrace.position + 1} Distribution` : "Next-Token Distribution"}
              </h2>
              <p className="mt-0.5 font-mono text-[11px] text-[#78776f] tabular-nums">
                {activeTrace
                  ? `sampled "${activeTrace.chosenDisplay}" (p=${activeTrace.chosenProb.toFixed(3)})`
                  : "after current prompt"}
              </p>
            </div>
            <div className="flex border border-[#d8d5ce] font-mono text-[10px]">
              <button
                type="button"
                onClick={() => setProbMode("filtered")}
                className={`px-2 py-0.5 transition ${
                  probMode === "filtered" ? "bg-[#171717] text-white" : "text-[#52524e] hover:bg-[#f3f2ee]"
                }`}
              >
                filtered
              </button>
              <button
                type="button"
                onClick={() => setProbMode("raw")}
                className={`px-2 py-0.5 transition ${
                  probMode === "raw" ? "bg-[#171717] text-white" : "text-[#52524e] hover:bg-[#f3f2ee]"
                }`}
              >
                raw
              </button>
            </div>
          </div>

          {displayedCandidates.length === 0 ? (
            <div className="py-8 text-center font-mono text-xs text-[#78776f]">loading weights...</div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[260px] font-mono text-[11.5px] tabular-nums">
              <thead className="text-[10px] uppercase text-[#78776f]">
                <tr>
                  <th className="pb-1.5 text-left font-normal">tok</th>
                  <th className="pb-1.5 text-left font-normal">dist</th>
                  <th className="pb-1.5 text-right font-normal">logit</th>
                  <th className="pb-1.5 text-right font-normal">prob</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#f2f0eb]">
                {displayedCandidates.map((cand) => {
                  const prob = probMode === "filtered" ? cand.filteredProb : cand.rawProb;
                  const widthPct = prob === 0 ? 0 : Math.max(1.5, (prob / maxBar) * 100);
                  return (
                    <tr key={cand.id}>
                      <td className="py-1.5 pr-2">
                        <span
                          className={`inline-flex h-5 min-w-[24px] items-center justify-center border px-1 text-[11px] ${
                            cand.chosen
                              ? "border-[#b84a27] bg-[#fbf2ee] font-semibold text-[#b84a27]"
                              : cand.kept
                              ? "border-[#e2e0da] bg-[#f9f8f6] text-[#171717]"
                              : "border-[#efede8] text-[#9c9990] line-through"
                          }`}
                        >
                          {cand.display}
                        </span>
                      </td>
                      <td className="w-[45%] py-1.5 pr-2">
                        <div className="h-2 w-full bg-[#f0eee8]">
                          <div
                            className="h-full transition-all duration-150"
                            style={{
                              width: `${widthPct}%`,
                              backgroundColor: cand.chosen
                                ? "#b84a27"
                                : cand.kept
                                ? "#1e4e8c"
                                : "#cfcbc2",
                            }}
                          />
                        </div>
                      </td>
                      <td className="py-1.5 pr-2 text-right text-[10.5px] text-[#78776f]">
                        {cand.logit.toFixed(2)}
                      </td>
                      <td
                        className={`py-1.5 text-right text-[11px] ${
                          cand.chosen
                            ? "font-semibold text-[#b84a27]"
                            : cand.kept
                            ? "text-[#171717]"
                            : "text-[#9c9990]"
                        }`}
                      >
                        {(prob * 100).toFixed(1)}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            </div>
          )}
        </section>

        <section className="border border-[#e2e0da] bg-white p-4">
          <div className="mb-2.5 flex items-center justify-between border-b border-[#efede8] pb-2">
            <h2 className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#52524e]">
              Tokenized Prompt
            </h2>
            <span className="font-mono text-[10.5px] text-[#78776f]">
              {tokenizer?.mode === "bpe" ? "bpe" : "char"} · V={tokenizer?.vocabSize ?? 0}
            </span>
          </div>

          <div className="flex max-h-[168px] flex-wrap gap-1 overflow-y-auto">
            {promptIds.length === 0 ? (
              <span className="font-mono text-[11px] text-[#78776f]">empty prompt</span>
            ) : (
              promptIds.slice(-blockSize).map((id, idx) => (
                <span
                  key={`${id}-${idx}`}
                  className="inline-flex items-center gap-1 border border-[#e2e0da] bg-[#f9f8f6] px-1.5 py-0.5 font-mono text-[10.5px]"
                >
                  <span className="text-[#171717]">
                    {formatTokenDisplay(tokenizer?.tokenString(id) ?? "")}
                  </span>
                  <span className="text-[#78776f] text-[9.5px] tabular-nums">{id}</span>
                </span>
              ))
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
