"use client";

import React, { useMemo, useState } from "react";
import { Layers, Network, Search } from "lucide-react";
import type { TinyGPT } from "@/gpt/model";
import { formatTokenDisplay } from "@/gpt/rng";
import type { Tokenizer } from "@/gpt/tokenizer";
import type { ForwardInspection } from "@/gpt/types";
import { AttentionCanvas } from "./AttentionCanvas";

interface InspectViewProps {
  model: TinyGPT | null;
  tokenizer: Tokenizer | null;
  inspectText: string;
  onInspectTextChange: (val: string) => void;
  inspection: ForwardInspection | null;
}

export function InspectView({
  model,
  tokenizer,
  inspectText,
  onInspectTextChange,
  inspection,
}: InspectViewProps) {
  const [selectedLayer, setSelectedLayer] = useState(0);
  const [selectedHead, setSelectedHead] = useState<number | "avg">(0);
  const [selectedTokenId, setSelectedTokenId] = useState<number>(0);

  const nLayer = model?.config.nLayer ?? 1;
  const nHead = model?.config.nHead ?? 1;
  const safeLayer = Math.min(selectedLayer, nLayer - 1);
  const safeHead = selectedHead === "avg" ? "avg" : Math.min(selectedHead, nHead - 1);

  const breakdown = useMemo(() => (model ? model.parameterBreakdown() : null), [model]);

  const activeMatrix = useMemo(() => {
    if (!inspection) return null;
    const layerAttn = inspection.attentions[safeLayer];
    if (!layerAttn || layerAttn.length === 0) return null;
    if (safeHead !== "avg") {
      return layerAttn[safeHead];
    }
    const len = layerAttn[0].length;
    const avg = new Float32Array(len);
    for (let h = 0; h < layerAttn.length; h++) {
      const m = layerAttn[h];
      for (let i = 0; i < len; i++) avg[i] += m[i];
    }
    const inv = 1 / layerAttn.length;
    for (let i = 0; i < len; i++) avg[i] *= inv;
    return avg;
  }, [inspection, safeLayer, safeHead]);

  const activeSummary = useMemo(() => {
    if (!inspection || safeHead === "avg") return null;
    return (
      inspection.headSummaries.find((s) => s.layer === safeLayer && s.head === safeHead) ?? null
    );
  }, [inspection, safeLayer, safeHead]);

  const safeTokenId = tokenizer ? Math.min(selectedTokenId, Math.max(0, tokenizer.vocabSize - 1)) : 0;

  const neighbors = useMemo(() => {
    if (!model || !tokenizer) return [];
    return model.nearestEmbeddings(safeTokenId, tokenizer.vocab, 10);
  }, [model, tokenizer, safeTokenId]);

  const blockRows = useMemo(() => {
    if (!model || !breakdown) return [];
    const { total } = breakdown;
    return [
      {
        label: "Token Embedding (wte)",
        shape: `[${model.config.vocabSize}, ${model.config.nEmbd}]`,
        params: breakdown.tokenEmbedding,
        color: "#5c8ef5",
      },
      {
        label: "Position Embedding (wpe)",
        shape: `[${model.config.blockSize}, ${model.config.nEmbd}]`,
        params: breakdown.positionEmbedding,
        color: "#7ca6f8",
      },
      {
        label: `Causal Self-Attention ×${model.config.nLayer}`,
        shape: `QKV [${model.config.nEmbd}, ${3 * model.config.nEmbd}]`,
        params: breakdown.attention,
        color: "#f09a4e",
      },
      {
        label: `GELU Feed-Forward MLP ×${model.config.nLayer}`,
        shape: `[${model.config.nEmbd} → ${4 * model.config.nEmbd} → ${model.config.nEmbd}]`,
        params: breakdown.mlp,
        color: "#3fd1a0",
      },
      {
        label: "Pre/Final LayerNorm",
        shape: `${2 * model.config.nLayer + 1} norms × 2`,
        params: breakdown.layerNorm,
        color: "#a7b0c2",
      },
      {
        label: "LM Head (weight-tied to wte)",
        shape: `[${model.config.nEmbd}, ${model.config.vocabSize}]`,
        params: 0,
        color: "#666e82",
      },
    ].map((r) => ({
      ...r,
      pct: total > 0 ? (r.params / total) * 100 : 0,
    }));
  }, [model, breakdown]);

  return (
    <div className="space-y-5">
      {/* Attention Heatmap Section */}
      <div className="rounded-2xl border border-white/[0.08] bg-[#10131b] p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-[#f09a4e]" />
              <h2 className="text-xs font-medium uppercase tracking-wider text-[#939bae]">
                Causal Self-Attention Map
              </h2>
            </div>
            <p className="mt-1 text-xs text-[#666e82]">
              Every row (query token) attends strictly to itself and prior keys (lower triangle).
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {/* Layer selector */}
            <div className="flex items-center gap-1.5 rounded-lg border border-white/[0.08] bg-[#090b10] p-1">
              <span className="px-1.5 text-[10px] font-mono uppercase text-[#666e82]">Layer</span>
              {Array.from({ length: nLayer }, (_, l) => (
                <button
                  key={l}
                  type="button"
                  onClick={() => setSelectedLayer(l)}
                  className={`rounded-md px-2.5 py-1 font-mono text-xs transition ${
                    safeLayer === l
                      ? "bg-[#5c8ef5]/20 text-[#94b8fc] font-semibold"
                      : "text-[#7b8396] hover:text-[#f2efe9]"
                  }`}
                >
                  L{l}
                </button>
              ))}
            </div>

            {/* Head selector */}
            <div className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-[#090b10] p-1">
              <span className="px-1.5 text-[10px] font-mono uppercase text-[#666e82]">Head</span>
              {Array.from({ length: nHead }, (_, h) => (
                <button
                  key={h}
                  type="button"
                  onClick={() => setSelectedHead(h)}
                  className={`rounded-md px-2.5 py-1 font-mono text-xs transition ${
                    safeHead === h
                      ? "bg-[#f09a4e]/25 text-[#f7be85] font-semibold"
                      : "text-[#7b8396] hover:text-[#f2efe9]"
                  }`}
                >
                  H{h}
                </button>
              ))}
              <button
                type="button"
                onClick={() => setSelectedHead("avg")}
                className={`rounded-md px-2.5 py-1 font-mono text-xs transition ${
                  safeHead === "avg"
                    ? "bg-[#3fd1a0]/20 text-[#3fd1a0] font-semibold"
                    : "text-[#7b8396] hover:text-[#f2efe9]"
                }`}
              >
                Avg
              </button>
            </div>
          </div>
        </div>

        {/* Editable sequence input for attention inspection */}
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative flex-1 min-w-[240px]">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#666e82]" />
            <input
              type="text"
              value={inspectText}
              onChange={(e) => onInspectTextChange(e.target.value)}
              placeholder="Type text to run a forward pass and visualize attention…"
              className="w-full rounded-xl border border-white/[0.09] bg-[#090b10] py-2 pl-9 pr-3 font-mono text-xs text-[#f2efe9] focus:border-[#f09a4e]/60 focus:outline-none"
            />
          </div>
          {activeSummary && (
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
              <span className="rounded-full border border-[#f09a4e]/35 bg-[#f09a4e]/10 px-2.5 py-1 text-[#f7be85]">
                {activeSummary.label}
              </span>
              <span className="rounded-full border border-white/[0.08] bg-[#151924] px-2.5 py-1 text-[#939bae]">
                entropy {activeSummary.entropy.toFixed(2)}
              </span>
              <span className="rounded-full border border-white/[0.08] bg-[#151924] px-2.5 py-1 text-[#939bae]">
                prev {(activeSummary.prevTokenScore * 100).toFixed(0)}%
              </span>
            </div>
          )}
        </div>

        {activeMatrix && inspection ? (
          <AttentionCanvas
            matrix={activeMatrix}
            tokenStrings={inspection.tokenStrings}
            highlightRow={inspection.tokenStrings.length - 1}
          />
        ) : (
          <div className="rounded-xl border border-white/[0.06] bg-[#090b10] py-12 text-center text-xs text-[#666e82]">
            Enter at least one valid token to compute attention weights.
          </div>
        )}
      </div>

      {/* Bottom Grid: Architecture Breakdown + Embedding Cosine Similarity */}
      <div className="grid gap-5 lg:grid-cols-2">
        {/* Parameter Breakdown */}
        <div className="rounded-2xl border border-white/[0.08] bg-[#10131b] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Network className="h-4 w-4 text-[#5c8ef5]" />
              <h2 className="text-xs font-medium uppercase tracking-wider text-[#939bae]">
                Transformer Architecture
              </h2>
            </div>
            {breakdown && (
              <span className="font-mono text-xs text-[#f2efe9]">
                {breakdown.total.toLocaleString()} params
              </span>
            )}
          </div>

          {/* Pipeline chip diagram */}
          <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-white/[0.06] bg-[#090b10] p-3 font-mono text-[10.5px] text-[#c7cdd9]">
            <span className="rounded border border-[#5c8ef5]/35 bg-[#5c8ef5]/10 px-2 py-1 text-[#94b8fc]">
              Embed (wte+wpe)
            </span>
            <span className="text-[#565e70]">→</span>
            <span className="rounded border border-[#f09a4e]/35 bg-[#f09a4e]/10 px-2 py-1 text-[#f7be85]">
              {nLayer}× [LN → Causal Attn → + → LN → GELU MLP → +]
            </span>
            <span className="text-[#565e70]">→</span>
            <span className="rounded border border-[#3fd1a0]/35 bg-[#3fd1a0]/10 px-2 py-1 text-[#7fe3bf]">
              LN → wteᵀ → Softmax
            </span>
          </div>

          <div className="space-y-3">
            {blockRows.map((row) => (
              <div key={row.label} className="space-y-1">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <div className="min-w-0 truncate">
                    <span className="text-[#e5e2dc]">{row.label}</span>
                    <span className="ml-2 font-mono text-[10px] text-[#666e82]">{row.shape}</span>
                  </div>
                  <span className="shrink-0 font-mono text-[11px] text-[#939bae]">
                    {row.params.toLocaleString()} ({row.pct.toFixed(1)}%)
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.05]">
                  <div
                    className="h-full rounded-full"
                    style={{
                      width: `${row.params === 0 ? 0 : Math.max(1.5, row.pct)}%`,
                      backgroundColor: row.color,
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Learned Token Embedding Neighbors */}
        <div className="rounded-2xl border border-white/[0.08] bg-[#10131b] p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-xs font-medium uppercase tracking-wider text-[#939bae]">
                Embedding Space Neighbors
              </h2>
              <p className="mt-0.5 text-[11px] text-[#666e82]">
                Nearest tokens in learned <code className="font-mono text-[#939bae]">wte</code> space via cosine similarity.
              </p>
            </div>
            <span className="rounded-md border border-[#f09a4e]/35 bg-[#f09a4e]/10 px-2.5 py-1 font-mono text-xs text-[#f7be85]">
              &ldquo;{tokenizer ? formatTokenDisplay(tokenizer.tokenString(safeTokenId)) : ""}&rdquo;
            </span>
          </div>

          {/* Vocabulary selector grid */}
          {tokenizer && (
            <div className="flex flex-wrap gap-1 max-h-[112px] overflow-y-auto rounded-xl border border-white/[0.06] bg-[#090b10] p-2.5">
              {tokenizer.vocab.slice(0, 120).map((tok, id) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setSelectedTokenId(id)}
                  className={`rounded px-1.5 py-0.5 font-mono text-[11px] transition ${
                    safeTokenId === id
                      ? "bg-[#f09a4e] text-[#090b10] font-semibold"
                      : "bg-[#151924] text-[#b4bbc9] hover:bg-[#1b202e] hover:text-[#f2efe9]"
                  }`}
                >
                  {formatTokenDisplay(tok)}
                </button>
              ))}
            </div>
          )}

          <div className="space-y-2">
            {neighbors.map((nb) => {
              const barPct = Math.max(2, Math.abs(nb.similarity) * 100);
              return (
                <div key={nb.id} className="grid grid-cols-[54px_1fr_54px] items-center gap-3 text-xs font-mono">
                  <button
                    type="button"
                    onClick={() => setSelectedTokenId(nb.id)}
                    className="rounded border border-white/[0.09] bg-[#151924] px-2 py-0.5 text-center text-[#f2efe9] hover:border-[#f09a4e]/50"
                  >
                    {nb.display}
                  </button>
                  <div className="h-2 overflow-hidden rounded-full bg-white/[0.05]">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${barPct}%`,
                        background:
                          nb.similarity >= 0
                            ? "linear-gradient(90deg, #3fd1a0, #5c8ef5)"
                            : "linear-gradient(90deg, #f26c7d, #c24b5d)",
                      }}
                    />
                  </div>
                  <span className="text-right text-[11px] text-[#939bae]">
                    {nb.similarity.toFixed(2)}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
