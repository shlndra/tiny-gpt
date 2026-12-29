"use client";

import React, { useMemo, useState } from "react";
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
        label: "wte (token embedding)",
        shape: `[${model.config.vocabSize}, ${model.config.nEmbd}]`,
        params: breakdown.tokenEmbedding,
      },
      {
        label: "wpe (position embedding)",
        shape: `[${model.config.blockSize}, ${model.config.nEmbd}]`,
        params: breakdown.positionEmbedding,
      },
      {
        label: `attn (qkv + proj) ×${model.config.nLayer}`,
        shape: `[${model.config.nEmbd}, ${3 * model.config.nEmbd}]`,
        params: breakdown.attention,
      },
      {
        label: `mlp (fc1 + gelu + fc2) ×${model.config.nLayer}`,
        shape: `[${model.config.nEmbd}→${4 * model.config.nEmbd}→${model.config.nEmbd}]`,
        params: breakdown.mlp,
      },
      {
        label: "layernorm (pre + final)",
        shape: `${2 * model.config.nLayer + 1} × 2 × ${model.config.nEmbd}`,
        params: breakdown.layerNorm,
      },
      {
        label: "lm_head (weight-tied wteᵀ)",
        shape: `[${model.config.nEmbd}, ${model.config.vocabSize}]`,
        params: 0,
      },
    ].map((r) => ({ ...r, pct: total > 0 ? (r.params / total) * 100 : 0 }));
  }, [model, breakdown]);

  return (
    <div className="space-y-4">
      <section className="border border-[#e2e0da] bg-white p-4 space-y-3.5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#52524e]">
              Causal Self-Attention · softmax(QKᵀ / √d_k + M)
            </h2>
            <p className="mt-0.5 text-[12px] text-[#78776f]">
              Lower-triangular attention weights for a live forward pass.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
            <div className="flex flex-wrap border border-[#d8d5ce]">
              {Array.from({ length: nLayer }, (_, l) => (
                <button
                  key={l}
                  type="button"
                  onClick={() => setSelectedLayer(l)}
                  className={`px-2.5 py-1.5 sm:py-1 transition ${
                    safeLayer === l ? "bg-[#171717] text-white" : "text-[#52524e] hover:bg-[#f3f2ee]"
                  }`}
                >
                  L{l}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap border border-[#d8d5ce]">
              {Array.from({ length: nHead }, (_, h) => (
                <button
                  key={h}
                  type="button"
                  onClick={() => setSelectedHead(h)}
                  className={`px-2.5 py-1.5 sm:py-1 transition ${
                    safeHead === h ? "bg-[#b84a27] text-white" : "text-[#52524e] hover:bg-[#f3f2ee]"
                  }`}
                >
                  H{h}
                </button>
              ))}
              <button
                type="button"
                onClick={() => setSelectedHead("avg")}
                className={`px-2.5 py-1.5 sm:py-1 transition ${
                  safeHead === "avg" ? "bg-[#1e4e8c] text-white" : "text-[#52524e] hover:bg-[#f3f2ee]"
                }`}
              >
                mean
              </button>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 sm:gap-3">
          <input
            type="text"
            value={inspectText}
            onChange={(e) => onInspectTextChange(e.target.value)}
            placeholder="Input sequence for forward pass..."
            className="min-w-0 w-full sm:w-auto sm:flex-1 border border-[#d8d5ce] bg-[#fdfcfb] px-3 py-1.5 font-mono text-[12px] text-[#171717] focus:border-[#171717] focus:outline-none"
          />
          {activeSummary && (
            <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-[#52524e] tabular-nums">
              <span className="border border-[#eac9bc] bg-[#fbf2ee] px-2 py-0.5 text-[#b84a27]">
                {activeSummary.label.toLowerCase()}
              </span>
              <span>H_norm={activeSummary.entropy.toFixed(2)}</span>
              <span>prev={(activeSummary.prevTokenScore * 100).toFixed(0)}%</span>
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
          <div className="border border-[#e2e0da] bg-[#fdfcfb] py-12 text-center font-mono text-xs text-[#78776f]">
            enter at least one valid vocab token
          </div>
        )}
      </section>

      <div className="grid gap-4 lg:grid-cols-2">
        {/* Parameter table */}
        <section className="min-w-0 border border-[#e2e0da] bg-white p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#efede8] pb-2">
            <h2 className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#52524e]">
              Parameter Budget
            </h2>
            {breakdown && (
              <span className="font-mono text-[12px] font-semibold text-[#171717] tabular-nums">
                {breakdown.total.toLocaleString()} params
              </span>
            )}
          </div>

          <div className="overflow-x-auto border border-[#efede8] bg-[#f9f8f6] px-3 py-2 font-mono text-[11px] text-[#52524e] whitespace-nowrap">
            x ← x + Attn(LN(x)); x ← x + MLP(LN(x)); logits = LN(x) · wteᵀ
          </div>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[390px] font-mono text-[11.5px] tabular-nums">
              <thead className="border-b border-[#e2e0da] text-[10px] uppercase text-[#78776f]">
                <tr>
                  <th className="py-1.5 text-left font-normal">module</th>
                  <th className="py-1.5 text-left font-normal">shape</th>
                  <th className="py-1.5 text-right font-normal">params</th>
                  <th className="py-1.5 text-right font-normal">share</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#f2f0eb]">
                {blockRows.map((row) => (
                  <tr key={row.label}>
                    <td className="py-2 pr-2 text-[#171717]">{row.label}</td>
                    <td className="py-2 pr-2 text-[10.5px] text-[#78776f]">{row.shape}</td>
                    <td className="py-2 pr-2 text-right text-[#171717]">
                      {row.params.toLocaleString()}
                    </td>
                    <td className="py-2 text-right text-[#52524e]">{row.pct.toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <p className="pt-1 font-mono text-[10.5px] text-[#78776f]">
            Verified by central finite-difference gradient check across all parameter tensors (`npm run test:gpt`).
          </p>
        </section>

        {/* Embedding cosine neighbors */}
        <section className="min-w-0 border border-[#e2e0da] bg-white p-4 space-y-3">
          <div className="flex items-center justify-between border-b border-[#efede8] pb-2">
            <div>
              <h2 className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#52524e]">
                wte Embedding Neighbors (Cosine)
              </h2>
            </div>
            <span className="border border-[#eac9bc] bg-[#fbf2ee] px-2 py-0.5 font-mono text-[11px] text-[#b84a27]">
              &ldquo;{tokenizer ? formatTokenDisplay(tokenizer.tokenString(safeTokenId)) : ""}&rdquo;
            </span>
          </div>

          {tokenizer && (
            <div className="flex max-h-[108px] flex-wrap gap-1 overflow-y-auto border border-[#efede8] bg-[#fdfcfb] p-2">
              {tokenizer.vocab.slice(0, 120).map((tok, id) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setSelectedTokenId(id)}
                  className={`border px-1.5 py-0.5 font-mono text-[10.5px] transition ${
                    safeTokenId === id
                      ? "border-[#171717] bg-[#171717] text-white"
                      : "border-[#e2e0da] bg-white text-[#52524e] hover:border-[#b5b1a6] hover:text-[#171717]"
                  }`}
                >
                  {formatTokenDisplay(tok)}
                </button>
              ))}
            </div>
          )}

          <div className="space-y-1.5">
            {neighbors.map((nb) => {
              const barPct = Math.max(2, Math.abs(nb.similarity) * 100);
              return (
                <div
                  key={nb.id}
                  className="grid grid-cols-[44px_1fr_48px] items-center gap-2.5 font-mono text-[11.5px] tabular-nums"
                >
                  <button
                    type="button"
                    onClick={() => setSelectedTokenId(nb.id)}
                    className="border border-[#e2e0da] bg-[#f9f8f6] px-1.5 py-0.5 text-center text-[#171717] hover:border-[#b84a27]"
                  >
                    {nb.display}
                  </button>
                  <div className="h-2 bg-[#f0eee8]">
                    <div
                      className="h-full"
                      style={{
                        width: `${barPct}%`,
                        backgroundColor: nb.similarity >= 0 ? "#1e4e8c" : "#b84a27",
                      }}
                    />
                  </div>
                  <span className="text-right text-[11px] text-[#52524e]">
                    {nb.similarity.toFixed(2)}
                  </span>
                </div>
              );
            })}
          </div>
        </section>
      </div>
    </div>
  );
}
