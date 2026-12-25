"use client";

import React, { useEffect, useRef, useState } from "react";
import { formatTokenDisplay } from "@/gpt/rng";

interface AttentionCanvasProps {
  matrix: Float32Array;
  tokenStrings: string[];
  /** Optionally highlight a specific query row (e.g., locked generated position) */
  highlightRow?: number | null;
}

/**
 * High-DPI HTML5 Canvas heatmap for causal self-attention weights [T x T].
 * Upper triangle (future keys j > i) is masked out to illustrate strict causality.
 */
export function AttentionCanvas({ matrix, tokenStrings, highlightRow = null }: AttentionCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hover, setHover] = useState<{ q: number; k: number; weight: number } | null>(null);

  const T = tokenStrings.length;
  const maxLabelChars = 1;
  const cellSize = T <= 16 ? 26 : T <= 28 ? 19 : T <= 44 ? 14 : 10;
  const labelMargin = T <= 28 ? 28 : 22;
  const logicalWidth = labelMargin + T * cellSize + 8;
  const logicalHeight = labelMargin + T * cellSize + 8;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || T === 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(logicalWidth * dpr);
    canvas.height = Math.round(logicalHeight * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, logicalWidth, logicalHeight);

    // Subtle background
    ctx.fillStyle = "#0b0e15";
    ctx.fillRect(0, 0, logicalWidth, logicalHeight);

    // Cells
    for (let q = 0; q < T; q++) {
      for (let k = 0; k < T; k++) {
        const x = labelMargin + k * cellSize;
        const y = labelMargin + q * cellSize;

        if (k > q) {
          // Masked future position
          ctx.fillStyle = "rgba(255,255,255,0.018)";
          ctx.fillRect(x + 0.5, y + 0.5, cellSize - 1, cellSize - 1);
          continue;
        }

        const w = Math.max(0, Math.min(1, matrix[q * T + k] ?? 0));
        // Perceptually crisp dark slate -> cobalt -> warm amber gradient
        let r: number;
        let g: number;
        let b: number;
        if (w < 0.35) {
          const t = w / 0.35;
          r = Math.round(16 + (54 - 16) * t);
          g = Math.round(21 + (84 - 21) * t);
          b = Math.round(33 + (168 - 33) * t);
        } else {
          const t = (w - 0.35) / 0.65;
          r = Math.round(54 + (245 - 54) * t);
          g = Math.round(84 + (165 - 84) * t);
          b = Math.round(168 + (78 - 168) * t);
        }
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(x + 0.5, y + 0.5, cellSize - 1, cellSize - 1);
      }
    }

    // Highlight active hovered row/col or locked row
    if (highlightRow !== null && highlightRow >= 0 && highlightRow < T) {
      ctx.strokeStyle = "rgba(240,154,78,0.85)";
      ctx.lineWidth = 1.4;
      ctx.strokeRect(
        labelMargin + 0.5,
        labelMargin + highlightRow * cellSize + 0.5,
        (highlightRow + 1) * cellSize - 1,
        cellSize - 1
      );
    }

    if (hover) {
      ctx.strokeStyle = "#f2efe9";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(
        labelMargin + hover.k * cellSize + 0.5,
        labelMargin + hover.q * cellSize + 0.5,
        cellSize - 1,
        cellSize - 1
      );
    }

    // Axis token labels
    const showStep = T <= 28 ? 1 : T <= 44 ? 2 : 3;
    ctx.font = `${cellSize >= 18 ? 10.5 : 9}px "JetBrains Mono", monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    for (let i = 0; i < T; i += showStep) {
      const disp = formatTokenDisplay(tokenStrings[i]).slice(0, maxLabelChars);
      const isActiveQ = hover?.q === i || highlightRow === i;
      const isActiveK = hover?.k === i;

      // Key labels (top)
      ctx.fillStyle = isActiveK ? "#f09a4e" : "#80889c";
      ctx.fillText(disp, labelMargin + i * cellSize + cellSize / 2, labelMargin / 2 + 1);

      // Query labels (left)
      ctx.fillStyle = isActiveQ ? "#f09a4e" : "#80889c";
      ctx.fillText(disp, labelMargin / 2 - 1, labelMargin + i * cellSize + cellSize / 2);
    }
  }, [matrix, tokenStrings, T, cellSize, labelMargin, logicalWidth, logicalHeight, hover, highlightRow]);

  const handleMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * logicalWidth;
    const y = ((e.clientY - rect.top) / rect.height) * logicalHeight;
    const k = Math.floor((x - labelMargin) / cellSize);
    const q = Math.floor((y - labelMargin) / cellSize);
    if (q >= 0 && q < T && k >= 0 && k < T) {
      setHover({ q, k, weight: k <= q ? matrix[q * T + k] ?? 0 : 0 });
    } else {
      setHover(null);
    }
  };

  return (
    <div className="space-y-2.5">
      <div className="overflow-auto rounded-xl border border-white/[0.08] bg-[#0b0e15] p-3">
        <canvas
          ref={canvasRef}
          style={{ width: logicalWidth, height: logicalHeight, maxWidth: "100%" }}
          className="mx-auto block cursor-crosshair"
          onMouseMove={handleMove}
          onMouseLeave={() => setHover(null)}
        />
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-[#939bae] min-h-[22px]">
        {hover ? (
          <div className="flex items-center gap-2">
            <span className="rounded bg-[#151924] px-1.5 py-0.5 text-[#f2efe9]">
              q[{hover.q}] &ldquo;{formatTokenDisplay(tokenStrings[hover.q])}&rdquo;
            </span>
            <span>→</span>
            <span className="rounded bg-[#151924] px-1.5 py-0.5 text-[#f2efe9]">
              k[{hover.k}] &ldquo;{formatTokenDisplay(tokenStrings[hover.k])}&rdquo;
            </span>
            {hover.k > hover.q ? (
              <span className="text-[#f26c7d]">masked (future)</span>
            ) : (
              <span className="text-[#f09a4e] font-semibold">
                {(hover.weight * 100).toFixed(1)}% weight
              </span>
            )}
          </div>
        ) : (
          <span className="text-[#666e82]">
            Hover any cell to inspect query → key attention weights (upper triangle masked).
          </span>
        )}
        <div className="flex items-center gap-1.5 text-[10px]">
          <span>0%</span>
          <span
            className="inline-block h-2.5 w-20 rounded-sm"
            style={{
              background: "linear-gradient(90deg, #101521 0%, #3654a8 35%, #f5a54e 100%)",
            }}
          />
          <span>100%</span>
        </div>
      </div>
    </div>
  );
}
