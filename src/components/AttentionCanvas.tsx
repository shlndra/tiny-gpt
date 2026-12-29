"use client";

import React, { useEffect, useRef, useState } from "react";
import { formatTokenDisplay } from "@/gpt/rng";

interface AttentionCanvasProps {
  matrix: Float32Array;
  tokenStrings: string[];
  highlightRow?: number | null;
}

/**
 * Publication-style causal self-attention heatmap rendered on high-DPI canvas.
 * Uses a sequential paper-to-vermilion scale (`#faf9f6` -> `#f1d5c2` -> `#d97f50` -> `#8c2f14`).
 */
export function AttentionCanvas({ matrix, tokenStrings, highlightRow = null }: AttentionCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hover, setHover] = useState<{ q: number; k: number; weight: number } | null>(null);

  const T = tokenStrings.length;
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
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, logicalWidth, logicalHeight);

    for (let q = 0; q < T; q++) {
      for (let k = 0; k < T; k++) {
        const x = labelMargin + k * cellSize;
        const y = labelMargin + q * cellSize;

        if (k > q) {
          // Masked future position (subtle crosshatch tone)
          ctx.fillStyle = "#f4f3ef";
          ctx.fillRect(x + 0.5, y + 0.5, cellSize - 1, cellSize - 1);
          continue;
        }

        const w = Math.max(0, Math.min(1, matrix[q * T + k] ?? 0));
        // Sequential paper -> peach -> vermilion -> deep rust
        let r: number;
        let g: number;
        let b: number;
        if (w < 0.35) {
          const t = w / 0.35;
          r = Math.round(250 + (236 - 250) * t);
          g = Math.round(248 + (196 - 248) * t);
          b = Math.round(242 + (170 - 242) * t);
        } else if (w < 0.72) {
          const t = (w - 0.35) / 0.37;
          r = Math.round(236 + (200 - 236) * t);
          g = Math.round(196 + (96 - 196) * t);
          b = Math.round(170 + (54 - 170) * t);
        } else {
          const t = (w - 0.72) / 0.28;
          r = Math.round(200 + (116 - 200) * t);
          g = Math.round(96 + (34 - 96) * t);
          b = Math.round(54 + (16 - 54) * t);
        }
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(x + 0.5, y + 0.5, cellSize - 1, cellSize - 1);
      }
    }

    if (highlightRow !== null && highlightRow >= 0 && highlightRow < T) {
      ctx.strokeStyle = "#171717";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(
        labelMargin + 0.5,
        labelMargin + highlightRow * cellSize + 0.5,
        (highlightRow + 1) * cellSize - 1,
        cellSize - 1
      );
    }

    if (hover) {
      ctx.strokeStyle = "#1e4e8c";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(
        labelMargin + hover.k * cellSize + 0.5,
        labelMargin + hover.q * cellSize + 0.5,
        cellSize - 1,
        cellSize - 1
      );
    }

    const showStep = T <= 28 ? 1 : T <= 44 ? 2 : 3;
    ctx.font = `${cellSize >= 18 ? 10 : 8.5}px "IBM Plex Mono", monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    for (let i = 0; i < T; i += showStep) {
      const disp = formatTokenDisplay(tokenStrings[i]).slice(0, 1);
      const isActiveQ = hover?.q === i || highlightRow === i;
      const isActiveK = hover?.k === i;

      ctx.fillStyle = isActiveK ? "#b84a27" : "#78776f";
      ctx.fillText(disp, labelMargin + i * cellSize + cellSize / 2, labelMargin / 2 + 1);

      ctx.fillStyle = isActiveQ ? "#b84a27" : "#78776f";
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
    <div className="space-y-2">
      <div className="overflow-auto border border-[#e2e0da] bg-white p-3">
        <canvas
          ref={canvasRef}
          style={{
            width: "100%",
            maxWidth: logicalWidth,
            height: "auto",
            aspectRatio: `${logicalWidth} / ${logicalHeight}`,
          }}
          className="mx-auto block cursor-crosshair"
          onMouseMove={handleMove}
          onMouseLeave={() => setHover(null)}
        />
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[#52524e] min-h-[20px] tabular-nums">
        {hover ? (
          <span>
            α[{hover.q}, {hover.k}] ({formatTokenDisplay(tokenStrings[hover.q])} →{" "}
            {formatTokenDisplay(tokenStrings[hover.k])}) ={" "}
            {hover.k > hover.q ? (
              <span className="text-[#78776f]">−∞ (masked)</span>
            ) : (
              <span className="font-semibold text-[#b84a27]">{hover.weight.toFixed(4)}</span>
            )}
          </span>
        ) : (
          <span className="text-[#78776f]">
            Move cursor across lower triangle to inspect softmax attention weight α[q, k].
          </span>
        )}
        <div className="flex items-center gap-1.5 text-[10px] text-[#78776f]">
          <span>0.0</span>
          <span
            className="inline-block h-2 w-20 border border-[#d8d5ce]"
            style={{
              background: "linear-gradient(90deg, #faf8f2 0%, #ecc4aa 35%, #c86036 72%, #742210 100%)",
            }}
          />
          <span>1.0</span>
        </div>
      </div>
    </div>
  );
}
