"use client";

import React, { useMemo, useState } from "react";
import type { TrainPoint } from "@/gpt/types";

interface LossChartProps {
  points: TrainPoint[];
  baselineLoss: number | null;
  totalSteps: number;
}

export function LossChart({ points, baselineLoss, totalSteps }: LossChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 760;
  const height = 278;
  const pad = { top: 20, right: 20, bottom: 42, left: 56 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const { maxX, minY, maxY, yTicks, xTicks } = useMemo(() => {
    const vals: number[] = [];
    for (const p of points) {
      if (Number.isFinite(p.trainLoss)) vals.push(p.trainLoss);
      if (p.valLoss !== null && Number.isFinite(p.valLoss)) vals.push(p.valLoss);
    }
    if (baselineLoss !== null && Number.isFinite(baselineLoss)) vals.push(baselineLoss);
    const rawMin = vals.length > 0 ? Math.min(...vals) : 0;
    const rawMax = vals.length > 0 ? Math.max(...vals) : 4.5;
    const min = Math.max(0, Math.floor((rawMin - 0.15) * 2) / 2);
    const max = Math.ceil((rawMax + 0.25) * 2) / 2;
    const spanY = Math.max(0.5, max - min);
    const yTickCount = 5;
    const yT = Array.from({ length: yTickCount }, (_, i) => min + (spanY * i) / (yTickCount - 1));
    const mX = Math.max(totalSteps || 10, points.at(-1)?.step ?? 10, 10);
    const xT = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(mX * f));
    return { maxX: mX, minY: min, maxY: min + spanY, yTicks: yT, xTicks: xT };
  }, [points, baselineLoss, totalSteps]);

  const toX = (step: number) => pad.left + (step / Math.max(1, maxX)) * plotW;
  const toY = (loss: number) => pad.top + plotH - ((loss - minY) / Math.max(1e-6, maxY - minY)) * plotH;

  const trainPath = useMemo(() => {
    if (points.length === 0) return "";
    return points
      .map((p, i) => `${i === 0 ? "M" : "L"}${toX(p.step).toFixed(1)},${toY(p.trainLoss).toFixed(1)}`)
      .join(" ");
  }, [points, maxX, minY, maxY]);

  const valPoints = useMemo(() => points.filter((p) => p.valLoss !== null), [points]);

  const valPath = useMemo(() => {
    if (valPoints.length === 0) return "";
    return valPoints
      .map((p, i) => `${i === 0 ? "M" : "L"}${toX(p.step).toFixed(1)},${toY(p.valLoss as number).toFixed(1)}`)
      .join(" ");
  }, [valPoints, maxX, minY, maxY]);

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (points.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const stepGuess = ((relX - pad.left) / plotW) * maxX;
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < points.length; i++) {
      const dist = Math.abs(points[i].step - stepGuess);
      if (dist < bestDist) {
        bestDist = dist;
        best = i;
      }
    }
    setHoverIdx(best);
  };

  const activePoint = hoverIdx !== null ? points[hoverIdx] : null;

  return (
    <div className="relative w-full select-none">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto"
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverIdx(null)}
        role="img"
        aria-label="Training and validation cross-entropy loss curve"
      >
        {/* Plot frame (scientific axes box) */}
        <rect
          x={pad.left}
          y={pad.top}
          width={plotW}
          height={plotH}
          fill="#fdfcfb"
          stroke="#d8d5ce"
          strokeWidth="1"
        />

        {/* Horizontal grid */}
        {yTicks.map((tick) => {
          const y = toY(tick);
          return (
            <g key={tick}>
              <line
                x1={pad.left}
                x2={width - pad.right}
                y1={y}
                y2={y}
                stroke="#eceae4"
                strokeWidth="1"
              />
              <line x1={pad.left - 4} x2={pad.left} y1={y} y2={y} stroke="#b5b1a6" strokeWidth="1" />
              <text
                x={pad.left - 8}
                y={y + 3.5}
                textAnchor="end"
                fill="#52524e"
                fontSize="10.5"
                fontFamily="var(--font-mono)"
              >
                {tick.toFixed(1)}
              </text>
            </g>
          );
        })}

        {/* X axis ticks */}
        {xTicks.map((tick, idx) => {
          const x = toX(tick);
          return (
            <g key={`${tick}-${idx}`}>
              <line
                x1={x}
                x2={x}
                y1={pad.top}
                y2={pad.top + plotH}
                stroke="#f2f0eb"
                strokeWidth="1"
              />
              <line
                x1={x}
                x2={x}
                y1={pad.top + plotH}
                y2={pad.top + plotH + 4}
                stroke="#b5b1a6"
                strokeWidth="1"
              />
              <text
                x={x}
                y={pad.top + plotH + 17}
                textAnchor={idx === 0 ? "start" : idx === xTicks.length - 1 ? "end" : "middle"}
                fill="#52524e"
                fontSize="10.5"
                fontFamily="var(--font-mono)"
              >
                {tick}
              </text>
            </g>
          );
        })}

        {/* Axis labels */}
        <text
          x={pad.left + plotW / 2}
          y={height - 6}
          textAnchor="middle"
          fill="#52524e"
          fontSize="10.5"
          fontFamily="var(--font-sans)"
        >
          Optimizer step
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          fill="#52524e"
          fontSize="10.5"
          fontFamily="var(--font-sans)"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
        >
          Loss (nats/token)
        </text>

        {/* Uniform random baseline ln(V) */}
        {baselineLoss !== null && baselineLoss >= minY && baselineLoss <= maxY && (
          <g>
            <line
              x1={pad.left}
              x2={width - pad.right}
              y1={toY(baselineLoss)}
              y2={toY(baselineLoss)}
              stroke="#78776f"
              strokeWidth="1"
              strokeDasharray="4 4"
            />
            <text
              x={width - pad.right - 4}
              y={toY(baselineLoss) - 5}
              textAnchor="end"
              fill="#52524e"
              fontSize="10"
              fontFamily="var(--font-mono)"
            >
              uniform baseline ln(V) = {baselineLoss.toFixed(2)}
            </text>
          </g>
        )}

        {/* Train loss curve */}
        {trainPath && (
          <path
            d={trainPath}
            fill="none"
            stroke="#1e4e8c"
            strokeWidth="1.65"
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        )}

        {/* Validation loss curve */}
        {valPath && (
          <path
            d={valPath}
            fill="none"
            stroke="#b84a27"
            strokeWidth="1.75"
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        )}

        {valPoints.map((p) => (
          <circle
            key={`val-${p.step}`}
            cx={toX(p.step)}
            cy={toY(p.valLoss as number)}
            r="2.6"
            fill="#ffffff"
            stroke="#b84a27"
            strokeWidth="1.4"
          />
        ))}

        {points.length === 0 && (
          <text
            x={pad.left + plotW / 2}
            y={pad.top + plotH / 2}
            textAnchor="middle"
            fill="#78776f"
            fontSize="12"
            fontFamily="var(--font-mono)"
          >
            no training run recorded yet
          </text>
        )}

        {activePoint && (
          <g>
            <line
              x1={toX(activePoint.step)}
              x2={toX(activePoint.step)}
              y1={pad.top}
              y2={pad.top + plotH}
              stroke="#9c9990"
              strokeWidth="1"
              strokeDasharray="2 2"
            />
            <circle cx={toX(activePoint.step)} cy={toY(activePoint.trainLoss)} r="3.4" fill="#1e4e8c" />
            {activePoint.valLoss !== null && (
              <circle cx={toX(activePoint.step)} cy={toY(activePoint.valLoss)} r="3.4" fill="#b84a27" />
            )}
          </g>
        )}
      </svg>

      {activePoint && (
        <div className="pointer-events-none absolute top-3 right-6 border border-[#d8d5ce] bg-white px-2.5 py-1.5 font-mono text-[10.5px] text-[#171717] tabular-nums">
          <div className="text-[#78776f]">step {activePoint.step}</div>
          <div className="mt-0.5 flex items-center gap-3">
            <span className="text-[#1e4e8c]">train {activePoint.trainLoss.toFixed(3)}</span>
            {activePoint.valLoss !== null && (
              <span className="text-[#b84a27]">val {activePoint.valLoss.toFixed(3)}</span>
            )}
          </div>
          <div className="text-[#52524e]">
            ppl {Math.exp(activePoint.valLoss ?? activePoint.trainLoss).toFixed(1)} · lr{" "}
            {activePoint.lr.toExponential(1)}
          </div>
        </div>
      )}
    </div>
  );
}
