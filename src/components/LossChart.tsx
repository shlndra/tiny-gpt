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
  const height = 270;
  const pad = { top: 20, right: 20, bottom: 34, left: 48 };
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
        className="w-full h-auto overflow-visible"
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverIdx(null)}
        role="img"
        aria-label="Training and validation cross-entropy loss curve"
      >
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
                stroke="rgba(255,255,255,0.06)"
                strokeWidth="1"
              />
              <text
                x={pad.left - 10}
                y={y + 4}
                textAnchor="end"
                fill="#7b8396"
                fontSize="11"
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
            <text
              key={`${tick}-${idx}`}
              x={x}
              y={height - 10}
              textAnchor={idx === 0 ? "start" : idx === xTicks.length - 1 ? "end" : "middle"}
              fill="#7b8396"
              fontSize="11"
              fontFamily="var(--font-mono)"
            >
              {tick}
            </text>
          );
        })}

        {/* Uniform random baseline ln(V) */}
        {baselineLoss !== null && baselineLoss >= minY && baselineLoss <= maxY && (
          <g>
            <line
              x1={pad.left}
              x2={width - pad.right}
              y1={toY(baselineLoss)}
              y2={toY(baselineLoss)}
              stroke="rgba(242,108,125,0.45)"
              strokeWidth="1.2"
              strokeDasharray="5 5"
            />
            <text
              x={width - pad.right}
              y={toY(baselineLoss) - 6}
              textAnchor="end"
              fill="#f26c7d"
              fontSize="10.5"
              fontFamily="var(--font-mono)"
              opacity={0.85}
            >
              random guess ln(V) = {baselineLoss.toFixed(2)}
            </text>
          </g>
        )}

        {/* Train loss curve */}
        {trainPath && (
          <path
            d={trainPath}
            fill="none"
            stroke="#5c8ef5"
            strokeWidth="2.1"
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        )}

        {/* Val loss curve */}
        {valPath && (
          <path
            d={valPath}
            fill="none"
            stroke="#3fd1a0"
            strokeWidth="2.2"
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        )}

        {valPoints.map((p) => (
          <circle
            key={`val-${p.step}`}
            cx={toX(p.step)}
            cy={toY(p.valLoss as number)}
            r="3"
            fill="#090b10"
            stroke="#3fd1a0"
            strokeWidth="1.8"
          />
        ))}

        {/* Empty state */}
        {points.length === 0 && (
          <text
            x={pad.left + plotW / 2}
            y={pad.top + plotH / 2}
            textAnchor="middle"
            fill="#6d758a"
            fontSize="13"
            fontFamily="var(--font-sans)"
          >
            Start training to plot live cross-entropy loss curves
          </text>
        )}

        {/* Hover crosshair */}
        {activePoint && (
          <g>
            <line
              x1={toX(activePoint.step)}
              x2={toX(activePoint.step)}
              y1={pad.top}
              y2={pad.top + plotH}
              stroke="rgba(255,255,255,0.22)"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
            <circle
              cx={toX(activePoint.step)}
              cy={toY(activePoint.trainLoss)}
              r="4.2"
              fill="#5c8ef5"
              stroke="#090b10"
              strokeWidth="1.5"
            />
            {activePoint.valLoss !== null && (
              <circle
                cx={toX(activePoint.step)}
                cy={toY(activePoint.valLoss)}
                r="4.2"
                fill="#3fd1a0"
                stroke="#090b10"
                strokeWidth="1.5"
              />
            )}
          </g>
        )}
      </svg>

      {activePoint && (
        <div
          className="pointer-events-none absolute top-2 right-3 rounded-lg border border-white/15 bg-[#0d1018]/95 px-3 py-2 font-mono text-[11px] shadow-xl backdrop-blur-sm"
        >
          <div className="text-[#939bae]">step {activePoint.step}</div>
          <div className="mt-1 flex items-center gap-3">
            <span className="text-[#5c8ef5]">train {activePoint.trainLoss.toFixed(3)}</span>
            {activePoint.valLoss !== null && (
              <span className="text-[#3fd1a0]">val {activePoint.valLoss.toFixed(3)}</span>
            )}
          </div>
          <div className="mt-0.5 text-[#7b8396]">
            ppl {Math.exp(activePoint.valLoss ?? activePoint.trainLoss).toFixed(1)} · lr{" "}
            {activePoint.lr.toExponential(1)}
          </div>
        </div>
      )}
    </div>
  );
}
