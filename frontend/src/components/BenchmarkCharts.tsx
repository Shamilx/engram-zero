"use client";

import { useState } from "react";
import {
  MQUAKE_BENCHMARKS,
  POS0_SINK_DATA,
  SPEED_ACCURACY_CURVE,
} from "@/lib/benchmark-data";

const BAR_CHART_ITEMS = [
  MQUAKE_BENCHMARKS[0],
  MQUAKE_BENCHMARKS[2],
  MQUAKE_BENCHMARKS[4],
  MQUAKE_BENCHMARKS[5],
  MQUAKE_BENCHMARKS[6],
  MQUAKE_BENCHMARKS[7],
];

const LATENCY_ITEMS = [
  { label: "Engram CF+8", ms: 294.5, tokens: 18.7, primary: true },
  { label: "Frozen Base", ms: 321.3, tokens: 18.7, primary: false },
  { label: "RAG-1 Oracle", ms: 431.3, tokens: 33.6, primary: false },
  { label: "Online LoRA", ms: 912.7, tokens: 18.7, primary: false },
  { label: "RAG-50 Stuffed", ms: 1987.8, tokens: 668.7, primary: false },
];

export function BenchmarkCharts() {
  const [hoveredBar, setHoveredBar] = useState<string | null>(null);
  const [hoveredPoint, setHoveredPoint] = useState<number | null>(null);

  const activeBarObj = BAR_CHART_ITEMS.find((b) => b.id === hoveredBar) ?? null;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
      {/* Chart 1: Multi-hop accuracy vs locality */}
      <figure className="cut p-6">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <figcaption className="font-display text-base font-medium text-ink">
            2-hop accuracy vs. locality retention (%)
          </figcaption>
          <span className="font-mono text-xs text-muted tabular-nums">
            {activeBarObj
              ? `${activeBarObj.shortLabel}: ${activeBarObj.multiHopPct}% 2-hop, ${activeBarObj.localityPct}% locality`
              : "Hover bars to inspect"}
          </span>
        </div>
        <p className="mt-1.5 mb-5 text-sm text-ink-2">
          MQuAKE-CF-3k (N = 50 + 20 locality controls, frozen Qwen2.5-3B, Colab T4). Solid black highlights Engram CF+8.
        </p>

        <svg
          viewBox="0 0 560 280"
          role="img"
          aria-label="Bar chart comparing 2-hop accuracy and locality retention across Engram, RAG, and Online LoRA"
          className="h-auto w-full"
        >
          {[0, 25, 50, 75, 100].map((tick) => {
            const y = 230 - tick * 1.9;
            return (
              <g key={tick}>
                <line
                  x1="44"
                  y1={y}
                  x2="545"
                  y2={y}
                  stroke="var(--color-rule)"
                  strokeWidth="1"
                />
                <text
                  x="36"
                  y={y + 4}
                  textAnchor="end"
                  fontSize="10"
                  fontFamily="var(--font-outlier)"
                  fill="var(--color-muted)"
                >
                  {tick}
                </text>
              </g>
            );
          })}

          {BAR_CHART_ITEMS.map((item, idx) => {
            const xBase = 56 + idx * 81;
            const mhHeight = item.multiHopPct * 1.9;
            const locHeight = item.localityPct * 1.9;
            const isHero = item.id === "engram-cf-8";
            const fill = isHero
              ? "var(--color-accent)"
              : item.category === "engram"
              ? "var(--color-ink)"
              : "var(--color-muted)";
            const dimmed = hoveredBar !== null && hoveredBar !== item.id;

            return (
              <g
                key={item.id}
                onMouseEnter={() => setHoveredBar(item.id)}
                onMouseLeave={() => setHoveredBar(null)}
                style={{ opacity: dimmed ? 0.35 : 1, transition: "opacity 160ms ease-out" }}
                className="cursor-pointer"
              >
                <rect
                  x={xBase}
                  y={230 - mhHeight}
                  width="24"
                  height={mhHeight}
                  rx="3"
                  fill={fill}
                />
                <text
                  x={xBase + 12}
                  y={224 - mhHeight}
                  textAnchor="middle"
                  fontSize="10"
                  fontWeight="600"
                  fontFamily="var(--font-outlier)"
                  fill={isHero ? "var(--color-accent-deep)" : "var(--color-ink)"}
                >
                  {item.multiHopPct}%
                </text>

                <rect
                  x={xBase + 27}
                  y={230 - locHeight}
                  width="24"
                  height={locHeight}
                  rx="3"
                  fill="var(--color-paper-2)"
                  stroke="var(--color-rule-2)"
                  strokeWidth="1"
                />
                <text
                  x={xBase + 39}
                  y={224 - locHeight}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontFamily="var(--font-outlier)"
                  fill="var(--color-ink-2)"
                >
                  {item.localityPct}%
                </text>

                <text
                  x={xBase + 25}
                  y="250"
                  textAnchor="middle"
                  fontSize="10"
                  fill="var(--color-ink)"
                >
                  {item.shortLabel.replace(" (T4)", "")}
                </text>
              </g>
            );
          })}
        </svg>
      </figure>

      {/* Chart 2: Decode latency and prompt tokens */}
      <figure className="cut p-6">
        <figcaption className="font-display text-base font-medium text-ink">
          Reply latency (ms) and prompt size
        </figcaption>
        <p className="mt-1.5 mb-6 text-sm text-ink-2">
          Prompt length stays fixed at 18.7 tokens, giving a 6.7x speedup over RAG-50 (1,987.8 ms, 668.7 tokens).
        </p>

        <div className="space-y-4">
          {LATENCY_ITEMS.map((row, idx) => {
            const pct = Math.max(5, (row.ms / 2050) * 100);
            return (
              <div key={row.label}>
                <div className="mb-1.5 flex items-baseline justify-between gap-2 text-sm">
                  <span className={row.primary ? "font-medium text-ink" : "text-ink-2"}>
                    {row.label}
                  </span>
                  <span
                    className={`font-mono text-xs tabular-nums ${
                      row.primary ? "font-medium text-accent-deep" : "text-ink-2"
                    }`}
                  >
                    {row.ms.toFixed(1)} ms ({row.tokens.toFixed(1)} tok)
                  </span>
                </div>
                <div className="h-3 w-full overflow-hidden rounded bg-paper-2">
                  <div
                    style={{ width: `${pct}%` }}
                    className={`h-full rounded ${
                      row.primary ? "bg-accent" : idx === 4 ? "bg-ink" : "bg-rule-2"
                    }`}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </figure>

      {/* Chart 3: Closed-form write time vs accuracy */}
      <figure className="cut p-6">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <figcaption className="font-display text-base font-medium text-ink">
            Write time vs. accuracy trade-off
          </figcaption>
          <span className="font-mono text-xs font-medium text-accent-deep tabular-nums">
            {hoveredPoint !== null
              ? `${SPEED_ACCURACY_CURVE[hoveredPoint].label}: ${SPEED_ACCURACY_CURVE[hoveredPoint].writeSec}s (${SPEED_ACCURACY_CURVE[hoveredPoint].speedupVs48})`
              : "CF + 8 steps: 88.0% 2-hop"}
          </span>
        </div>
        <p className="mt-1.5 mb-5 text-sm text-ink-2">
          Solid black: 2-hop accuracy (%). Dashed graphite: direct recall (%).
        </p>

        <svg
          viewBox="0 0 560 250"
          role="img"
          aria-label="Closed-form initialization speed-accuracy curve across 0, 4, 8, and 48 optimization steps"
          className="h-auto w-full"
        >
          {[0, 25, 50, 75, 100].map((v) => {
            const y = 205 - v * 1.75;
            return (
              <g key={v}>
                <line
                  x1="44"
                  y1={y}
                  x2="540"
                  y2={y}
                  stroke="var(--color-rule)"
                  strokeWidth="1"
                />
                <text
                  x="36"
                  y={y + 4}
                  textAnchor="end"
                  fontSize="10"
                  fontFamily="var(--font-outlier)"
                  fill="var(--color-muted)"
                >
                  {v}%
                </text>
              </g>
            );
          })}

          <polyline
            fill="none"
            stroke="var(--color-accent)"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={SPEED_ACCURACY_CURVE.map(
              (pt, idx) => `${95 + idx * 135},${205 - pt.multiHopPct * 1.75}`
            ).join(" ")}
          />

          <polyline
            fill="none"
            stroke="var(--color-ink)"
            strokeWidth="1.5"
            strokeDasharray="5 4"
            points={SPEED_ACCURACY_CURVE.map(
              (pt, idx) => `${95 + idx * 135},${205 - pt.directPct * 1.75}`
            ).join(" ")}
          />

          {SPEED_ACCURACY_CURVE.map((pt, idx) => {
            const cx = 95 + idx * 135;
            const cyMh = 205 - pt.multiHopPct * 1.75;
            const cyDir = 205 - pt.directPct * 1.75;
            const active = hoveredPoint === idx;
            return (
              <g
                key={pt.label}
                onMouseEnter={() => setHoveredPoint(idx)}
                onMouseLeave={() => setHoveredPoint(null)}
                className="cursor-pointer"
              >
                <circle
                  cx={cx}
                  cy={cyMh}
                  r={active ? 6.5 : 5}
                  fill="var(--color-accent)"
                  stroke="var(--color-paper)"
                  strokeWidth="2"
                />
                <text
                  x={cx}
                  y={cyMh - 11}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontWeight="600"
                  fontFamily="var(--font-outlier)"
                  fill="var(--color-accent-deep)"
                >
                  {pt.multiHopPct}%
                </text>

                <circle
                  cx={cx}
                  cy={cyDir}
                  r="4"
                  fill="var(--color-paper)"
                  stroke="var(--color-ink)"
                  strokeWidth="1.8"
                />
                <text
                  x={cx}
                  y={cyDir + 16}
                  textAnchor="middle"
                  fontSize="10"
                  fontFamily="var(--font-outlier)"
                  fill="var(--color-ink-2)"
                >
                  {pt.directPct}%
                </text>

                <text
                  x={cx}
                  y="226"
                  textAnchor="middle"
                  fontSize="10.5"
                  fontWeight="500"
                  fill="var(--color-ink)"
                >
                  {pt.label}
                </text>
                <text
                  x={cx}
                  y="241"
                  textAnchor="middle"
                  fontSize="9.5"
                  fontFamily="var(--font-outlier)"
                  fill="var(--color-muted)"
                >
                  {pt.writeSec.toFixed(2)}s ({pt.speedupVs48})
                </text>
              </g>
            );
          })}
        </svg>
      </figure>

      {/* Chart 4: Position-0 attention-sink diagnosis */}
      <figure className="cut p-6">
        <figcaption className="font-display text-base font-medium text-ink">
          Position-0 attention-sink norm (log scale)
        </figcaption>
        <p className="mt-1.5 mb-6 text-sm text-ink-2">
          Layer 12/36 residual norm in Qwen2.5-3B. Neutral context templates at pos &gt; 0 remove the ~65x sink spike.
        </p>

        <div className="space-y-5">
          {POS0_SINK_DATA.map((row, idx) => {
            const logWidth = (Math.log10(row.norm) / Math.log10(4500)) * 100;
            return (
              <div key={row.label}>
                <div className="mb-1.5 flex items-baseline justify-between gap-2 text-sm">
                  <span className="font-medium text-ink">{row.label}</span>
                  <span
                    className={`font-mono text-xs tabular-nums ${
                      idx === 2 ? "font-medium text-accent-deep" : "text-ink"
                    }`}
                  >
                    {row.rangeText}
                  </span>
                </div>
                <div className="h-3 w-full overflow-hidden rounded bg-paper-2">
                  <div
                    style={{ width: `${Math.min(100, logWidth)}%` }}
                    className={`h-full rounded ${
                      idx === 2 ? "bg-accent" : row.isOutlier ? "bg-ink" : "bg-rule-2"
                    }`}
                  />
                </div>
                <p className="mt-1 text-xs text-muted">{row.note}</p>
              </div>
            );
          })}
        </div>
      </figure>
    </div>
  );
}
