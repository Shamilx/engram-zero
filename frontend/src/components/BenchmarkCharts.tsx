"use client";

import { useState } from "react";
import { motion } from "framer-motion";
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
  { label: "Engram CF+8-st", ms: 294.5, tokens: 18.7, primary: true },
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
      {/* Chart 1 */}
      <figure className="rounded-[26px] bg-paper p-7 shadow-[0_12px_36px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <figcaption className="text-base font-semibold text-ink">
            Multi-step accuracy vs. memory stability (%)
          </figcaption>
          <span className="rounded-full bg-paper-2 px-3 py-1 font-mono text-xs text-ink-2 tabular-nums">
            {activeBarObj
              ? `${activeBarObj.shortLabel}: ${activeBarObj.multiHopPct}% MH, ${activeBarObj.localityPct}% Loc`
              : "Hover bars to inspect"}
          </span>
        </div>
        <p className="mt-1.5 mb-5 text-xs text-ink-2">
          MQuAKE-CF-3k (N = 50 + 20 locality, frozen Qwen2.5-3B, Colab T4). Emerald highlights Engram CF+8.
        </p>

        <svg
          viewBox="0 0 560 280"
          role="img"
          aria-label="Bar chart comparing zero-shot multi-hop accuracy and locality retention across Engram, RAG, and Online LoRA"
          className="h-auto w-full"
        >
          {[0, 25, 50, 75, 100].map((tick) => {
            const y = 230 - tick * 1.9;
            return (
              <g key={tick}>
                <line x1="44" y1={y} x2="545" y2={y} stroke="#ECECEF" strokeWidth="1" />
                <text
                  x="36"
                  y={y + 4}
                  textAnchor="end"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                  fill="#6E6E73"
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
            const fill = isHero ? "#059669" : item.category === "engram" ? "#0B0C0F" : "#9CA3AF";
            const dimmed = hoveredBar !== null && hoveredBar !== item.id;

            return (
              <g
                key={item.id}
                onMouseEnter={() => setHoveredBar(item.id)}
                onMouseLeave={() => setHoveredBar(null)}
                style={{ opacity: dimmed ? 0.35 : 1, transition: "opacity 180ms ease" }}
                className="cursor-pointer"
              >
                <motion.rect
                  x={xBase}
                  width="24"
                  rx="6"
                  fill={fill}
                  initial={{ y: 230, height: 0 }}
                  whileInView={{ y: 230 - mhHeight, height: mhHeight }}
                  viewport={{ once: true }}
                  transition={{ duration: 0.45, delay: idx * 0.05, ease: [0.22, 1, 0.36, 1] }}
                />
                <text
                  x={xBase + 12}
                  y={224 - mhHeight}
                  textAnchor="middle"
                  fontSize="10"
                  fontWeight="600"
                  fontFamily="var(--font-mono)"
                  fill={isHero ? "#059669" : "#0B0C0F"}
                >
                  {item.multiHopPct}%
                </text>

                <motion.rect
                  x={xBase + 27}
                  width="24"
                  rx="6"
                  fill="#F5F5F7"
                  stroke="#D1D5DB"
                  strokeWidth="1"
                  initial={{ y: 230, height: 0 }}
                  whileInView={{ y: 230 - locHeight, height: locHeight }}
                  viewport={{ once: true }}
                  transition={{ duration: 0.45, delay: idx * 0.05 + 0.07, ease: [0.22, 1, 0.36, 1] }}
                />
                <text
                  x={xBase + 39}
                  y={224 - locHeight}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill="#515158"
                >
                  {item.localityPct}%
                </text>

                <text x={xBase + 25} y="250" textAnchor="middle" fontSize="10" fill="#0B0C0F">
                  {item.shortLabel.replace(" (T4)", "")}
                </text>
              </g>
            );
          })}
        </svg>
      </figure>

      {/* Chart 2 */}
      <figure className="rounded-[26px] bg-paper p-7 shadow-[0_12px_36px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
        <figcaption className="text-base font-semibold text-ink">
          Reply speed (ms) and prompt size
        </figcaption>
        <p className="mt-1.5 mb-6 text-xs text-ink-2">
          Constant 18.7 prompt tokens deliver a 6.7x decode speedup over RAG-50 (1,987.8 ms, 668.7 tokens).
        </p>

        <div className="space-y-4">
          {LATENCY_ITEMS.map((row, idx) => {
            const pct = Math.max(5, (row.ms / 2050) * 100);
            return (
              <div key={row.label}>
                <div className="mb-1.5 flex items-baseline justify-between gap-2 text-sm">
                  <span className={row.primary ? "font-semibold text-ink" : "text-ink-2"}>
                    {row.label}
                  </span>
                  <span
                    className={`font-mono text-xs tabular-nums ${row.primary ? "font-semibold text-signal" : "text-ink-2"
                      }`}
                  >
                    {row.ms.toFixed(1)} ms ({row.tokens.toFixed(1)} tok)
                  </span>
                </div>
                <div className="h-3 w-full overflow-hidden rounded-full bg-paper-2">
                  <motion.div
                    initial={{ scaleX: 0 }}
                    whileInView={{ scaleX: 1 }}
                    viewport={{ once: true }}
                    transition={{ duration: 0.5, delay: idx * 0.06, ease: [0.22, 1, 0.36, 1] }}
                    style={{ width: `${pct}%`, transformOrigin: "left" }}
                    className={`h-full rounded-full ${row.primary ? "bg-signal" : idx === 4 ? "bg-ink" : "bg-muted/45"
                      }`}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </figure>

      {/* Chart 3 */}
      <figure className="rounded-[26px] bg-paper p-7 shadow-[0_12px_36px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <figcaption className="text-base font-semibold text-ink">
            Write time vs. accuracy trade-off
          </figcaption>
          <span className="rounded-full bg-signal-soft px-3 py-1 font-mono text-xs font-medium text-signal tabular-nums">
            {hoveredPoint !== null
              ? `${SPEED_ACCURACY_CURVE[hoveredPoint].label}: ${SPEED_ACCURACY_CURVE[hoveredPoint].writeSec}s (${SPEED_ACCURACY_CURVE[hoveredPoint].speedupVs48})`
              : "CF + 8 steps: 88.0% MH"}
          </span>
        </div>
        <p className="mt-1.5 mb-5 text-xs text-ink-2">
          Solid Emerald: 0-shot multi-hop (%). Dashed Ink: direct recall (%).
        </p>

        <svg
          viewBox="0 0 560 250"
          role="img"
          aria-label="Closed-Form initialization speed-accuracy curve across 0, 4, 8, and 48 optimization steps"
          className="h-auto w-full"
        >
          {[0, 25, 50, 75, 100].map((v) => {
            const y = 205 - v * 1.75;
            return (
              <g key={v}>
                <line x1="44" y1={y} x2="540" y2={y} stroke="#ECECEF" strokeWidth="1" />
                <text
                  x="36"
                  y={y + 4}
                  textAnchor="end"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                  fill="#6E6E73"
                >
                  {v}%
                </text>
              </g>
            );
          })}

          <polyline
            fill="none"
            stroke="#059669"
            strokeWidth="2.6"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={SPEED_ACCURACY_CURVE.map(
              (pt, idx) => `${95 + idx * 135},${205 - pt.multiHopPct * 1.75}`
            ).join(" ")}
          />

          <polyline
            fill="none"
            stroke="#0B0C0F"
            strokeWidth="1.6"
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
                  fill="#059669"
                  stroke="#FFFFFF"
                  strokeWidth="2"
                />
                <text
                  x={cx}
                  y={cyMh - 11}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontWeight="600"
                  fontFamily="var(--font-mono)"
                  fill="#059669"
                >
                  {pt.multiHopPct}%
                </text>

                <circle
                  cx={cx}
                  cy={cyDir}
                  r="4"
                  fill="#FFFFFF"
                  stroke="#0B0C0F"
                  strokeWidth="1.8"
                />
                <text
                  x={cx}
                  y={cyDir + 16}
                  textAnchor="middle"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                  fill="#515158"
                >
                  {pt.directPct}%
                </text>

                <text x={cx} y="226" textAnchor="middle" fontSize="10.5" fontWeight="500" fill="#0B0C0F">
                  {pt.label}
                </text>
                <text
                  x={cx}
                  y="241"
                  textAnchor="middle"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill="#6E6E73"
                >
                  {pt.writeSec.toFixed(2)}s ({pt.speedupVs48})
                </text>
              </g>
            );
          })}
        </svg>
      </figure>

      {/* Chart 4 */}
      <figure className="rounded-[26px] bg-paper p-7 shadow-[0_12px_36px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
        <figcaption className="text-base font-semibold text-ink">
          Position-0 attention-sink diagnosis (log scale)
        </figcaption>
        <p className="mt-1.5 mb-6 text-xs text-ink-2">
          Layer 12/36 residual norm in Qwen2.5-3B. Neutral context templates at pos &gt; 0 eliminate the ~65x sink spike.
        </p>

        <div className="space-y-5">
          {POS0_SINK_DATA.map((row, idx) => {
            const logWidth = (Math.log10(row.norm) / Math.log10(4500)) * 100;
            return (
              <div key={row.label}>
                <div className="mb-1.5 flex items-baseline justify-between gap-2 text-sm">
                  <span className="font-medium text-ink">{row.label}</span>
                  <span
                    className={`font-mono text-xs tabular-nums ${idx === 2 ? "font-semibold text-signal" : "text-ink"
                      }`}
                  >
                    {row.rangeText}
                  </span>
                </div>
                <div className="h-3 w-full overflow-hidden rounded-full bg-paper-2">
                  <motion.div
                    initial={{ scaleX: 0 }}
                    whileInView={{ scaleX: 1 }}
                    viewport={{ once: true }}
                    transition={{ duration: 0.5, delay: idx * 0.08, ease: [0.22, 1, 0.36, 1] }}
                    style={{ width: `${Math.min(100, logWidth)}%`, transformOrigin: "left" }}
                    className={`h-full rounded-full ${idx === 2 ? "bg-signal" : row.isOutlier ? "bg-ink" : "bg-muted/55"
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
