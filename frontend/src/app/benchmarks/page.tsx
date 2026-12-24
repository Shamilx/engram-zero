"use client";

import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { CheckCircle2, Gauge, ShieldCheck, Trash2 } from "lucide-react";
import { SiteNav } from "@/components/SiteNav";
import { SiteFooter } from "@/components/SiteFooter";
import { BenchmarkCharts } from "@/components/BenchmarkCharts";
import { PrintCode } from "@/components/PrintCode";
import { AppleReveal, ScrollScaleStage } from "@/components/AppleReveal";
import {
  EXP6_LIFECYCLE_SCORECARD,
  MQUAKE_BENCHMARKS,
  MethodBenchmarkRow,
} from "@/lib/benchmark-data";
import { api, StressReportResponse } from "@/lib/api";

type FilterCategory = "all" | "engram" | "rag" | "lora" | "base";
type SortField = "multiHopPct" | "directPct" | "localityPct" | "decodeMs";
type ProofId = "accuracy" | "speed" | "erase" | "stability";

const HERO_PROOFS: {
  id: ProofId;
  tab: string;
  figure: string;
  unit: string;
  headline: string;
  summary: string;
  icon: typeof CheckCircle2;
  duel: { label: string; value: string; pct: number; winner?: boolean }[];
}[] = [
  {
    id: "accuracy",
    tab: "Multi-step accuracy",
    figure: "88.0",
    unit: "%",
    headline: "Zero-shot multi-hop composition on new facts",
    summary:
      "Combining a newly written fact with frozen world knowledge yields 88.0% 2-hop accuracy vs. 64.0% for Oracle RAG-1 and 24.0% for RAG-50.",
    icon: CheckCircle2,
    duel: [
      { label: "Engram Zero (8-step)", value: "88.0%", pct: 88, winner: true },
      { label: "Prompt RAG (1 fact)", value: "64.0%", pct: 64 },
      { label: "Prompt RAG (50 facts)", value: "24.0%", pct: 24 },
      { label: "Online LoRA", value: "14.0%", pct: 14 },
    ],
  },
  {
    id: "speed",
    tab: "Answer speed",
    figure: "6.7",
    unit: "x faster",
    headline: "Constant 294.5 ms decode with zero prompt overhead",
    summary:
      "Appending 50 facts to every request expands prompts to 668.7 tokens and slows decode to 1,987.8 ms. Engram Zero holds prompt length flat at 18.7 tokens.",
    icon: Gauge,
    duel: [
      { label: "Engram Zero", value: "294.5 ms · 18.7 tok", pct: 15, winner: true },
      { label: "Prompt RAG (1 fact)", value: "431.3 ms · 33.6 tok", pct: 22 },
      { label: "Online LoRA", value: "912.7 ms · 18.7 tok", pct: 46 },
      { label: "Prompt RAG (50 facts)", value: "1,987.8 ms · 668.7 tok", pct: 100 },
    ],
  },
  {
    id: "erase",
    tab: "Instant deletion",
    figure: "0.086",
    unit: "ms",
    headline: "Wipe a record permanently without retraining",
    summary:
      "Overwriting the stored vault entry to zero removes the fact in under a tenth of a millisecond with zero leftover answers and 100% retention of unrelated facts.",
    icon: Trash2,
    duel: [
      { label: "Deletion time (measured)", value: "0.0861 ms", pct: 12, winner: true },
      { label: "Leftover answers after delete", value: "0.0% (0 / 3)", pct: 4, winner: true },
      { label: "Unaffected facts kept", value: "100.0% (5 / 5)", pct: 100, winner: true },
      { label: "In-place update accuracy", value: "100.0% (3 / 3)", pct: 100, winner: true },
    ],
  },
  {
    id: "stability",
    tab: "Zero forgetting",
    figure: "100",
    unit: "%",
    headline: "Zero parametric forgetting on frozen weights",
    summary:
      "Base weights stay frozen (requires_grad=False). Online LoRA drops to 25% locality on control checks; Engram Zero holds 100%.",
    icon: ShieldCheck,
    duel: [
      { label: "Engram Zero", value: "100.0% kept", pct: 100, winner: true },
      { label: "Prompt RAG (1 fact)", value: "100.0% kept", pct: 100 },
      { label: "Prompt RAG (50 facts)", value: "65.0% kept", pct: 65 },
      { label: "Online LoRA", value: "25.0% kept", pct: 25 },
    ],
  },
];

const T4_REFERENCE_STRESS = {
  model_id: "Qwen/Qwen2.5-3B",
  num_buckets: 4096,
  mode: "instant",
  avg_write_ms: 693.89,
  avg_delete_ms: 0.1786,
  milestones: [
    { facts_written: 10, sparse_disk_mb: 0.245, decode_latency_ms: 557.67, prompt_tokens: 10 },
    { facts_written: 50, sparse_disk_mb: 1.215, decode_latency_ms: 445.31, prompt_tokens: 10 },
    { facts_written: 100, sparse_disk_mb: 2.4248, decode_latency_ms: 443.63, prompt_tokens: 10 },
    { facts_written: 200, sparse_disk_mb: 4.8369, decode_latency_ms: 447.92, prompt_tokens: 10 },
  ],
};

export default function BenchmarksPage() {
  const [activeProof, setActiveProof] = useState<ProofId>("accuracy");
  const [filter, setFilter] = useState<FilterCategory>("all");
  const [sortBy, setSortBy] = useState<SortField>("multiHopPct");
  const [stress, setStress] = useState<StressReportResponse | null>(null);
  const [stressOffline, setStressOffline] = useState(false);

  useEffect(() => {
    let active = true;
    api
      .stressReport()
      .then((res) => {
        if (active) setStress(res);
      })
      .catch(() => {
        if (active) setStressOffline(true);
      });
    return () => {
      active = false;
    };
  }, []);

  const currentProof = HERO_PROOFS.find((p) => p.id === activeProof) ?? HERO_PROOFS[0];
  const ProofIcon = currentProof.icon;

  const rows: MethodBenchmarkRow[] = MQUAKE_BENCHMARKS.filter(
    (r) => filter === "all" || r.category === filter
  ).sort((a, b) => {
    if (sortBy === "decodeMs") return a.decodeMs - b.decodeMs;
    return b[sortBy] - a[sortBy];
  });

  return (
    <div className="min-h-screen bg-paper-2 text-ink">
      <div className="progress-spine" aria-hidden="true" />
      <SiteNav />

      <main className="mx-auto max-w-[1280px] px-4 pt-14 pb-16 sm:px-6 lg:px-8">
        {/* 1. CENTERED CINEMATIC APPLE HERO */}
        <header className="mx-auto max-w-[820px] text-center">
          <h1 className="text-[clamp(2.8rem,6.2vw,5.25rem)] font-semibold leading-[0.97] tracking-[-0.048em] text-ink">
            Benchmarks.{" "}
            <span className="text-muted">Measured on frozen weights.</span>
          </h1>
          <p className="mx-auto mt-5 max-w-[54ch] text-base leading-relaxed text-ink-2 sm:text-[18px]">
            Reproducible runs on MQuAKE-CF-3k (N = 50 + 20 locality controls, Qwen2.5-3B, T4 GPU) plus live local write and deletion telemetry.
          </p>
        </header>

        {/* 2. SCROLL-SCALED INTERACTIVE OBSIDIAN PROOF STAGE */}
        <ScrollScaleStage className="mt-12">
          <section
            aria-label="Interactive benchmark proof stage"
            className="overflow-hidden rounded-[32px] bg-[#0B0C0F] text-paper shadow-[0_32px_90px_-24px_rgba(11,12,15,0.36)]"
          >
            {/* Top Spring Pill Switcher */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-paper/10 px-6 py-4 sm:px-8">
              <div
                role="tablist"
                aria-label="Benchmark proof highlights"
                className="inline-flex flex-wrap items-center gap-1 rounded-full bg-paper/8 p-1"
              >
                {HERO_PROOFS.map((p) => {
                  const active = p.id === activeProof;
                  return (
                    <button
                      key={p.id}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => setActiveProof(p.id)}
                      className={`relative h-8 whitespace-nowrap rounded-full px-4 text-xs font-medium transition-colors duration-150 ${
                        active ? "text-ink" : "text-paper/70 hover:text-paper"
                      }`}
                    >
                      {active && (
                        <motion.span
                          layoutId="bench-hero-pill"
                          transition={{ type: "spring", stiffness: 440, damping: 32 }}
                          className="absolute inset-0 rounded-full bg-paper"
                        />
                      )}
                      <span className="relative z-10">{p.tab}</span>
                    </button>
                  );
                })}
              </div>

              <span className="font-mono text-xs text-paper/50">
                Qwen2.5-3B · MQuAKE-CF-3k
              </span>
            </div>

            {/* Split Kinetic Stage */}
            <AnimatePresence mode="wait">
              <motion.div
                key={currentProof.id}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -8 }}
                transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
                className="grid grid-cols-1 gap-10 p-7 sm:p-11 lg:grid-cols-12 lg:items-center"
              >
                <div className="lg:col-span-6">
                  <span className="inline-flex h-12 w-12 items-center justify-center rounded-2xl bg-paper/10 text-[#10B981]">
                    <ProofIcon className="h-5 w-5" aria-hidden="true" />
                  </span>

                  <div className="mt-7 flex items-baseline gap-2.5">
                    <span className="text-[clamp(4.2rem,8.5vw,7rem)] font-semibold leading-[0.86] tracking-[-0.055em] text-paper tabular-nums">
                      {currentProof.figure}
                    </span>
                    <span className="text-2xl font-medium text-[#10B981] sm:text-3xl">
                      {currentProof.unit}
                    </span>
                  </div>

                  <h2 className="mt-5 text-xl font-semibold tracking-[-0.025em] text-paper sm:text-2xl">
                    {currentProof.headline}
                  </h2>
                  <p className="mt-2.5 max-w-[46ch] text-sm leading-relaxed text-paper/70">
                    {currentProof.summary}
                  </p>
                </div>

                <div className="space-y-5 rounded-[24px] bg-paper/5 p-6 ring-1 ring-paper/10 lg:col-span-6">
                  {currentProof.duel.map((row, idx) => (
                    <div key={row.label}>
                      <div className="mb-2 flex items-baseline justify-between gap-2 text-xs">
                        <span className={row.winner ? "font-semibold text-paper" : "text-paper/65"}>
                          {row.label}
                        </span>
                        <span
                          className={`font-mono tabular-nums ${
                            row.winner ? "font-semibold text-[#10B981]" : "text-paper/75"
                          }`}
                        >
                          {row.value}
                        </span>
                      </div>
                      <div className="h-2.5 w-full overflow-hidden rounded-full bg-paper/12">
                        <motion.div
                          initial={{ scaleX: 0 }}
                          animate={{ scaleX: 1 }}
                          transition={{
                            duration: 0.45,
                            delay: idx * 0.05,
                            ease: [0.22, 1, 0.36, 1],
                          }}
                          style={{ width: `${row.pct}%`, transformOrigin: "left" }}
                          className={`h-full rounded-full ${
                            row.winner ? "bg-[#10B981]" : "bg-paper/35"
                          }`}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </motion.div>
            </AnimatePresence>
          </section>
        </ScrollScaleStage>

        {/* 3. VISUAL DEEP-DIVE CHARTS */}
        <section className="mt-24">
          <AppleReveal>
            <div className="mb-10 max-w-[58ch]">
              <h2 className="text-[clamp(2rem,4vw,3.3rem)] font-semibold leading-[1.04] tracking-[-0.042em] text-ink">
                Every trade-off,{" "}
                <span className="text-muted">measured in the open.</span>
              </h2>
              <p className="mt-3 text-base leading-relaxed text-ink-2">
                Hover any bar or curve point to inspect exact accuracy, speed, and write-time measurements.
              </p>
            </div>
            <BenchmarkCharts />
          </AppleReveal>
        </section>

        {/* 4. FULL REPRODUCIBILITY TABLE */}
        <AppleReveal className="mt-20">
          <div className="rounded-[30px] bg-paper p-6 shadow-[0_16px_50px_-20px_rgba(11,12,15,0.08)] ring-1 ring-ink/6 sm:p-9">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div>
                <h2 className="text-2xl font-semibold tracking-[-0.03em] text-ink sm:text-3xl">
                  Full reproducibility table
                </h2>
                <p className="mt-1.5 text-sm text-ink-2">
                  Filter by method family or sort by accuracy and decode speed.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                <div className="inline-flex items-center gap-1 rounded-full bg-paper-2 p-1">
                  {(["all", "engram", "rag", "lora", "base"] as FilterCategory[]).map((cat) => {
                    const active = filter === cat;
                    return (
                      <button
                        key={cat}
                        type="button"
                        onClick={() => setFilter(cat)}
                        className={`relative h-8 rounded-full px-3.5 text-xs font-medium transition-colors ${
                          active ? "text-paper" : "text-ink-2 hover:text-ink"
                        }`}
                      >
                        {active && (
                          <motion.span
                            layoutId="bench-table-filter"
                            transition={{ type: "spring", stiffness: 450, damping: 34 }}
                            className="absolute inset-0 rounded-full bg-ink"
                          />
                        )}
                        <span className="relative z-10">
                          {cat === "all"
                            ? "All"
                            : cat === "engram"
                            ? "Engram"
                            : cat === "rag"
                            ? "RAG"
                            : cat === "lora"
                            ? "LoRA"
                            : "Base"}
                        </span>
                      </button>
                    );
                  })}
                </div>

                <select
                  aria-label="Sort benchmarks"
                  value={sortBy}
                  onChange={(e) => setSortBy(e.target.value as SortField)}
                  className="h-10 rounded-full border border-ink/10 bg-paper-2 px-4 text-xs font-medium text-ink"
                >
                  <option value="multiHopPct">Sort: 0-shot multi-hop</option>
                  <option value="directPct">Sort: Direct recall</option>
                  <option value="localityPct">Sort: Locality</option>
                  <option value="decodeMs">Sort: Fastest decode</option>
                </select>
              </div>
            </div>

            <div className="mt-6 overflow-x-auto">
              <table className="w-full min-w-[820px] border-collapse text-left text-sm">
                <thead>
                  <tr className="border-b border-rule text-xs text-muted">
                    <th className="py-3 pr-4 font-semibold">Method</th>
                    <th className="px-3 py-3 font-semibold">Hardware</th>
                    <th className="px-3 py-3 text-right font-semibold">Direct</th>
                    <th className="px-3 py-3 font-semibold">0-shot multi-hop</th>
                    <th className="px-3 py-3 text-right font-semibold">Locality</th>
                    <th className="px-3 py-3 text-right font-semibold">Tokens</th>
                    <th className="px-3 py-3 text-right font-semibold">Decode</th>
                    <th className="py-3 pl-3 text-right font-semibold">Write / fact</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-rule text-xs tabular-nums sm:text-sm">
                  {rows.map((r) => (
                    <tr
                      key={r.id}
                      className={`transition-colors ${
                        r.highlight
                          ? "bg-signal-soft/75 font-semibold"
                          : "hover:bg-paper-2/70"
                      }`}
                    >
                      <td className="py-4 pr-4 font-medium text-ink">{r.method}</td>
                      <td className="px-3 py-4 text-ink-2">{r.hardware}</td>
                      <td className="px-3 py-4 text-right font-mono">{r.directPct.toFixed(1)}%</td>
                      <td className="px-3 py-4">
                        <div className="flex items-center gap-3">
                          <div className="h-2 w-24 shrink-0 overflow-hidden rounded-full bg-paper-3">
                            <div
                              className={`h-full rounded-full ${
                                r.highlight
                                  ? "bg-signal"
                                  : r.category === "engram"
                                  ? "bg-ink"
                                  : "bg-muted/60"
                              }`}
                              style={{ width: `${r.multiHopPct}%` }}
                            />
                          </div>
                          <span
                            className={`font-mono ${
                              r.highlight ? "font-semibold text-signal" : "text-ink"
                            }`}
                          >
                            {r.multiHopPct.toFixed(1)}%
                          </span>
                        </div>
                      </td>
                      <td className="px-3 py-4 text-right font-mono">{r.localityPct.toFixed(1)}%</td>
                      <td className="px-3 py-4 text-right font-mono">{r.promptTokens.toFixed(1)}</td>
                      <td className="px-3 py-4 text-right font-mono">{r.decodeMs.toFixed(1)} ms</td>
                      <td className="py-4 pl-3 text-right font-mono text-ink-2">
                        {r.writeSecPerFact !== null ? `${r.writeSecPerFact.toFixed(2)} s` : "N/A"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </AppleReveal>

        {/* 5. LIFECYCLE SCORECARD + LIVE LOCAL STRESS REPORT */}
        <div className="mt-10 grid grid-cols-1 gap-6 lg:grid-cols-12">
          <AppleReveal className="lg:col-span-6">
            <div className="flex h-full flex-col justify-between rounded-[28px] bg-paper p-7 shadow-[0_14px_40px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6 sm:p-8">
              <div>
                <h2 className="text-2xl font-semibold tracking-[-0.03em] text-ink">
                  Live update &amp; delete scorecard
                </h2>
                <p className="mt-1.5 text-sm text-ink-2">
                  Measured on Qwen/Qwen2.5-3B after overwriting 3 facts in place and deleting 1 key permanently.
                </p>

                <dl className="mt-6 divide-y divide-rule border-t border-rule">
                  {EXP6_LIFECYCLE_SCORECARD.map((row) => (
                    <div
                      key={row.metric}
                      className="flex flex-wrap items-baseline justify-between gap-2 py-4 text-sm"
                    >
                      <div>
                        <dt className="font-medium text-ink">{row.metric}</dt>
                        <p className="mt-0.5 text-xs text-muted">{row.note}</p>
                      </div>
                      <dd className="font-mono text-sm font-semibold text-signal tabular-nums">
                        {row.value}
                      </dd>
                    </div>
                  ))}
                </dl>
              </div>
            </div>
          </AppleReveal>

          <AppleReveal className="lg:col-span-6">
            <div className="flex h-full flex-col justify-between rounded-[28px] bg-[#0B0C0F] p-7 text-paper shadow-[0_24px_60px_-20px_rgba(11,12,15,0.28)] sm:p-8">
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-2xl font-semibold tracking-[-0.03em] text-paper">
                    200-fact scaling stress test
                  </h2>
                  <code className="rounded-full bg-paper/10 px-3 py-1 font-mono text-xs text-paper/75">
                    {stress?.available && stress.report ? "Live local report" : "T4 reference run"}
                  </code>
                </div>

                {(() => {
                  const rep =
                    stress?.available && stress.report ? stress.report : T4_REFERENCE_STRESS;
                  return (
                    <div className="mt-6">
                      <div className="grid grid-cols-2 gap-3">
                        <div className="rounded-2xl bg-paper/8 p-4">
                          <div className="text-xs text-paper/55">Model</div>
                          <div className="mt-1 truncate text-sm font-semibold text-paper">
                            {rep.model_id}
                          </div>
                        </div>
                        <div className="rounded-2xl bg-paper/8 p-4">
                          <div className="text-xs text-paper/55">Avg delete latency</div>
                          <div className="mt-1 text-sm font-semibold text-[#10B981] tabular-nums">
                            {rep.avg_delete_ms.toFixed(4)} ms
                          </div>
                        </div>
                        <div className="rounded-2xl bg-paper/8 p-4">
                          <div className="text-xs text-paper/55">Avg write latency</div>
                          <div className="mt-1 text-sm font-semibold text-paper tabular-nums">
                            {rep.avg_write_ms.toFixed(2)} ms
                          </div>
                        </div>
                        <div className="rounded-2xl bg-paper/8 p-4">
                          <div className="text-xs text-paper/55">Buckets / mode</div>
                          <div className="mt-1 text-sm font-semibold text-paper tabular-nums">
                            {rep.num_buckets} / {rep.mode}
                          </div>
                        </div>
                      </div>

                      <div className="mt-5 overflow-x-auto">
                        <table className="w-full border-collapse text-left text-xs tabular-nums">
                          <thead>
                            <tr className="border-b border-paper/12 text-paper/55">
                              <th className="py-2 pr-2 font-medium">Facts</th>
                              <th className="px-2 py-2 text-right font-medium">Disk MB</th>
                              <th className="px-2 py-2 text-right font-medium">Decode ms</th>
                              <th className="py-2 pl-2 text-right font-medium">Tokens</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-paper/10">
                            {rep.milestones.map((m) => (
                              <tr key={m.facts_written}>
                                <td className="py-2.5 pr-2 font-medium text-paper">
                                  {m.facts_written}
                                </td>
                                <td className="px-2 py-2.5 text-right text-paper/75">
                                  {m.sparse_disk_mb.toFixed(4)}
                                </td>
                                <td className="px-2 py-2.5 text-right text-paper/75">
                                  {m.decode_latency_ms.toFixed(2)}
                                </td>
                                <td className="py-2.5 pl-2 text-right font-semibold text-[#10B981]">
                                  {m.prompt_tokens}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>

                      <div className="mt-5 rounded-2xl border border-paper/12 bg-paper/6 px-4 py-3">
                        <div className="text-[11px] font-medium text-paper/55">
                          {stressOffline || !stress?.available
                            ? "Reproduce on your own hardware"
                            : "CLI command"}
                        </div>
                        <pre className="mt-1.5 whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-paper/85">
                          engram stress --model Qwen/Qwen2.5-3B --facts 200 --buckets 4096 --mode instant
                        </pre>
                      </div>
                    </div>
                  );
                })()}
              </div>
            </div>
          </AppleReveal>
        </div>
      </main>

      <SiteFooter />
    </div>
  );
}
