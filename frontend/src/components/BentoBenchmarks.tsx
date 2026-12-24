"use client";

import { useState } from "react";
import Link from "next/link";
import { AnimatePresence, motion } from "framer-motion";
import { ArrowUpRight, Lock, ShieldCheck, Trash2, Zap } from "lucide-react";

type DimKey = "accuracy" | "speed" | "retention";

const DIMENSIONS: Record<
  DimKey,
  {
    tab: string;
    figure: string;
    caption: string;
    bars: { name: string; pct: number; label: string; primary?: boolean }[];
  }
> = {
  accuracy: {
    tab: "Multi-Step Answers",
    figure: "88.0%",
    caption: "Correct answers when combining a newly saved fact with existing knowledge (Qwen2.5-3B, N = 50).",
    bars: [
      { name: "Engram Zero", pct: 88, label: "88.0%", primary: true },
      { name: "Prompt RAG (1 fact)", pct: 64, label: "64.0%" },
      { name: "Prompt RAG (50 facts)", pct: 24, label: "24.0%" },
      { name: "Online LoRA", pct: 14, label: "14.0%" },
    ],
  },
  speed: {
    tab: "Answer Speed",
    figure: "6.7x",
    caption: "Faster replies than pasting 50 facts into the prompt, with zero added prompt length.",
    bars: [
      { name: "Engram Zero", pct: 15, label: "294.5 ms", primary: true },
      { name: "Prompt RAG (1 fact)", pct: 22, label: "431.3 ms" },
      { name: "Online LoRA", pct: 46, label: "912.7 ms" },
      { name: "Prompt RAG (50 facts)", pct: 100, label: "1,987.8 ms" },
    ],
  },
  retention: {
    tab: "Memory Stability",
    figure: "100%",
    caption: "Untouched pretraining controls remain intact; Online LoRA drops to 25% locality.",
    bars: [
      { name: "Engram Zero", pct: 100, label: "100.0%", primary: true },
      { name: "Prompt RAG (1 fact)", pct: 100, label: "100.0%" },
      { name: "Prompt RAG (50 facts)", pct: 65, label: "65.0%" },
      { name: "Online LoRA", pct: 25, label: "25.0%" },
    ],
  },
};

export function BentoBenchmarks() {
  const [dim, setDim] = useState<DimKey>("accuracy");
  const cur = DIMENSIONS[dim];

  return (
    <section className="mx-auto max-w-[1280px] px-4 py-24 sm:px-6 lg:px-8">
      <div className="mb-12 flex flex-wrap items-end justify-between gap-6">
        <div className="max-w-[54ch]">
          <h2 className="text-[clamp(2.1rem,4vw,3.4rem)] font-semibold leading-[1.04] tracking-[-0.04em] text-ink">
            Measured against RAG{" "}
            <span className="text-muted">and Online LoRA.</span>
          </h2>
          <p className="mt-3 text-base leading-relaxed text-ink-2">
            Measured on frozen Qwen2.5-3B (MQuAKE-CF-3k, N = 50 + 20 locality controls, T4 GPU).
          </p>
        </div>

        <Link
          href="/benchmarks"
          className="inline-flex h-10 items-center gap-1.5 rounded-full border border-ink/12 bg-paper px-5 text-sm font-medium text-ink shadow-[0_4px_14px_-4px_rgba(12,13,16,0.06)] transition-colors hover:bg-paper-2"
        >
          <span>Full benchmark tables</span>
          <ArrowUpRight className="h-4 w-4 text-signal" aria-hidden="true" />
        </Link>
      </div>

      {/* Asymmetric Sculpted Bento Grid (7 + 5, then 5 + 7) */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* BENTO 1 (7 cols, Deep Obsidian): Interactive Kinetic Comparison */}
        <div className="flex flex-col justify-between rounded-[26px] bg-[#0C0D10] p-7 text-paper shadow-[0_24px_60px_-20px_rgba(12,13,16,0.3)] sm:p-9 lg:col-span-7">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div
                role="tablist"
                aria-label="Benchmark dimension"
                className="inline-flex items-center gap-1 rounded-full bg-paper/10 p-1"
              >
                {(Object.keys(DIMENSIONS) as DimKey[]).map((key) => {
                  const active = dim === key;
                  return (
                    <button
                      key={key}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => setDim(key)}
                      className={`relative h-8 whitespace-nowrap rounded-full px-3.5 text-xs font-medium transition-colors ${active ? "text-ink" : "text-paper/70 hover:text-paper"
                        }`}
                    >
                      {active && (
                        <motion.span
                          layoutId="bento-dim-pill"
                          transition={{ type: "spring", stiffness: 450, damping: 34 }}
                          className="absolute inset-0 rounded-full bg-paper"
                        />
                      )}
                      <span className="relative z-10">{DIMENSIONS[key].tab}</span>
                    </button>
                  );
                })}
              </div>
              <span className="font-mono text-xs text-paper/50">Qwen2.5-3B · Live test</span>
            </div>

            <AnimatePresence mode="wait">
              <motion.div
                key={dim}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.18 }}
                className="mt-8"
              >
                <div className="text-[clamp(3.75rem,7vw,5.75rem)] font-semibold leading-[0.9] tracking-[-0.05em] text-paper tabular-nums">
                  {cur.figure}
                </div>
                <p className="mt-3 max-w-[48ch] text-sm leading-relaxed text-paper/70">
                  {cur.caption}
                </p>
              </motion.div>
            </AnimatePresence>
          </div>

          <div className="mt-8 space-y-4 border-t border-paper/12 pt-6">
            {cur.bars.map((b) => (
              <div key={b.name}>
                <div className="mb-1.5 flex items-baseline justify-between gap-2 text-xs">
                  <span className={b.primary ? "font-semibold text-paper" : "text-paper/65"}>
                    {b.name}
                  </span>
                  <span className="font-mono text-paper/85 tabular-nums">{b.label}</span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-paper/12">
                  <motion.div
                    initial={false}
                    animate={{ width: `${b.pct}%` }}
                    transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                    className={`h-full rounded-full ${b.primary ? "bg-[#10B981]" : "bg-paper/35"}`}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* BENTO 2 (5 cols, Warm Stone): Physical Sub-Millisecond Erasure */}
        <div className="flex flex-col justify-between rounded-[26px] border border-ink/6 bg-paper-2 p-7 sm:p-9 lg:col-span-5">
          <div>
            <div className="inline-flex h-11 w-11 items-center justify-center rounded-2xl bg-paper text-signal shadow-[0_6px_20px_-6px_rgba(12,13,16,0.12)]">
              <Trash2 className="h-5 w-5" aria-hidden="true" />
            </div>

            <div className="mt-8 text-[clamp(3rem,5vw,4.25rem)] font-semibold leading-[0.94] tracking-[-0.045em] text-ink tabular-nums">
              0.086 <span className="text-2xl font-medium text-signal">ms</span>
            </div>
            <h3 className="mt-4 text-xl font-semibold tracking-[-0.02em] text-ink">
              Physical deletion without retraining
            </h3>
            <p className="mt-2 text-sm leading-relaxed text-ink-2">
              Fine-tuned weights cannot forget a single customer without a full retrain. Engram Zero zeroes the stored RAM slices directly and logs a verifiable erasure receipt.
            </p>
          </div>

          <div className="mt-8 border-t border-ink/8 pt-5 text-xs text-muted">
            Zero stale bleed on deleted keys · unaffected knowledge stays intact
          </div>
        </div>

        {/* BENTO 3 (5 cols, Pure White Elevated): Zero Prompt Bloat */}
        <div className="flex flex-col justify-between rounded-[26px] border border-ink/8 bg-paper p-7 shadow-[0_14px_40px_-16px_rgba(12,13,16,0.08)] sm:p-9 lg:col-span-5">
          <div>
            <div className="inline-flex h-11 w-11 items-center justify-center rounded-2xl bg-paper-2 text-ink">
              <Zap className="h-5 w-5" aria-hidden="true" />
            </div>
            <h3 className="mt-7 text-2xl font-semibold tracking-[-0.03em] text-ink">
              Constant prompt length
            </h3>
            <p className="mt-2.5 text-sm leading-relaxed text-ink-2">
              Stop slowing down every request by pasting facts into the context window. Facts live in CPU RAM and inject at layer L/3, so decode time stays flat as your vault grows.
            </p>
          </div>

          <div className="mt-7 border-t border-ink/8 pt-5 text-xs text-muted">
            Sparse .engram v2 disk storage · Model Fingerprint Guard
          </div>
        </div>

        {/* BENTO 4 (7 cols, Soft Stone): Architectural Pre-Inference RBAC */}
        <div className="flex flex-col justify-between rounded-[26px] border border-ink/8 bg-paper-2 p-7 sm:p-9 lg:col-span-7">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="inline-flex h-11 w-11 items-center justify-center rounded-2xl bg-ink text-paper">
              <Lock className="h-5 w-5" aria-hidden="true" />
            </div>
            <Link
              href="/security"
              className="inline-flex h-9 items-center gap-1.5 rounded-full bg-paper px-4 text-xs font-medium text-ink shadow-[0_4px_12px_-4px_rgba(12,13,16,0.08)] transition-colors hover:bg-ink hover:text-paper"
            >
              <span>Security architecture</span>
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Link>
          </div>

          <div className="mt-7">
            <h3 className="text-2xl font-semibold tracking-[-0.03em] text-ink sm:text-3xl">
              Every team only sees its own memory
            </h3>
            <p className="mt-2.5 max-w-[56ch] text-sm leading-relaxed text-ink-2">
              System rules like &ldquo;never share secret data&rdquo; break under prompt injection. Engram Zero puts each department in its own vault and locks access by API key before the model runs.
            </p>
          </div>

          <div className="mt-7 grid grid-cols-1 gap-3 sm:grid-cols-3">
            {[
              { title: "Local execution", desc: "Runs on-premise with no external API calls" },
              { title: "Hash-chained audit", desc: "SHA-256 ledger and JSON erasure certificates" },
              { title: "4-bit NF4 support", desc: "Runs 7B–8B Instruct models on 15 GB T4 GPUs" },
            ].map((item) => (
              <div key={item.title} className="rounded-2xl bg-paper p-4">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-ink">
                  <ShieldCheck className="h-3.5 w-3.5 text-signal" aria-hidden="true" />
                  <span>{item.title}</span>
                </div>
                <p className="mt-1 text-xs leading-relaxed text-ink-2">{item.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
