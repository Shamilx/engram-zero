"use client";

import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Cpu, Lock, Trash2 } from "lucide-react";

interface ChapterItem {
  id: string;
  num: string;
  title: string;
  subtitle: string;
  body: string;
  stageTag: string;
  headline: string;
  codeSnippet: string;
  points: { k: string; v: string }[];
  icon: typeof Cpu;
}

const CHAPTERS: ChapterItem[] = [
  {
    id: "write",
    num: "01",
    title: "Write facts to RAM.",
    subtitle: "Base weights stay frozen; no fine-tuning pass.",
    body: "Encode new entity attributes into a float32 hash table attached at layer L/3. The model answers multi-step questions about the new fact while keeping existing knowledge intact.",
    stageTag: "Write path",
    headline: "engine.write() -> CPU RAM",
    codeSnippet: 'engine.write("exec_mergers", "ProjectValkyrie", "country", "France")',
    points: [
      { k: "Base model weights", v: "Frozen (requires_grad=False)" },
      { k: "Storage precision", v: "float32 slices in CPU RAM" },
      { k: "Disk archive", v: "Sparse .engram v2 (non-zero only)" },
    ],
    icon: Cpu,
  },
  {
    id: "isolate",
    num: "02",
    title: "Isolate vaults by role.",
    subtitle: "Separate hash tables per clearance tier.",
    body: "Keep public operations and restricted records in separate RAM tables. API keys resolve authorized vaults before the forward pass, so restricted facts are never mounted for unauthorized users.",
    stageTag: "Pre-inference RBAC",
    headline: "Role-scoped forward hook",
    codeSnippet: 'engine.query("The capital of ProjectValkyrie\'s country is", role="employee")',
    points: [
      { k: "Access boundary", v: "Resolved before model forward pass" },
      { k: "Unauthorized sessions", v: "Restricted vaults stay unmounted" },
      { k: "Concurrency", v: "Isolated per request via contextvars" },
    ],
    icon: Lock,
  },
  {
    id: "erase",
    num: "03",
    title: "Zero slices on delete.",
    subtitle: "Physical deletion without retraining.",
    body: "Overwrite a key's float32 slices to zero in CPU RAM and append a zero-PII SHA-256 deletion record to the audit chain.",
    stageTag: "Physical unlearning",
    headline: "engine.delete() -> zero_key()",
    codeSnippet: 'engine.delete("exec_mergers", "ProjectValkyrie", "country", role="admin")',
    points: [
      { k: "Memory operation", v: "Direct slice zeroing in RAM" },
      { k: "Disk cleanup", v: "Atomic archive rewrite" },
      { k: "Audit artifact", v: "Zero-PII JSON erasure certificate" },
    ],
    icon: Trash2,
  },
];

export function EngramStoryChapter() {
  const [activeIdx, setActiveIdx] = useState<number>(0);
  const current = CHAPTERS[activeIdx];
  const Icon = current.icon;

  return (
    <section className="mx-auto max-w-[1280px] px-4 py-24 sm:px-6 lg:px-8">
      <div className="mb-14 max-w-[60ch]">
        <h2 className="text-[clamp(2.2rem,4.4vw,3.75rem)] font-semibold leading-[1.03] tracking-[-0.042em] text-ink">
          One frozen backbone.{" "}
          <span className="text-muted">Isolated, mutable memory.</span>
        </h2>
      </div>

      <div className="grid grid-cols-1 items-start gap-8 lg:grid-cols-12 lg:gap-10">
        {/* LEFT: 3 Focus-Guiding Interactive Chapters */}
        <div className="space-y-3 lg:col-span-5">
          {CHAPTERS.map((item, idx) => {
            const active = activeIdx === idx;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveIdx(idx)}
                className={`w-full rounded-[24px] p-6 text-left transition-colors duration-200 sm:p-7 ${active
                  ? "bg-paper shadow-[0_18px_44px_-16px_rgba(11,12,15,0.12)] ring-1 ring-ink/8"
                  : "bg-transparent hover:bg-paper/65"
                  }`}
              >
                <div className="flex items-center gap-3">
                  <span
                    className={`font-mono text-xs font-semibold tabular-nums ${active ? "text-signal" : "text-muted"
                      }`}
                  >
                    {item.num}
                  </span>
                  <span
                    className={`text-lg font-semibold tracking-[-0.02em] ${active ? "text-ink" : "text-ink-2"
                      }`}
                  >
                    {item.title}
                  </span>
                </div>

                <p
                  className={`mt-2 pl-7 text-sm leading-relaxed ${active ? "text-ink-2" : "text-muted"
                    }`}
                >
                  {item.subtitle}
                </p>

                {active && (
                  <motion.p
                    initial={{ opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.25 }}
                    className="mt-3 pl-7 text-sm leading-relaxed text-ink-2"
                  >
                    {item.body}
                  </motion.p>
                )}
              </button>
            );
          })}
        </div>

        {/* RIGHT: Sticky High-Contrast Apple Spotlight Stage */}
        <div className="lg:sticky lg:top-[100px] lg:col-span-7">
          <div className="overflow-hidden rounded-[28px] bg-[#0B0C0F] p-8 text-paper shadow-[0_32px_80px_-24px_rgba(11,12,15,0.34)] sm:p-11">
            <AnimatePresence mode="wait">
              <motion.div
                key={current.id}
                initial={{ opacity: 0, y: 14 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                transition={{ duration: 0.26, ease: [0.22, 1, 0.36, 1] }}
              >
                <div className="flex items-center justify-between gap-4">
                  <span className="inline-flex h-12 w-12 items-center justify-center rounded-2xl bg-paper/10 text-[#10B981]">
                    <Icon className="h-5 w-5" aria-hidden="true" />
                  </span>
                  <span className="rounded-full bg-paper/10 px-3.5 py-1 text-xs font-medium text-paper/75">
                    {current.stageTag}
                  </span>
                </div>

                <h3 className="mt-8 text-2xl font-semibold tracking-[-0.03em] text-paper sm:text-3xl">
                  {current.headline}
                </h3>

                <pre className="mt-4 overflow-x-auto rounded-2xl border border-paper/10 bg-paper/6 px-4 py-3.5 font-mono text-xs leading-relaxed text-[#34D399]">
                  {current.codeSnippet}
                </pre>

                <dl className="mt-8 divide-y divide-paper/10 border-t border-paper/12">
                  {current.points.map((row) => (
                    <div
                      key={row.k}
                      className="flex flex-wrap items-baseline justify-between gap-3 py-4 text-sm"
                    >
                      <dt className="text-paper/60">{row.k}</dt>
                      <dd className="font-medium text-paper">{row.v}</dd>
                    </div>
                  ))}
                </dl>
              </motion.div>
            </AnimatePresence>
          </div>
        </div>
      </div>
    </section>
  );
}
