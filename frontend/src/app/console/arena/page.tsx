"use client";

import { useState } from "react";
import { motion } from "framer-motion";
import { Scale } from "lucide-react";
import { api, ArenaResponse, Role } from "@/lib/api";
import { useConsole } from "@/components/ConsoleContext";

const ARENA_PRESETS = [
  "The capital of ProjectValkyrie's country is",
  "What language is used for ProjectValkyrie?",
  "The capital of MeridianHQ's country is",
];

export default function ArenaPage() {
  const { online, role, setRole, setStatusBanner } = useConsole();
  const [prompt, setPrompt] = useState<string>(ARENA_PRESETS[0]);
  const [result, setResult] = useState<ArenaResponse | null>(null);
  const [running, setRunning] = useState<boolean>(false);

  const runCompare = async (text: string) => {
    if (!text.trim() || !online) return;
    setRunning(true);
    setStatusBanner(null);
    try {
      const res = await api.arenaCompare(role, text.trim());
      setResult(res);
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Arena comparison failed.");
    } finally {
      setRunning(false);
    }
  };

  const maxLatency = result
    ? Math.max(result.engram.latency_ms, result.rag.latency_ms, 1)
    : 1;
  const maxTokens = result
    ? Math.max(result.engram.prompt_tokens, result.rag.prompt_tokens, 1)
    : 1;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-[-0.03em] text-ink">
            Live Arena: Engram Zero vs. In-Context RAG
          </h1>
          <p className="mt-1 text-sm text-ink-2">
            Executes both paths sequentially on the exact same loaded local frozen model. Zero simulated timers.
          </p>
        </div>

        <div className="inline-flex items-center gap-1 rounded-full bg-paper p-1 ring-1 ring-ink/6">
          {(["employee", "executive", "admin"] as Role[]).map((r) => {
            const active = role === r;
            return (
              <button
                key={r}
                type="button"
                onClick={() => setRole(r)}
                className={`relative h-8 rounded-full px-3.5 text-xs font-medium transition-colors ${
                  active ? "text-paper" : "text-ink-2 hover:text-ink"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="arena-role-pill"
                    transition={{ type: "spring", stiffness: 450, damping: 34 }}
                    className="absolute inset-0 rounded-full bg-ink"
                  />
                )}
                <span className="relative z-10">{r.charAt(0).toUpperCase() + r.slice(1)}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Controls */}
      <div className="rounded-[24px] bg-paper p-6 shadow-[0_10px_30px_-14px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
        <div className="flex flex-wrap gap-2">
          {ARENA_PRESETS.map((p) => (
            <button
              key={p}
              type="button"
              disabled={!online || running}
              onClick={() => {
                setPrompt(p);
                runCompare(p);
              }}
              className="rounded-full bg-paper-2 px-3.5 py-1.5 text-xs font-medium text-ink transition-colors hover:bg-paper-3"
            >
              {p}
            </button>
          ))}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            runCompare(prompt);
          }}
          className="mt-4 flex gap-2"
        >
          <label htmlFor="arena-prompt" className="sr-only">
            Comparison prompt
          </label>
          <input
            id="arena-prompt"
            type="text"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            className="h-11 min-w-0 flex-1 rounded-full border border-ink/12 bg-paper-2 px-4 text-sm text-ink"
          />
          <button
            type="submit"
            disabled={!online || running}
            className="inline-flex h-11 items-center gap-2 whitespace-nowrap rounded-full bg-ink px-5 text-sm font-medium text-paper hover:bg-ink/85"
          >
            <Scale className="h-4 w-4 text-[#10B981]" aria-hidden="true" />
            <span>{running ? "Running both…" : "Run comparison"}</span>
          </button>
        </form>
      </div>

      {result ? (
        <div className="space-y-6">
          {/* Top KPI Capsule */}
          <div className="grid grid-cols-2 gap-4 rounded-[26px] bg-[#0B0C0F] p-6 text-paper sm:grid-cols-4">
            <div>
              <div className="text-xs text-paper/60">Speedup ratio</div>
              <div className="mt-1 text-3xl font-semibold text-[#10B981] tabular-nums">
                {result.speedup_ratio.toFixed(2)}x
              </div>
            </div>
            <div>
              <div className="text-xs text-paper/60">Token savings</div>
              <div className="mt-1 text-3xl font-semibold text-paper tabular-nums">
                -{result.token_reduction_pct.toFixed(1)}%
              </div>
            </div>
            <div>
              <div className="text-xs text-paper/60">Engram latency</div>
              <div className="mt-1 text-3xl font-semibold text-[#10B981] tabular-nums">
                {result.engram.latency_ms.toFixed(1)} ms
              </div>
            </div>
            <div>
              <div className="text-xs text-paper/60">RAG latency</div>
              <div className="mt-1 text-3xl font-semibold text-paper/75 tabular-nums">
                {result.rag.latency_ms.toFixed(1)} ms
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {/* Engram Zero */}
            <div className="rounded-[26px] bg-paper p-6 shadow-[0_12px_36px_-16px_rgba(11,12,15,0.08)] ring-1 ring-signal/30">
              <div className="flex items-center justify-between gap-2 border-b border-rule pb-3">
                <h2 className="text-base font-semibold text-ink">Engram Zero (RAM injection)</h2>
                <span className="rounded-full bg-signal-soft px-3 py-0.5 text-xs font-medium text-signal">
                  {result.engram.injected ? "Vector injected" : "No match"}
                </span>
              </div>

              <div className="mt-4 rounded-2xl bg-paper-2 p-4 text-sm text-ink">
                {result.engram.answer || "(empty output)"}
              </div>

              <div className="mt-5 space-y-4 text-xs tabular-nums">
                <div>
                  <div className="mb-1.5 flex justify-between text-ink-2">
                    <span>Decode latency</span>
                    <span className="font-semibold text-signal">
                      {result.engram.latency_ms.toFixed(1)} ms
                    </span>
                  </div>
                  <div className="h-3 w-full overflow-hidden rounded-full bg-paper-2">
                    <motion.div
                      initial={{ scaleX: 0 }}
                      animate={{ scaleX: 1 }}
                      transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                      style={{
                        width: `${Math.max(5, (result.engram.latency_ms / maxLatency) * 100)}%`,
                        transformOrigin: "left",
                      }}
                      className="h-full rounded-full bg-signal"
                    />
                  </div>
                </div>

                <div>
                  <div className="mb-1.5 flex justify-between text-ink-2">
                    <span>Prompt tokens</span>
                    <span className="font-semibold text-ink">
                      {result.engram.prompt_tokens} tokens
                    </span>
                  </div>
                  <div className="h-3 w-full overflow-hidden rounded-full bg-paper-2">
                    <motion.div
                      initial={{ scaleX: 0 }}
                      animate={{ scaleX: 1 }}
                      transition={{ duration: 0.45, delay: 0.08, ease: [0.22, 1, 0.36, 1] }}
                      style={{
                        width: `${Math.max(5, (result.engram.prompt_tokens / maxTokens) * 100)}%`,
                        transformOrigin: "left",
                      }}
                      className="h-full rounded-full bg-signal"
                    />
                  </div>
                </div>
              </div>
            </div>

            {/* In-Context RAG */}
            <div className="rounded-[26px] bg-paper p-6 shadow-[0_12px_36px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
              <div className="flex items-center justify-between gap-2 border-b border-rule pb-3">
                <h2 className="text-base font-semibold text-ink">In-Context RAG (prompt stuffing)</h2>
                <span className="rounded-full bg-paper-2 px-3 py-0.5 text-xs font-medium text-ink-2 tabular-nums">
                  {result.rag.facts_stuffed} facts stuffed
                </span>
              </div>

              <div className="mt-4 rounded-2xl bg-paper-2 p-4 text-sm text-ink">
                {result.rag.answer || "(empty output)"}
              </div>

              <div className="mt-5 space-y-4 text-xs tabular-nums">
                <div>
                  <div className="mb-1.5 flex justify-between text-ink-2">
                    <span>Decode latency</span>
                    <span className="font-semibold text-ink">
                      {result.rag.latency_ms.toFixed(1)} ms
                    </span>
                  </div>
                  <div className="h-3 w-full overflow-hidden rounded-full bg-paper-2">
                    <motion.div
                      initial={{ scaleX: 0 }}
                      animate={{ scaleX: 1 }}
                      transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                      style={{
                        width: `${Math.max(5, (result.rag.latency_ms / maxLatency) * 100)}%`,
                        transformOrigin: "left",
                      }}
                      className="h-full rounded-full bg-ink"
                    />
                  </div>
                </div>

                <div>
                  <div className="mb-1.5 flex justify-between text-ink-2">
                    <span>Prompt tokens</span>
                    <span className="font-semibold text-ink">
                      {result.rag.prompt_tokens} tokens
                    </span>
                  </div>
                  <div className="h-3 w-full overflow-hidden rounded-full bg-paper-2">
                    <motion.div
                      initial={{ scaleX: 0 }}
                      animate={{ scaleX: 1 }}
                      transition={{ duration: 0.45, delay: 0.08, ease: [0.22, 1, 0.36, 1] }}
                      style={{
                        width: `${Math.max(5, (result.rag.prompt_tokens / maxTokens) * 100)}%`,
                        transformOrigin: "left",
                      }}
                      className="h-full rounded-full bg-ink"
                    />
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="rounded-[24px] bg-paper p-12 text-center text-sm text-muted ring-1 ring-ink/6">
          Click Run comparison above to measure real decode latency and prompt token counts side by side on your loaded local model.
        </div>
      )}
    </div>
  );
}
