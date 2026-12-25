"use client";

import { useEffect, useState } from "react";
import { SiteNav } from "@/components/SiteNav";
import { SiteFooter } from "@/components/SiteFooter";
import { BenchmarkCharts } from "@/components/BenchmarkCharts";
import {
  EXP6_LIFECYCLE_SCORECARD,
  INSTRUCT_4BIT_BENCHMARKS,
  MQUAKE_BENCHMARKS,
  MethodBenchmarkRow,
} from "@/lib/benchmark-data";
import { api, StressReportResponse } from "@/lib/api";

type FilterCategory = "all" | "engram" | "rag" | "lora" | "base";
type SortField = "multiHopPct" | "directPct" | "localityPct" | "decodeMs";

const KV_VAULT_VS_RAG_T4 = [
  {
    facts: "10 facts (397 KV toks)",
    ramMb: "7.09 MB",
    kvTtft: "58.2 ms",
    ragTtft: "118.6 ms",
    tokens: "28 vs 455 (-93.8%)",
    speedup: "2.0x",
    match: "Yes ($70)",
  },
  {
    facts: "50 facts (2,041 KV toks)",
    ramMb: "36.44 MB",
    kvTtft: "62.7 ms",
    ragTtft: "754.3 ms",
    tokens: "28 vs 2,099 (-98.7%)",
    speedup: "12.0x",
    match: "Yes ($70)",
  },
  {
    facts: "100 facts (4,093 KV toks)",
    ramMb: "73.07 MB",
    kvTtft: "62.1 ms",
    ragTtft: "1,580.0 ms",
    tokens: "28 vs 4,151 (-99.3%)",
    speedup: "25.4x",
    match: "Yes ($70)",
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

  const rows: MethodBenchmarkRow[] = MQUAKE_BENCHMARKS.filter(
    (r) => filter === "all" || r.category === filter
  ).sort((a, b) => {
    if (sortBy === "decodeMs") return a.decodeMs - b.decodeMs;
    return b[sortBy] - a[sortBy];
  });

  const rep = stress?.available && stress.report ? stress.report : T4_REFERENCE_STRESS;

  return (
    <div className="min-h-screen bg-paper text-ink">
      <SiteNav />

      <main className="mx-auto max-w-[1360px] px-4 pt-12 pb-12 sm:px-6 lg:px-8">
        {/* Header */}
        <header className="max-w-[64ch] border-b border-rule pb-10">
          <h1 className="text-[clamp(2.4rem,4.5vw,3.75rem)] leading-[1.03] text-ink">
            Measured on frozen local weights
          </h1>
          <p className="mt-4 text-base leading-relaxed text-ink-2 sm:text-[17px]">
            Verified T4 and RTX 4070 runs across Qwen and Llama checkpoints.
          </p>
        </header>

        {/* Section 0: Exact-Match KV-Vault vs Standard RAG (v0.4.0 T4) */}
        <section className="pt-14">
          <div className="max-w-[68ch]">
            <h2 className="text-[clamp(1.75rem,3vw,2.5rem)] leading-[1.08] text-ink">
              KV-Vault exact-match vs. standard RAG (Tesla T4)
            </h2>
            <p className="mt-2 text-base text-ink-2">
              Measured on Qwen2.5-3B-Instruct (float16, int8 KV-Vault, 0% weight edits): 7/7 (100%) verbatim exact-match on $4.85M, Elena Rostova, INV-88421, dates, SLAs, and 2-hop private chains; 84 ms single-pass write; 0.26 ms physical GDPR erase.
            </p>
          </div>

          <div className="mt-8 overflow-x-auto">
            <table className="w-full min-w-[700px] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-rule-2 font-display text-sm font-medium text-muted">
                  <th className="py-3.5 pr-4">Stored policy facts</th>
                  <th className="px-4 py-3.5 text-right">CPU RAM (int8)</th>
                  <th className="px-4 py-3.5 text-right">Routed KV-Vault TTFT</th>
                  <th className="px-4 py-3.5 text-right">Standard RAG TTFT</th>
                  <th className="px-4 py-3.5 text-right">Prompt tokens</th>
                  <th className="px-4 py-3.5 text-right">TTFT speedup</th>
                  <th className="py-3.5 pl-4 text-right">Exact match</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule tabular-nums">
                {KV_VAULT_VS_RAG_T4.map((row) => (
                  <tr key={row.facts} className="hover:bg-paper-2">
                    <td className="py-4 pr-4 font-medium text-ink">{row.facts}</td>
                    <td className="px-4 py-4 text-right font-mono text-ink-2">{row.ramMb}</td>
                    <td className="px-4 py-4 text-right font-mono font-semibold text-ink">
                      {row.kvTtft}
                    </td>
                    <td className="px-4 py-4 text-right font-mono text-muted">{row.ragTtft}</td>
                    <td className="px-4 py-4 text-right font-mono text-ink-2">{row.tokens}</td>
                    <td className="px-4 py-4 text-right font-mono font-semibold text-ink">
                      {row.speedup}
                    </td>
                    <td className="py-4 pl-4 text-right font-mono text-ink">{row.match}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-4 max-w-[74ch] text-xs leading-relaxed text-muted">
            Routed KV-Vault mounts the matched 1 to 5 blocks/hops before generation starts, holding flat 62 ms TTFT and 100% exact-match. Unrouted full-pack concatenation of 10 to 100 near-identical sibling blocks without cross-block attention drifts on sibling values; keep standard RAG for unstructured PDF corpus search.
          </p>
        </section>

        {/* Section 1: Instruct & 4-bit T4 Suite */}
        <section className="mt-16 border-t border-rule pt-14">
          <div className="max-w-[62ch]">
            <h2 className="text-[clamp(1.75rem,3vw,2.5rem)] leading-[1.08] text-ink">
              Instruct and 4-bit T4 verification (N = 10)
            </h2>
            <p className="mt-2 text-base text-ink-2">
              Evaluated on single-GPU T4 hardware with zero post-delete answer bleed across every tested model.
            </p>
          </div>

          <div className="mt-8 overflow-x-auto">
            <table className="w-full min-w-[700px] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-rule-2 font-display text-sm font-medium text-muted">
                  <th className="py-3.5 pr-4">Model</th>
                  <th className="px-4 py-3.5">Precision</th>
                  <th className="px-4 py-3.5 text-right">Direct</th>
                  <th className="px-4 py-3.5 text-right">2-hop</th>
                  <th className="px-4 py-3.5 text-right">Delete latency</th>
                  <th className="px-4 py-3.5 text-right">Post-delete bleed</th>
                  <th className="py-3.5 pl-4 text-right">Speed vs RAG-10</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule tabular-nums">
                {INSTRUCT_4BIT_BENCHMARKS.map((row) => (
                  <tr key={row.model} className="hover:bg-paper-2">
                    <td className="py-4 pr-4 font-medium text-ink">{row.model}</td>
                    <td className="px-4 py-4 text-ink-2">{row.precision}</td>
                    <td className="px-4 py-4 text-right font-mono text-ink">{row.directPct}</td>
                    <td className="px-4 py-4 text-right font-mono font-semibold text-accent-deep">
                      {row.twoHopPct}
                    </td>
                    <td className="px-4 py-4 text-right font-mono text-ink">{row.deleteMs}</td>
                    <td className="px-4 py-4 text-right font-mono text-ink">
                      {row.postDeleteBleed}
                    </td>
                    <td className="py-4 pl-4 text-right font-mono text-ink-2">
                      {row.speedupVsRag10}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Section 2: MQuAKE-CF Full Reproducibility Table */}
        <section className="mt-20 border-t border-rule pt-14">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <h2 className="text-[clamp(1.75rem,3vw,2.5rem)] leading-[1.08] text-ink">
                MQuAKE-CF reproducibility table (Qwen2.5-3B)
              </h2>
              <p className="mt-2 text-base text-ink-2">
                Filter by method family or sort by 2-hop accuracy, locality, and decode latency.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <div
                role="tablist"
                aria-label="Filter benchmark methods"
                className="inline-flex items-center gap-1 rounded-md bg-paper-3 p-1"
              >
                {(["all", "engram", "rag", "lora", "base"] as FilterCategory[]).map((cat) => {
                  const active = filter === cat;
                  return (
                    <button
                      key={cat}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => setFilter(cat)}
                      className={`h-8 whitespace-nowrap rounded px-3 font-display text-xs font-medium transition-colors duration-150 ${
                        active
                          ? "bg-key-face text-ink shadow-[var(--shadow-card)]"
                          : "text-ink-2 hover:text-ink"
                      }`}
                    >
                      {cat === "all"
                        ? "All"
                        : cat === "engram"
                        ? "Engram"
                        : cat === "rag"
                        ? "RAG"
                        : cat === "lora"
                        ? "LoRA"
                        : "Base"}
                    </button>
                  );
                })}
              </div>

              <select
                aria-label="Sort benchmarks"
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value as SortField)}
                className="h-10 rounded-md border border-rule-2 bg-paper px-3 text-sm text-ink"
              >
                <option value="multiHopPct">Sort: 2-hop accuracy</option>
                <option value="directPct">Sort: Direct recall</option>
                <option value="localityPct">Sort: Locality kept</option>
                <option value="decodeMs">Sort: Fastest decode</option>
              </select>
            </div>
          </div>

          <div className="mt-8 overflow-x-auto">
            <table className="w-full min-w-[820px] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-rule-2 font-display text-sm font-medium text-muted">
                  <th className="py-3.5 pr-4">Method</th>
                  <th className="px-3 py-3.5">Hardware</th>
                  <th className="px-3 py-3.5 text-right">Direct</th>
                  <th className="px-3 py-3.5">2-hop accuracy</th>
                  <th className="px-3 py-3.5 text-right">Locality</th>
                  <th className="px-3 py-3.5 text-right">Tokens</th>
                  <th className="px-3 py-3.5 text-right">Decode</th>
                  <th className="py-3.5 pl-3 text-right">Write / fact</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule tabular-nums">
                {rows.map((r) => (
                  <tr
                    key={r.id}
                    className={
                      r.highlight
                        ? "bg-accent-wash font-medium text-ink"
                        : "hover:bg-paper-2"
                    }
                  >
                    <td className="py-4 pr-4 font-medium text-ink">{r.method}</td>
                    <td className="px-3 py-4 text-ink-2">{r.hardware}</td>
                    <td className="px-3 py-4 text-right font-mono text-ink">
                      {r.directPct.toFixed(1)}%
                    </td>
                    <td className="px-3 py-4">
                      <div className="flex items-center gap-3">
                        <div className="h-2 w-24 shrink-0 overflow-hidden rounded bg-paper-3">
                          <div
                            className={`h-full rounded ${
                              r.highlight
                                ? "bg-accent"
                                : r.category === "engram"
                                ? "bg-ink"
                                : "bg-muted"
                            }`}
                            style={{ width: `${r.multiHopPct}%` }}
                          />
                        </div>
                        <span
                          className={`font-mono ${
                            r.highlight ? "font-semibold text-accent-deep" : "text-ink"
                          }`}
                        >
                          {r.multiHopPct.toFixed(1)}%
                        </span>
                      </div>
                    </td>
                    <td className="px-3 py-4 text-right font-mono text-ink">
                      {r.localityPct.toFixed(1)}%
                    </td>
                    <td className="px-3 py-4 text-right font-mono text-ink">
                      {r.promptTokens.toFixed(1)}
                    </td>
                    <td className="px-3 py-4 text-right font-mono text-ink">
                      {r.decodeMs.toFixed(1)} ms
                    </td>
                    <td className="py-4 pl-3 text-right font-mono text-ink-2">
                      {r.writeSecPerFact !== null ? `${r.writeSecPerFact.toFixed(2)} s` : "N/A"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Section 3: Trade-off Charts */}
        <section className="mt-20 border-t border-rule pt-14">
          <div className="mb-8 max-w-[60ch]">
            <h2 className="text-[clamp(1.75rem,3vw,2.5rem)] leading-[1.08] text-ink">
              Accuracy, latency, and attention-sink charts
            </h2>
            <p className="mt-2 text-base text-ink-2">
              Hover any bar or curve point to inspect exact values from the T4 evaluation run.
            </p>
          </div>
          <BenchmarkCharts />
        </section>

        {/* Section 4: Lifecycle Scorecard + 200-Fact Scaling Stress Test */}
        <section className="mt-20 border-t border-rule pt-14">
          <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
            <div className="cut p-6 sm:p-8 lg:col-span-6">
              <h2 className="text-2xl text-ink">In-place update and delete scorecard</h2>
              <p className="mt-2 text-sm text-ink-2">
                Measured on Qwen/Qwen2.5-3B after overwriting 3 facts in place and physically zeroing 1 key.
              </p>

              <dl className="mt-6 divide-y divide-rule border-t border-rule">
                {EXP6_LIFECYCLE_SCORECARD.map((row) => (
                  <div
                    key={row.metric}
                    className="flex flex-wrap items-baseline justify-between gap-2 py-3.5 text-sm"
                  >
                    <div>
                      <dt className="font-medium text-ink">{row.metric}</dt>
                      <p className="mt-0.5 text-xs text-muted">{row.note}</p>
                    </div>
                    <dd className="font-mono text-sm font-semibold text-accent-deep tabular-nums">
                      {row.value}
                    </dd>
                  </div>
                ))}
              </dl>
            </div>

            <div className="graphite p-6 sm:p-8 lg:col-span-6">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-2xl text-graphite-ink">200-fact scaling stress test</h2>
                <span className="font-mono text-xs text-accent-2">
                  {stress?.available && stress.report ? "Live local report" : "T4 reference run"}
                </span>
              </div>

              <dl className="mt-6 grid grid-cols-2 gap-4 border-y border-graphite-rule py-5 text-sm">
                <div>
                  <dt className="text-xs text-graphite-muted">Model</dt>
                  <dd className="mt-1 truncate font-mono text-graphite-ink">{rep.model_id}</dd>
                </div>
                <div>
                  <dt className="text-xs text-graphite-muted">Avg delete latency</dt>
                  <dd className="mt-1 font-mono font-medium text-accent-2 tabular-nums">
                    {rep.avg_delete_ms.toFixed(4)} ms
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-graphite-muted">Avg write latency</dt>
                  <dd className="mt-1 font-mono text-graphite-ink tabular-nums">
                    {rep.avg_write_ms.toFixed(2)} ms
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-graphite-muted">Buckets and mode</dt>
                  <dd className="mt-1 font-mono text-graphite-ink tabular-nums">
                    {rep.num_buckets} / {rep.mode}
                  </dd>
                </div>
              </dl>

              <div className="mt-5 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs tabular-nums">
                  <thead>
                    <tr className="border-b border-graphite-rule text-graphite-muted">
                      <th className="py-2 pr-2 font-medium">Facts</th>
                      <th className="px-2 py-2 text-right font-medium">Disk MB</th>
                      <th className="px-2 py-2 text-right font-medium">Decode ms</th>
                      <th className="py-2 pl-2 text-right font-medium">Tokens</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-graphite-rule">
                    {rep.milestones.map((m) => (
                      <tr key={m.facts_written}>
                        <td className="py-2.5 pr-2 font-mono text-graphite-ink">
                          {m.facts_written}
                        </td>
                        <td className="px-2 py-2.5 text-right font-mono text-graphite-muted">
                          {m.sparse_disk_mb.toFixed(4)}
                        </td>
                        <td className="px-2 py-2.5 text-right font-mono text-graphite-muted">
                          {m.decode_latency_ms.toFixed(2)}
                        </td>
                        <td className="py-2.5 pl-2 text-right font-mono font-medium text-accent-2">
                          {m.prompt_tokens}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="mt-6 rounded-md border border-graphite-rule bg-graphite-2 p-4">
                <div className="text-xs text-graphite-muted">
                  {stressOffline || !stress?.available
                    ? "Reproduce on your own GPU"
                    : "CLI command"}
                </div>
                <pre className="mt-2 overflow-x-auto whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-graphite-ink">
                  engram stress --model Qwen/Qwen2.5-3B --facts 200 --buckets 4096 --mode instant
                </pre>
              </div>
            </div>
          </div>
        </section>
      </main>

      <SiteFooter />
    </div>
  );
}
