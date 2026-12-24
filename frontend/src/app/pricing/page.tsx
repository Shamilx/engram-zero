"use client";

import { useState } from "react";
import Link from "next/link";
import { AnimatePresence, motion } from "framer-motion";
import { ArrowUpRight, Check, ChevronDown, Copy, Minus, X } from "lucide-react";
import { SiteNav } from "@/components/SiteNav";
import { SiteFooter } from "@/components/SiteFooter";
import { AppleReveal } from "@/components/AppleReveal";

const COMPARISON_ROWS: {
  feature: string;
  oss: boolean | string;
  team: boolean | string;
  ent: boolean | string;
}[] = [
  { feature: "Local Python SDK & CLI (Apache-2.0)", oss: true, team: true, ent: true },
  { feature: "Unlimited local facts in system RAM", oss: true, team: true, ent: true },
  { feature: "Cross-model vault migration (engram migrate)", oss: true, team: true, ent: true },
  { feature: "4-bit & 8-bit local GPU mode", oss: true, team: true, ent: true },
  { feature: "Multi-department vault RBAC & hashed API keys", oss: false, team: true, ent: true },
  { feature: "Offline document & PDF fact extraction", oss: false, team: true, ent: true },
  { feature: "Idempotent CRM / webhook sync", oss: false, team: true, ent: true },
  { feature: "SHA-256 audit chain & deletion certificates", oss: false, team: true, ent: true },
  { feature: "Signed air-gapped container bundles & SLA", oss: false, team: false, ent: true },
  { feature: "Custom 70B+ model calibration & vLLM hooks", oss: false, team: false, ent: true },
];

const FAQS = [
  {
    q: "Does Engram Zero replace our existing RAG search?",
    a: "No. Use RAG when you need to search long documents. Use Engram Zero for fast-changing company facts, multi-step answers without long prompts, per-department access control, and instant record deletion.",
  },
  {
    q: "Does it work with hosted ChatGPT or Claude APIs?",
    a: "No. Engram Zero runs directly alongside open-weights models (Qwen, Llama, Mistral, Gemma, DeepSeek, Phi) on your own servers or GPUs so private data never leaves your network.",
  },
  {
    q: "What happens when we upgrade to a newer AI model?",
    a: "Run engram migrate. It automatically transfers your saved vault facts onto the new model and locks the updated vault to it.",
  },
  {
    q: "How much memory and disk space does a vault use?",
    a: "Vaults run in standard system RAM with zero extra GPU memory. On disk, 200 saved facts take roughly 22 KB while answer speed stays flat.",
  },
  {
    q: "Can an employee trick the AI into revealing executive data?",
    a: "No. Role permissions are checked before the AI runs. Executive vaults are never loaded during an employee session, so restricted facts are physically unavailable.",
  },
];

function MatrixCell({ value, highlight = false }: { value: boolean | string; highlight?: boolean }) {
  if (typeof value === "string") {
    return <span className="font-mono text-xs text-ink">{value}</span>;
  }
  return value ? (
    <span
      className={`inline-flex h-6 w-6 items-center justify-center rounded-full ${
        highlight ? "bg-signal text-signal-ink" : "bg-signal-soft text-signal"
      }`}
      aria-label="Included"
    >
      <Check className="h-3.5 w-3.5" aria-hidden="true" />
    </span>
  ) : (
    <span className="inline-flex h-6 w-6 items-center justify-center text-muted/60" aria-label="Not included">
      <Minus className="h-3.5 w-3.5" aria-hidden="true" />
    </span>
  );
}

export default function PricingPage() {
  const [openFaq, setOpenFaq] = useState<number | null>(0);
  const [pilotOpen, setPilotOpen] = useState(false);
  const [orgName, setOrgName] = useState("");
  const [envType, setEnvType] = useState("Air-gapped on-premise cluster");
  const [email, setEmail] = useState("");
  const [briefReady, setBriefReady] = useState(false);
  const [copiedBrief, setCopiedBrief] = useState(false);

  const pilotBrief = `ENGRAM ZERO AIR-GAPPED PILOT BRIEF
Organization: ${orgName || "(not specified)"}
Deployment environment: ${envType}
Contact email: ${email || "(not specified)"}`;

  const handlePilotSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setBriefReady(true);
  };

  const copyBrief = async () => {
    try {
      await navigator.clipboard.writeText(pilotBrief);
      setCopiedBrief(true);
      setTimeout(() => setCopiedBrief(false), 1800);
    } catch {
      setCopiedBrief(false);
    }
  };

  return (
    <div className="min-h-screen bg-paper-2 text-ink">
      <div className="progress-spine" aria-hidden="true" />
      <SiteNav />

      <main className="mx-auto max-w-[1280px] px-4 pt-14 pb-16 sm:px-6 lg:px-8">
        {/* 1. CENTERED CINEMATIC HERO */}
        <header className="mx-auto max-w-[820px] text-center">
          <h1 className="text-[clamp(2.8rem,6.2vw,5.25rem)] font-semibold leading-[0.97] tracking-[-0.048em] text-ink">
            Open-source core.{" "}
            <span className="text-muted">Self-hosted enterprise vaults.</span>
          </h1>
          <p className="mx-auto mt-5 max-w-[52ch] text-base leading-relaxed text-ink-2 sm:text-[18px]">
            Use the Apache-2.0 Python SDK and CLI locally, or deploy role-isolated department vaults with hash-chained audit logs.
          </p>
        </header>

        {/* 2. SCULPTED 3-TIER STAGE (Lifted Obsidian Centerpiece) */}
        <section className="mt-14 grid grid-cols-1 items-stretch gap-6 lg:grid-cols-3">
          {/* Tier 1 */}
          <div className="flex flex-col justify-between rounded-[28px] bg-paper p-8 shadow-[0_12px_36px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
            <div>
              <h2 className="text-xl font-semibold text-ink">Open-Source Core</h2>
              <div className="mt-4 text-4xl font-semibold tracking-[-0.04em] text-ink tabular-nums sm:text-5xl">
                $0 <span className="text-sm font-normal text-muted">· Apache-2.0</span>
              </div>
              <p className="mt-3 text-sm leading-relaxed text-ink-2">
                Full local SDK and CLI for developers and researchers running open-weights models.
              </p>

              <ul className="mt-6 space-y-3 border-t border-rule pt-6 text-sm text-ink-2">
                {[
                  "Apache-2.0 SDK and CLI",
                  "Unlimited local facts in system RAM",
                  "Single-node local server",
                  "Compact Sparse v2 .engram disk files",
                  "Built-in migrate, bench, and stress CLI",
                ].map((f) => (
                  <li key={f} className="flex items-center gap-2.5">
                    <Check className="h-4 w-4 shrink-0 text-signal" aria-hidden="true" />
                    <span>{f}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="mt-8 pt-4">
              <Link
                href="/docs"
                className="inline-flex h-11 w-full items-center justify-center rounded-full bg-paper-2 px-5 text-sm font-medium text-ink transition-colors hover:bg-paper-3"
              >
                Install via pip
              </Link>
            </div>
          </div>

          {/* Tier 2: Sculpted Lifted Obsidian Centerpiece */}
          <div className="flex flex-col justify-between rounded-[30px] bg-[#0B0C0F] p-8 text-paper shadow-[0_32px_80px_-22px_rgba(11,12,15,0.38)] lg:-my-3 lg:p-9">
            <div>
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-xl font-semibold text-paper">Team &amp; On-Premise</h2>
                <span className="rounded-full bg-[#10B981]/18 px-3 py-1 text-xs font-medium text-[#10B981]">
                  Most popular
                </span>
              </div>
              <div className="mt-4 text-4xl font-semibold tracking-[-0.04em] text-paper sm:text-5xl">
                Early access
              </div>
              <p className="mt-3 text-sm leading-relaxed text-paper/72">
                Multi-department vault governance and offline document ingestion for internal AI teams.
              </p>

              <ul className="mt-6 space-y-3 border-t border-paper/12 pt-6 text-sm text-paper/85">
                {[
                  "Separate vaults per department & API key",
                  "Offline document & PDF fact extraction",
                  "Idempotent CRM and webhook sync",
                  "Tamper-proof audit log & deletion receipts",
                  "4-bit and 8-bit local GPU mode",
                ].map((f) => (
                  <li key={f} className="flex items-center gap-2.5">
                    <Check className="h-4 w-4 shrink-0 text-[#10B981]" aria-hidden="true" />
                    <span>{f}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="mt-8 pt-4">
              <Link
                href="/console"
                className="inline-flex h-11 w-full items-center justify-center gap-2 rounded-full bg-paper px-5 text-sm font-semibold text-ink transition-colors hover:bg-paper-2"
              >
                <span>Open live console</span>
                <ArrowUpRight className="h-4 w-4 text-signal" aria-hidden="true" />
              </Link>
            </div>
          </div>

          {/* Tier 3 */}
          <div className="flex flex-col justify-between rounded-[28px] bg-paper p-8 shadow-[0_12px_36px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
            <div>
              <h2 className="text-xl font-semibold text-ink">Enterprise Air-Gapped</h2>
              <div className="mt-4 text-4xl font-semibold tracking-[-0.04em] text-ink sm:text-5xl">
                Custom
              </div>
              <p className="mt-3 text-sm leading-relaxed text-ink-2">
                Hardened offline containers and direct engineering support for banks, hospitals, and defense enclaves.
              </p>

              <ul className="mt-6 space-y-3 border-t border-rule pt-6 text-sm text-ink-2">
                {[
                  "Signed air-gapped container bundles",
                  "Dedicated vLLM / SGLang integration",
                  "Custom 70B+ model calibration and SLA",
                  "Security architecture & GDPR Art. 17 review",
                  "Direct engineering support channel",
                ].map((f) => (
                  <li key={f} className="flex items-center gap-2.5">
                    <Check className="h-4 w-4 shrink-0 text-signal" aria-hidden="true" />
                    <span>{f}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="mt-8 pt-4">
              <button
                type="button"
                onClick={() => {
                  setPilotOpen(true);
                  setBriefReady(false);
                }}
                className="inline-flex h-11 w-full items-center justify-center rounded-full bg-ink px-5 text-sm font-medium text-paper transition-colors hover:bg-ink/85"
              >
                Request air-gapped pilot
              </button>
            </div>
          </div>
        </section>

        {/* 3. CAPABILITY COMPARISON MATRIX */}
        <AppleReveal className="mt-20">
          <div className="rounded-[30px] bg-paper p-6 shadow-[0_14px_40px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6 sm:p-10">
            <h2 className="text-2xl font-semibold tracking-[-0.03em] text-ink sm:text-3xl">
              Compare capabilities
            </h2>
            <p className="mt-1.5 text-sm text-ink-2">
              Everything you need to evaluate local adoption or enterprise rollout.
            </p>

            <div className="mt-6 overflow-x-auto">
              <table className="w-full min-w-[640px] border-collapse text-left text-sm">
                <thead>
                  <tr className="border-b border-rule text-xs text-muted">
                    <th className="py-3.5 pr-4 font-semibold">Capability</th>
                    <th className="px-4 py-3.5 text-center font-semibold">Open-Source</th>
                    <th className="px-4 py-3.5 text-center font-semibold text-signal">
                      Team &amp; On-Prem
                    </th>
                    <th className="py-3.5 pl-4 text-center font-semibold">Enterprise</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-rule">
                  {COMPARISON_ROWS.map((row) => (
                    <tr key={row.feature} className="transition-colors hover:bg-paper-2/60">
                      <td className="py-4 pr-4 font-medium text-ink">{row.feature}</td>
                      <td className="px-4 py-4 text-center">
                        <MatrixCell value={row.oss} />
                      </td>
                      <td className="px-4 py-4 text-center">
                        <MatrixCell value={row.team} highlight />
                      </td>
                      <td className="py-4 pl-4 text-center">
                        <MatrixCell value={row.ent} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </AppleReveal>

        {/* 4. SMOOTH ANIMATED FAQ ACCORDION */}
        <AppleReveal className="mt-12">
          <div className="rounded-[30px] bg-paper p-7 shadow-[0_14px_40px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6 sm:p-10">
            <h2 className="text-2xl font-semibold tracking-[-0.03em] text-ink sm:text-3xl">
              Common questions
            </h2>

            <div className="mt-6 divide-y divide-rule">
              {FAQS.map((item, idx) => {
                const isOpen = openFaq === idx;
                return (
                  <div key={item.q} className="py-5">
                    <button
                      type="button"
                      aria-expanded={isOpen}
                      onClick={() => setOpenFaq(isOpen ? null : idx)}
                      className="flex w-full items-center justify-between gap-4 text-left text-base font-medium text-ink"
                    >
                      <span>{item.q}</span>
                      <ChevronDown
                        aria-hidden="true"
                        className={`h-4 w-4 shrink-0 transition-transform duration-200 ${
                          isOpen ? "rotate-180 text-signal" : "text-muted"
                        }`}
                      />
                    </button>
                    <AnimatePresence initial={false}>
                      {isOpen && (
                        <motion.div
                          initial={{ height: 0, opacity: 0 }}
                          animate={{ height: "auto", opacity: 1 }}
                          exit={{ height: 0, opacity: 0 }}
                          transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
                          className="overflow-hidden"
                        >
                          <p className="mt-3 max-w-[68ch] text-sm leading-relaxed text-ink-2">
                            {item.a}
                          </p>
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </div>
                );
              })}
            </div>
          </div>
        </AppleReveal>
      </main>

      {/* Offline Pilot Brief Modal */}
      <AnimatePresence>
        {pilotOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            role="dialog"
            aria-modal="true"
            aria-labelledby="pilot-modal-title"
            className="fixed inset-0 z-[400] flex items-center justify-center bg-ink/60 p-4"
          >
            <motion.div
              initial={{ opacity: 0, scale: 0.96, y: 12 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.96, y: 8 }}
              transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
              className="w-full max-w-lg rounded-[28px] bg-paper p-7 shadow-2xl ring-1 ring-ink/10"
            >
              <div className="flex items-start justify-between gap-4 border-b border-rule pb-4">
                <div>
                  <h2 id="pilot-modal-title" className="text-lg font-semibold text-ink">
                    Prepare air-gapped pilot brief
                  </h2>
                  <p className="mt-1 text-xs text-ink-2">
                    Offline-safe intake: generates a local brief without external network calls.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setPilotOpen(false)}
                  aria-label="Close modal"
                  className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-paper-2 text-ink hover:bg-paper-3"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              {!briefReady ? (
                <form onSubmit={handlePilotSubmit} data-endpoint="" className="mt-5 space-y-4">
                  <div>
                    <label htmlFor="pilot-org" className="block text-xs font-medium text-ink">
                      Organization name
                    </label>
                    <input
                      id="pilot-org"
                      name="organization"
                      type="text"
                      required
                      value={orgName}
                      onChange={(e) => setOrgName(e.target.value)}
                      placeholder="Organization name"
                      className="mt-1.5 h-11 w-full rounded-xl border border-ink/12 bg-paper-2 px-3.5 text-sm text-ink"
                    />
                  </div>

                  <div>
                    <label htmlFor="pilot-env" className="block text-xs font-medium text-ink">
                      Deployment environment
                    </label>
                    <select
                      id="pilot-env"
                      name="environment"
                      value={envType}
                      onChange={(e) => setEnvType(e.target.value)}
                      className="mt-1.5 h-11 w-full rounded-xl border border-ink/12 bg-paper-2 px-3.5 text-sm text-ink"
                    >
                      <option value="Air-gapped on-premise cluster">Air-gapped on-premise cluster</option>
                      <option value="Private VPC (AWS / Azure / GCP)">Private VPC (AWS / Azure / GCP)</option>
                      <option value="Local GPU workstation (4-bit / 8-bit)">Local GPU workstation (4-bit / 8-bit)</option>
                    </select>
                  </div>

                  <div>
                    <label htmlFor="pilot-email" className="block text-xs font-medium text-ink">
                      Work email
                    </label>
                    <input
                      id="pilot-email"
                      name="email"
                      type="email"
                      required
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                      placeholder="name@company.com"
                      className="mt-1.5 h-11 w-full rounded-xl border border-ink/12 bg-paper-2 px-3.5 text-sm text-ink"
                    />
                  </div>

                  <div className="flex justify-end gap-2 pt-2">
                    <button
                      type="button"
                      onClick={() => setPilotOpen(false)}
                      className="h-10 rounded-full bg-paper-2 px-5 text-sm font-medium text-ink hover:bg-paper-3"
                    >
                      Cancel
                    </button>
                    <button
                      type="submit"
                      className="h-10 rounded-full bg-ink px-5 text-sm font-medium text-paper hover:bg-ink/85"
                    >
                      Generate brief
                    </button>
                  </div>
                </form>
              ) : (
                <div className="mt-5 space-y-4">
                  <p className="text-xs text-ink-2">
                    Nothing was transmitted over the network (air-gapped build). Copy this brief for your procurement or onboarding request.
                  </p>
                  <pre className="overflow-x-auto rounded-2xl bg-paper-2 p-4 font-mono text-xs leading-6 text-ink">
                    <code>{pilotBrief}</code>
                  </pre>
                  <div className="flex justify-end gap-2">
                    <button
                      type="button"
                      onClick={copyBrief}
                      className="inline-flex h-10 items-center gap-1.5 rounded-full bg-ink px-5 text-sm font-medium text-paper hover:bg-ink/85"
                    >
                      {copiedBrief ? <Check className="h-4 w-4 text-[#10B981]" /> : <Copy className="h-4 w-4" />}
                      <span>{copiedBrief ? "Copied brief" : "Copy brief"}</span>
                    </button>
                  </div>
                </div>
              )}
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      <SiteFooter />
    </div>
  );
}
