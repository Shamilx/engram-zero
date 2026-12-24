"use client";

import { useState } from "react";
import Link from "next/link";
import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowUpRight,
  Check,
  Copy,
  Fingerprint,
  KeyRound,
  Lock,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  WifiOff,
} from "lucide-react";
import { SiteNav } from "@/components/SiteNav";
import { SiteFooter } from "@/components/SiteFooter";
import { AppleReveal, ScrollScaleStage } from "@/components/AppleReveal";
import { SAMPLE_ERASURE_CERTIFICATE } from "@/lib/benchmark-data";

type ShieldTab = "offline" | "isolation" | "erase";

const SHIELD_MODES: {
  id: ShieldTab;
  tab: string;
  metric: string;
  unit: string;
  headline: string;
  summary: string;
  icon: typeof WifiOff;
  nodes: { label: string; state: string; status: "ok" | "blocked" | "accent" }[];
}[] = [
  {
    id: "offline",
    tab: "01. Zero Cloud",
    metric: "0",
    unit: "KB egress",
    headline: "Local-only inference and storage",
    summary:
      "Models, document extraction, routing, and memory vaults run strictly on your own servers with HF_HUB_OFFLINE=1. No external APIs or telemetry.",
    icon: WifiOff,
    nodes: [
      { label: "Local AI Model", state: "Loaded from local disk", status: "ok" },
      { label: "Department Vaults", state: "Resident in local RAM", status: "accent" },
      { label: "External Internet", state: "Disconnected · 0 packets", status: "blocked" },
    ],
  },
  {
    id: "isolation",
    tab: "02. Department Lock",
    metric: "Hard",
    unit: "isolation",
    headline: "Unauthorized users never touch restricted memory",
    summary:
      "API keys resolve role permissions before the AI runs. During an Employee session, Executive vaults stay physically unmounted, so prompt injection has nothing to extract.",
    icon: Lock,
    nodes: [
      { label: "Employee API Key", state: "Role verified pre-inference", status: "ok" },
      { label: "Public Ops Vault", state: "Mounted for this request", status: "accent" },
      { label: "Executive M&A Vault", state: "Physically unmounted", status: "blocked" },
    ],
  },
  {
    id: "erase",
    tab: "03. Instant Erase",
    metric: "0.0861",
    unit: "ms",
    headline: "Delete a record permanently and prove it",
    summary:
      "Overwriting the vault entry to zero wipes the fact in under a millisecond without touching base model weights, then writes a zero-PII SHA-256 deletion receipt.",
    icon: Trash2,
    nodes: [
      { label: "Delete Request", state: "Verified admin clearance", status: "ok" },
      { label: "Vault Memory Wipe", state: "Zeroed in 0.0861 ms", status: "accent" },
      { label: "Audit Receipt", state: "SHA-256 chain appended", status: "accent" },
    ],
  },
];

const CONTROLS = [
  {
    icon: WifiOff,
    badge: "Air-gapped",
    title: "No outbound telemetry",
    body: "Models, document ingestion, and vault lookups run inside your private VPC or air-gapped enclave.",
  },
  {
    icon: Lock,
    badge: "Pre-inference",
    title: "Separate vaults per role",
    body: "Each team lives in its own isolated memory vault. Restricted facts are never loaded into unauthorized sessions.",
  },
  {
    icon: Fingerprint,
    badge: "Auto-locked",
    title: "Model compatibility lock",
    body: "Every vault binds to the exact model checkpoint it was written for and refuses mismatched loads unless migrated.",
  },
  {
    icon: KeyRound,
    badge: "Encrypted",
    title: "Authenticated storage at rest",
    body: "Protect saved vault ledgers on disk with authenticated encryption while keeping files tiny and tamper-checked.",
  },
];

const DELETE_STEPS = [
  {
    num: "01",
    title: "Instant memory wipe",
    detail: "Overwrites the exact stored record to zero in 0.0861 ms on local hardware with zero stale answers.",
    highlightKeys: ["event_type", "erasure_latency_ms"],
  },
  {
    num: "02",
    title: "Atomic disk cleanup",
    detail: "Removes the entry from the vault file safely via atomic swap so nothing survives a restart.",
    highlightKeys: ["vault_id", "model_fingerprint", "timestamp_utc"],
  },
  {
    num: "03",
    title: "Zero-PII deletion certificate",
    detail: "Logs only a one-way cryptographic hash (zero personal text) and exports a verifiable JSON proof.",
    highlightKeys: ["key_sha256", "audit_hash", "prev_audit_hash", "chain_verified"],
  },
];

export default function SecurityPage() {
  const [shieldTab, setShieldTab] = useState<ShieldTab>("isolation");
  const [deleteStep, setDeleteStep] = useState<number>(0);
  const [copied, setCopied] = useState(false);

  const activeShield = SHIELD_MODES.find((m) => m.id === shieldTab) ?? SHIELD_MODES[0];
  const ShieldIcon = activeShield.icon;
  const activeStepObj = DELETE_STEPS[deleteStep];
  const certEntries = Object.entries(SAMPLE_ERASURE_CERTIFICATE);
  const certJson = JSON.stringify(SAMPLE_ERASURE_CERTIFICATE, null, 2);

  const copyCert = async () => {
    try {
      await navigator.clipboard.writeText(certJson);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="min-h-screen bg-paper-2 text-ink">
      <div className="progress-spine" aria-hidden="true" />
      <SiteNav />

      <main className="mx-auto max-w-[1280px] px-4 pt-14 pb-16 sm:px-6 lg:px-8">
        {/* 1. CENTERED APPLE PRIVACY HERO */}
        <header className="mx-auto max-w-[820px] text-center">
          <h1 className="text-[clamp(2.8rem,6.2vw,5.25rem)] font-semibold leading-[0.97] tracking-[-0.048em] text-ink">
            Isolated vaults.{" "}
            <span className="text-muted">Verifiable deletion.</span>
          </h1>
          <p className="mx-auto mt-5 max-w-[54ch] text-base leading-relaxed text-ink-2 sm:text-[18px]">
            Run inference locally with separate role-bound RAM tables and sub-millisecond physical slice zeroing backed by a SHA-256 audit chain.
          </p>
        </header>

        {/* 2. SCROLL-SCALED INTERACTIVE 3-LAYER SECURITY SHIELD STAGE */}
        <ScrollScaleStage className="mt-12">
          <section
            aria-label="Interactive security architecture"
            className="overflow-hidden rounded-[32px] bg-[#0B0C0F] text-paper shadow-[0_32px_90px_-24px_rgba(11,12,15,0.36)]"
          >
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-paper/10 px-6 py-4 sm:px-8">
              <div
                role="tablist"
                aria-label="Security guarantees"
                className="inline-flex flex-wrap items-center gap-1 rounded-full bg-paper/8 p-1"
              >
                {SHIELD_MODES.map((m) => {
                  const active = m.id === shieldTab;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => setShieldTab(m.id)}
                      className={`relative h-8 whitespace-nowrap rounded-full px-4 text-xs font-medium transition-colors duration-150 ${
                        active ? "text-ink" : "text-paper/70 hover:text-paper"
                      }`}
                    >
                      {active && (
                        <motion.span
                          layoutId="security-shield-pill"
                          transition={{ type: "spring", stiffness: 440, damping: 32 }}
                          className="absolute inset-0 rounded-full bg-paper"
                        />
                      )}
                      <span className="relative z-10">{m.tab}</span>
                    </button>
                  );
                })}
              </div>

              <span className="font-mono text-xs text-paper/50">
                Air-gapped boundary · GDPR Art. 17
              </span>
            </div>

            <AnimatePresence mode="wait">
              <motion.div
                key={activeShield.id}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -8 }}
                transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
                className="grid grid-cols-1 gap-10 p-7 sm:p-11 lg:grid-cols-12 lg:items-center"
              >
                <div className="lg:col-span-6">
                  <span className="inline-flex h-12 w-12 items-center justify-center rounded-2xl bg-paper/10 text-[#10B981]">
                    <ShieldIcon className="h-5 w-5" aria-hidden="true" />
                  </span>

                  <div className="mt-7 flex items-baseline gap-3">
                    <span className="text-[clamp(3.75rem,7.8vw,6.25rem)] font-semibold leading-[0.88] tracking-[-0.055em] text-paper tabular-nums">
                      {activeShield.metric}
                    </span>
                    <span className="text-xl font-medium text-[#10B981] sm:text-2xl">
                      {activeShield.unit}
                    </span>
                  </div>

                  <h2 className="mt-5 text-xl font-semibold tracking-[-0.025em] text-paper sm:text-2xl">
                    {activeShield.headline}
                  </h2>
                  <p className="mt-2.5 max-w-[46ch] text-sm leading-relaxed text-paper/70">
                    {activeShield.summary}
                  </p>
                </div>

                {/* Live Boundary Flow Diagram */}
                <div className="space-y-3 rounded-[24px] bg-paper/5 p-6 ring-1 ring-paper/10 lg:col-span-6">
                  <div className="mb-2 flex items-center justify-between text-xs text-paper/50">
                    <span>Execution boundary</span>
                    <span className="font-mono text-[#10B981]">Verified pre-inference</span>
                  </div>
                  {activeShield.nodes.map((node, idx) => (
                    <motion.div
                      key={node.label}
                      initial={{ opacity: 0, x: 10 }}
                      animate={{ opacity: 1, x: 0 }}
                      transition={{ duration: 0.28, delay: idx * 0.06 }}
                      className={`flex items-center justify-between gap-4 rounded-2xl px-5 py-4 ring-1 ${
                        node.status === "accent"
                          ? "bg-[#10B981]/12 ring-[#10B981]/30"
                          : node.status === "blocked"
                          ? "bg-paper/4 ring-paper/10 opacity-75"
                          : "bg-paper/8 ring-paper/12"
                      }`}
                    >
                      <div className="flex items-center gap-3">
                        <span
                          className={`h-2.5 w-2.5 rounded-full ${
                            node.status === "accent"
                              ? "bg-[#10B981]"
                              : node.status === "blocked"
                              ? "bg-paper/30"
                              : "bg-paper"
                          }`}
                        />
                        <span className="text-sm font-semibold text-paper">{node.label}</span>
                      </div>
                      <span
                        className={`font-mono text-xs ${
                          node.status === "accent"
                            ? "text-[#10B981]"
                            : node.status === "blocked"
                            ? "text-paper/50"
                            : "text-paper/75"
                        }`}
                      >
                        {node.state}
                      </span>
                    </motion.div>
                  ))}
                </div>
              </motion.div>
            </AnimatePresence>
          </section>
        </ScrollScaleStage>

        {/* 3. CONTRAST: PROMPT RULES VS ENGRAM ZERO SEPARATION */}
        <AppleReveal className="mt-20">
          <div className="mb-10 max-w-[58ch]">
            <h2 className="text-[clamp(2rem,4vw,3.3rem)] font-semibold leading-[1.04] tracking-[-0.042em] text-ink">
              Why prompt rules fail.{" "}
              <span className="text-muted">And how vaults fix it.</span>
            </h2>
          </div>

          <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
            <div className="rounded-[28px] bg-paper p-8 shadow-[0_12px_36px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6 sm:p-9">
              <div className="inline-flex h-11 w-11 items-center justify-center rounded-2xl bg-paper-2 text-ink">
                <ShieldAlert className="h-5 w-5" aria-hidden="true" />
              </div>
              <h3 className="mt-6 text-xl font-semibold text-ink">
                Prompt rules (easy to bypass)
              </h3>
              <p className="mt-3 text-sm leading-relaxed text-ink-2">
                Confidential facts get pasted into the prompt or baked into shared fine-tuned models behind a &ldquo;do not reveal&rdquo; instruction. Because restricted data is still in front of the AI, prompt injection can trick it into leaking.
              </p>
            </div>

            <div className="rounded-[28px] bg-[#0B0C0F] p-8 text-paper shadow-[0_24px_60px_-20px_rgba(11,12,15,0.28)] sm:p-9">
              <div className="inline-flex h-11 w-11 items-center justify-center rounded-2xl bg-paper/10 text-[#10B981]">
                <Lock className="h-5 w-5" aria-hidden="true" />
              </div>
              <h3 className="mt-6 text-xl font-semibold text-paper">
                Engram Zero separation
              </h3>
              <p className="mt-3 text-sm leading-relaxed text-paper/72">
                Hashed API keys verify the user&apos;s role before the model runs. Only allowed department vaults are opened, so restricted knowledge is physically absent for unauthorized users.
              </p>
            </div>
          </div>
        </AppleReveal>

        {/* 4. FOUR INFRASTRUCTURE CONTROLS (HOVER-INVERTING SCULPTED CARDS) */}
        <AppleReveal className="mt-16">
          <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
            {CONTROLS.map((item) => {
              const Icon = item.icon;
              return (
                <div
                  key={item.title}
                  className="group flex flex-col justify-between rounded-[26px] bg-paper p-7 shadow-[0_10px_30px_-14px_rgba(11,12,15,0.08)] ring-1 ring-ink/6 transition-transform duration-200 hover:-translate-y-1 hover:bg-[#0B0C0F] hover:text-paper"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="flex h-10 w-10 items-center justify-center rounded-2xl bg-paper-2 text-ink transition-colors duration-200 group-hover:bg-paper/10 group-hover:text-paper">
                        <Icon className="h-5 w-5" aria-hidden="true" />
                      </span>
                      <span className="font-mono text-xs font-semibold text-signal transition-colors duration-200 group-hover:text-[#10B981]">
                        {item.badge}
                      </span>
                    </div>
                    <h3 className="mt-7 text-base font-semibold leading-snug text-ink transition-colors duration-200 group-hover:text-paper">
                      {item.title}
                    </h3>
                    <p className="mt-2.5 text-sm leading-relaxed text-ink-2 transition-colors duration-200 group-hover:text-paper/70">
                      {item.body}
                    </p>
                  </div>
                </div>
              );
            })}
          </div>
        </AppleReveal>

        {/* 5. INTERACTIVE 3-STEP DELETION TIMELINE + LINKED CERTIFICATE INSPECTOR */}
        <AppleReveal className="mt-20">
          <div className="mb-10 max-w-[60ch]">
            <h2 className="text-[clamp(2rem,4vw,3.3rem)] font-semibold leading-[1.04] tracking-[-0.042em] text-ink">
              Permanent deletion with proof.{" "}
              <span className="text-muted">Click each step to inspect the receipt.</span>
            </h2>
          </div>

          <div className="grid grid-cols-1 items-start gap-8 lg:grid-cols-12">
            {/* Left Interactive Step Selector */}
            <div className="space-y-3 lg:col-span-5">
              {DELETE_STEPS.map((step, idx) => {
                const active = deleteStep === idx;
                return (
                  <button
                    key={step.num}
                    type="button"
                    onClick={() => setDeleteStep(idx)}
                    className={`w-full rounded-[24px] p-6 text-left transition-colors duration-200 ${
                      active
                        ? "bg-paper shadow-[0_18px_44px_-16px_rgba(11,12,15,0.12)] ring-1 ring-ink/8"
                        : "bg-transparent hover:bg-paper/65"
                    }`}
                  >
                    <div className="flex items-center gap-3">
                      <span
                        className={`font-mono text-xs font-semibold tabular-nums ${
                          active ? "text-signal" : "text-muted"
                        }`}
                      >
                        {step.num}
                      </span>
                      <span
                        className={`text-base font-semibold ${
                          active ? "text-ink" : "text-ink-2"
                        }`}
                      >
                        {step.title}
                      </span>
                    </div>
                    <p
                      className={`mt-2 pl-7 text-sm leading-relaxed ${
                        active ? "text-ink-2" : "text-muted"
                      }`}
                    >
                      {step.detail}
                    </p>
                  </button>
                );
              })}

              <div className="pt-4">
                <Link
                  href="/console/audit"
                  className="inline-flex h-11 items-center gap-2 rounded-full bg-ink px-6 text-sm font-medium text-paper transition-colors hover:bg-ink/85"
                >
                  <ShieldCheck className="h-4 w-4 text-[#10B981]" aria-hidden="true" />
                  <span>Open live audit log</span>
                  <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
                </Link>
              </div>
            </div>

            {/* Right Interactive Linked Certificate Viewer */}
            <div className="overflow-hidden rounded-[28px] bg-[#0B0C0F] text-paper shadow-[0_28px_72px_-22px_rgba(11,12,15,0.32)] lg:col-span-7">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-paper/10 px-6 py-4">
                <div>
                  <div className="text-sm font-semibold text-paper">
                    Physical erasure certificate
                  </div>
                  <code className="font-mono text-xs text-paper/55">
                    GET /v1/audit/certificate/{"{audit_hash}"}
                  </code>
                </div>
                <button
                  type="button"
                  onClick={copyCert}
                  className={`inline-flex h-8 items-center gap-1.5 rounded-full px-3.5 text-xs font-medium transition-colors ${
                    copied
                      ? "bg-[#10B981] text-[#0B0C0F]"
                      : "bg-paper text-ink hover:bg-paper-2"
                  }`}
                >
                  {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                  <span>{copied ? "Copied" : "Copy JSON"}</span>
                </button>
              </div>

              <div className="p-5 font-mono text-xs leading-7 sm:p-6">
                <div className="text-paper/45">{"{"}</div>
                {certEntries.map(([k, v], i) => {
                  const highlighted = activeStepObj.highlightKeys.includes(k);
                  const comma = i < certEntries.length - 1 ? "," : "";
                  return (
                    <div
                      key={k}
                      className={`-mx-3 flex flex-wrap items-baseline gap-1 rounded-xl px-5 py-0.5 transition-colors duration-200 ${
                        highlighted
                          ? "bg-[#10B981]/16 ring-1 ring-[#10B981]/35"
                          : "opacity-55"
                      }`}
                    >
                      <span className={highlighted ? "font-semibold text-[#10B981]" : "text-paper/80"}>
                        &quot;{k}&quot;
                      </span>
                      <span className="text-paper/45">:</span>
                      <span className="break-all text-paper">
                        {typeof v === "string" ? `"${v}"` : String(v)}
                        {comma}
                      </span>
                    </div>
                  );
                })}
                <div className="text-paper/45">{"}"}</div>
              </div>
            </div>
          </div>
        </AppleReveal>
      </main>

      <SiteFooter />
    </div>
  );
}
