"use client";

import { useState } from "react";
import Link from "next/link";
import { Check, Copy, Minus, X } from "lucide-react";
import { SiteNav } from "@/components/SiteNav";
import { SiteFooter } from "@/components/SiteFooter";

const CAPABILITY_ROWS: { feature: string; oss: boolean; enterprise: boolean }[] = [
  { feature: "Apache-2.0 Python SDK (EngramEngine + EngramVLLMEngine)", oss: true, enterprise: true },
  { feature: "OpenAI-compatible server with SSE streaming (engram serve)", oss: true, enterprise: true },
  { feature: "Pre-inference RBAC and hashed API keys (engram keys / revoke)", oss: true, enterprise: true },
  { feature: "Sparse v2 .engram files and Model Fingerprint Guard", oss: true, enterprise: true },
  { feature: "Zero-PII SHA-256 audit chain and erasure certificates", oss: true, enterprise: true },
  { feature: "Offline PDF extraction, CRM sync, and local console UI", oss: true, enterprise: true },
  { feature: "Signed air-gapped container images and security review", oss: false, enterprise: true },
  { feature: "Custom 70B+ layer calibration and dedicated SLA", oss: false, enterprise: true },
];

const FAQS = [
  {
    q: "Is role isolation and physical erasure included in the Apache-2.0 open-source package?",
    a: "Yes. The core engine, vLLM concurrent RBAC batching, hashed API keys, Sparse v2 encrypted vaults, SHA-256 audit chain, and erasure certificates are all in engram-zero under Apache-2.0.",
  },
  {
    q: "Should Engram Zero replace our existing RAG pipeline?",
    a: "No. Keep RAG for searching long documents and PDFs. Use Engram Zero for live structured entity state, strict pre-inference role isolation, and instant verifiable erasure.",
  },
  {
    q: "Does it work with hosted OpenAI or Anthropic APIs?",
    a: "No. Engram Zero attaches directly to local open-weights models (Qwen, Llama, Mistral, Gemma, DeepSeek, Phi) running on your own hardware.",
  },
  {
    q: "What happens when we upgrade to a newer base model?",
    a: "Run engram migrate to transfer saved vault facts to the new checkpoint and update its Model Fingerprint Guard automatically.",
  },
];

export default function PricingPage() {
  const [pilotOpen, setPilotOpen] = useState(false);
  const [orgName, setOrgName] = useState("");
  const [envType, setEnvType] = useState("Air-gapped on-premise cluster");
  const [email, setEmail] = useState("");
  const [briefReady, setBriefReady] = useState(false);
  const [copiedBrief, setCopiedBrief] = useState(false);

  const pilotBrief = `ENGRAM ZERO SELF-HOSTED SUPPORT BRIEF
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
    <div className="min-h-screen bg-paper text-ink">
      <SiteNav />

      <main className="mx-auto max-w-[1360px] px-4 pt-12 pb-12 sm:px-6 lg:px-8">
        {/* Header */}
        <header className="max-w-[64ch] border-b border-rule pb-10">
          <h1 className="text-[clamp(2.4rem,4.5vw,3.75rem)] leading-[1.03] text-ink">
            Apache-2.0 open source, optional enterprise support
          </h1>
          <p className="mt-4 text-base leading-relaxed text-ink-2 sm:text-[17px]">
            Apache-2.0 open-source core, plus optional self-hosted enterprise support.
          </p>
        </header>

        {/* 2-Column Honest Plans (No fake 3-card SaaS stack, no negative margins) */}
        <section className="mt-12 grid grid-cols-1 gap-8 md:grid-cols-2">
          <div className="cut flex flex-col justify-between p-8">
            <div>
              <h2 className="text-2xl text-ink">Open Source (Apache-2.0)</h2>
              <div className="mt-4 flex items-baseline gap-2">
                <span className="font-display text-5xl font-semibold tracking-[-0.03em] text-ink tabular-nums">
                  $0
                </span>
                <span className="text-sm text-muted">forever, self-hosted</span>
              </div>
              <p className="mt-3 max-w-[46ch] text-base text-ink-2">
                Everything in <code className="font-mono text-sm text-ink">engram-zero</code> v0.3.2 for local HuggingFace and vLLM deployments.
              </p>

              <ul className="mt-6 space-y-3 border-t border-rule pt-6 text-sm text-ink-2">
                {[
                  "EngramEngine and EngramVLLMEngine (hot-mount + RBAC batching)",
                  "OpenAI-compatible server with SSE streaming (engram serve)",
                  "Pre-inference role isolation and hashed API keys",
                  "Sub-millisecond RAM erasure and SHA-256 audit certificates",
                  "4-bit and 8-bit local GPU support plus engram migrate",
                ].map((item) => (
                  <li key={item} className="flex items-start gap-2.5">
                    <Check className="mt-0.5 h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="mt-8 pt-4">
              <Link href="/docs" className="key key--primary w-full">
                Install via pip
              </Link>
            </div>
          </div>

          <div className="cut flex flex-col justify-between p-8">
            <div>
              <h2 className="text-2xl text-ink">Enterprise Self-Hosted Support</h2>
              <div className="mt-4 flex items-baseline gap-2">
                <span className="font-display text-5xl font-semibold tracking-[-0.03em] text-ink">
                  Custom
                </span>
                <span className="text-sm text-muted">annual support contract</span>
              </div>
              <p className="mt-3 max-w-[46ch] text-base text-ink-2">
                For regulated banks, hospitals, and air-gapped infrastructure teams requiring signed builds and engineering SLA.
              </p>

              <ul className="mt-6 space-y-3 border-t border-rule pt-6 text-sm text-ink-2">
                {[
                  "Signed air-gapped container bundles with SBOM",
                  "Custom 70B+ checkpoint calibration and latency tuning",
                  "Pre-inference RBAC and GDPR Art. 17 architecture review",
                  "Direct engineering support channel and SLA",
                ].map((item) => (
                  <li key={item} className="flex items-start gap-2.5">
                    <Check className="mt-0.5 h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
                    <span>{item}</span>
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
                className="key w-full"
              >
                Prepare support brief
              </button>
            </div>
          </div>
        </section>

        {/* Capability Comparison Table */}
        <section className="mt-20 border-t border-rule pt-14">
          <h2 className="text-[clamp(1.75rem,3vw,2.5rem)] leading-[1.08] text-ink">
            What is included
          </h2>

          <div className="mt-8 overflow-x-auto">
            <table className="w-full min-w-[560px] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-rule-2 font-display text-sm font-medium text-muted">
                  <th className="py-3.5 pr-4">Capability</th>
                  <th className="px-4 py-3.5 text-center">Open Source</th>
                  <th className="py-3.5 pl-4 text-center">Enterprise Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule">
                {CAPABILITY_ROWS.map((row) => (
                  <tr key={row.feature} className="hover:bg-paper-2">
                    <td className="py-4 pr-4 font-medium text-ink">{row.feature}</td>
                    <td className="px-4 py-4 text-center">
                      {row.oss ? (
                        <Check
                          className="mx-auto h-4 w-4 text-accent"
                          aria-label="Included"
                        />
                      ) : (
                        <Minus
                          className="mx-auto h-4 w-4 text-muted"
                          aria-label="Not included"
                        />
                      )}
                    </td>
                    <td className="py-4 pl-4 text-center">
                      <Check
                        className="mx-auto h-4 w-4 text-accent"
                        aria-label="Included"
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Common Questions */}
        <section className="mt-20 border-t border-rule pt-14">
          <h2 className="text-[clamp(1.75rem,3vw,2.5rem)] leading-[1.08] text-ink">
            Common questions
          </h2>

          <dl className="mt-8 divide-y divide-rule border-t border-rule">
            {FAQS.map((item) => (
              <div key={item.q} className="grid grid-cols-1 gap-3 py-6 lg:grid-cols-12">
                <dt className="font-display text-base font-medium text-ink lg:col-span-5">
                  {item.q}
                </dt>
                <dd className="max-w-[65ch] text-base leading-relaxed text-ink-2 lg:col-span-7">
                  {item.a}
                </dd>
              </div>
            ))}
          </dl>
        </section>
      </main>

      {/* Honest Offline-Safe Support Brief Modal */}
      {pilotOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="pilot-modal-title"
          className="fixed inset-0 z-[400] flex items-center justify-center bg-graphite/70 p-4"
        >
          <div className="cut w-full max-w-lg p-6 sm:p-8">
            <div className="flex items-start justify-between gap-4 border-b border-rule pb-4">
              <div>
                <h2 id="pilot-modal-title" className="text-xl text-ink">
                  Prepare self-hosted support brief
                </h2>
                <p className="mt-1 text-sm text-ink-2">
                  This form is not connected to a remote endpoint; it formats a local brief for you to copy.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setPilotOpen(false)}
                aria-label="Close modal"
                className="inline-flex h-9 w-9 items-center justify-center rounded-md border border-rule-2 bg-paper-2 text-ink hover:bg-paper-3"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>

            {!briefReady ? (
              <form onSubmit={handlePilotSubmit} data-endpoint="" className="mt-5 space-y-4">
                <div>
                  <label htmlFor="pilot-org" className="block text-sm font-medium text-ink">
                    Organization name
                  </label>
                  <input
                    id="pilot-org"
                    name="organization"
                    type="text"
                    required
                    value={orgName}
                    onChange={(e) => setOrgName(e.target.value)}
                    placeholder="Example Bank"
                    className="mt-1.5 h-11 w-full rounded-md border border-muted bg-paper px-3.5 text-base text-ink"
                  />
                </div>

                <div>
                  <label htmlFor="pilot-env" className="block text-sm font-medium text-ink">
                    Deployment environment
                  </label>
                  <select
                    id="pilot-env"
                    name="environment"
                    value={envType}
                    onChange={(e) => setEnvType(e.target.value)}
                    className="mt-1.5 h-11 w-full rounded-md border border-muted bg-paper px-3.5 text-base text-ink"
                  >
                    <option value="Air-gapped on-premise cluster">Air-gapped on-premise cluster</option>
                    <option value="Private VPC (AWS / Azure / GCP)">Private VPC (AWS / Azure / GCP)</option>
                    <option value="Local GPU workstation (4-bit / 8-bit)">Local GPU workstation (4-bit / 8-bit)</option>
                  </select>
                </div>

                <div>
                  <label htmlFor="pilot-email" className="block text-sm font-medium text-ink">
                    Work email
                  </label>
                  <input
                    id="pilot-email"
                    name="email"
                    type="email"
                    required
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="name@example.com"
                    className="mt-1.5 h-11 w-full rounded-md border border-muted bg-paper px-3.5 text-base text-ink"
                  />
                </div>

                <div className="flex justify-end gap-3 pt-2">
                  <button type="button" onClick={() => setPilotOpen(false)} className="key">
                    Cancel
                  </button>
                  <button type="submit" className="key key--primary">
                    Format brief locally
                  </button>
                </div>
              </form>
            ) : (
              <div className="mt-5 space-y-4">
                <p className="text-sm text-ink-2">
                  Nothing was sent over the network. Copy this plain-text brief to include in your GitHub discussion or procurement email.
                </p>
                <pre className="overflow-x-auto rounded-md bg-graphite p-4 font-mono text-xs leading-6 text-graphite-ink">
                  <code>{pilotBrief}</code>
                </pre>
                <div className="flex justify-end gap-3">
                  <button type="button" onClick={() => setBriefReady(false)} className="key">
                    Edit
                  </button>
                  <button type="button" onClick={copyBrief} className="key key--primary">
                    {copiedBrief ? (
                      <Check className="h-4 w-4" aria-hidden="true" />
                    ) : (
                      <Copy className="h-4 w-4" aria-hidden="true" />
                    )}
                    <span>{copiedBrief ? "Copied brief" : "Copy brief"}</span>
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      <SiteFooter />
    </div>
  );
}
