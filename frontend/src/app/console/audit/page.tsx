"use client";

import { useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Check, Copy, Download, ShieldAlert, ShieldCheck, X } from "lucide-react";
import { api, AuditEntry, ChainStatus } from "@/lib/api";
import { useConsole } from "@/components/ConsoleContext";
import { PrintCode } from "@/components/PrintCode";

type AuditFilter = "ALL" | "WRITE" | "DELETE";

export default function AuditPage() {
  const { online, setStatusBanner } = useConsole();
  const [entries, setEntries] = useState<AuditEntry[]>([]);
  const [chain, setChain] = useState<ChainStatus | null>(null);
  const [filter, setFilter] = useState<AuditFilter>("ALL");
  const [verifying, setVerifying] = useState<boolean>(false);

  const [certData, setCertData] = useState<Record<string, unknown> | null>(null);
  const [certHash, setCertHash] = useState<string | null>(null);
  const [copiedCert, setCopiedCert] = useState<boolean>(false);

  const loadAudit = useCallback(async () => {
    if (!online) return;
    try {
      const res = await api.audit(100);
      setEntries(res.entries);
      setChain(res.chain);
    } catch {
      // handled by offline banner
    }
  }, [online]);

  useEffect(() => {
    loadAudit();
  }, [loadAudit]);

  const handleVerify = async () => {
    if (!online) return;
    setVerifying(true);
    try {
      const res = await api.verifyAudit();
      setChain(res);
      const count = res.total_records ?? res.entries;
      setStatusBanner(
        res.valid
          ? `Hash chain intact: ${count} records verified from genesis to head.`
          : `Hash chain tamper detected at record index ${res.corrupted_index ?? res.broken_at}.`
      );
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Verification failed.");
    } finally {
      setVerifying(false);
    }
  };

  const openCertificatePreview = async (entryHash: string) => {
    try {
      const cert = await api.fetchCertificate(entryHash);
      setCertData(cert);
      setCertHash(entryHash);
      setCopiedCert(false);
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Could not load certificate.");
    }
  };

  const copyCert = async () => {
    if (!certData) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(certData, null, 2));
      setCopiedCert(true);
      setTimeout(() => setCopiedCert(false), 1600);
    } catch {
      setCopiedCert(false);
    }
  };

  const filtered = entries.filter((e) => {
    if (filter === "ALL") return true;
    return e.action.toUpperCase() === filter;
  });

  const recordCount = chain ? chain.total_records ?? chain.entries : 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h1 className="text-2xl font-semibold tracking-[-0.03em] text-ink">
            Cryptographic Audit Log &amp; Proofs
          </h1>
          <p className="mt-1 text-sm text-ink-2">
            Append-only SHA-256 hash-chained ledger. Zero plaintext PII stored in erasure certificates.
          </p>
        </div>
        <code className="rounded-full bg-paper px-3 py-1 font-mono text-xs text-muted ring-1 ring-ink/6">
          GET /v1/audit/verify
        </code>
      </div>

      {/* Integrity Banner */}
      <section className="flex flex-wrap items-center justify-between gap-4 rounded-[24px] bg-paper p-6 shadow-[0_10px_30px_-14px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
        <div>
          {chain ? (
            chain.valid ? (
              <div className="flex items-center gap-2 text-sm font-semibold text-signal">
                <ShieldCheck className="h-5 w-5" aria-hidden="true" />
                <span className="tabular-nums">
                  Chain intact: {recordCount} records verified
                </span>
              </div>
            ) : (
              <div className="flex items-center gap-2 text-sm font-semibold text-ink">
                <ShieldAlert className="h-5 w-5" aria-hidden="true" />
                <span className="tabular-nums">
                  Tamper alert at index {chain.corrupted_index ?? chain.broken_at}
                </span>
              </div>
            )
          ) : (
            <div className="text-sm text-ink-2">Audit chain status unavailable while offline.</div>
          )}

          {chain?.head_hash && (
            <div className="mt-1.5 text-xs text-muted tabular-nums">
              Head digest: <code className="font-mono text-ink">{chain.head_hash}</code>
            </div>
          )}
        </div>

        <button
          type="button"
          disabled={!online || verifying}
          onClick={handleVerify}
          className="h-10 rounded-full bg-ink px-5 text-xs font-medium text-paper hover:bg-ink/85"
        >
          {verifying ? "Verifying…" : "Verify hash chain"}
        </button>
      </section>

      {/* Filter Pills + Table */}
      <section className="rounded-[24px] bg-paper p-6 shadow-[0_10px_30px_-14px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
        <div className="mb-5 inline-flex items-center gap-1 rounded-full bg-paper-2 p-1">
          {(["ALL", "WRITE", "DELETE"] as AuditFilter[]).map((f) => {
            const active = filter === f;
            return (
              <button
                key={f}
                type="button"
                onClick={() => setFilter(f)}
                className={`relative h-8 rounded-full px-3.5 text-xs font-medium transition-colors ${
                  active ? "text-paper" : "text-ink-2 hover:text-ink"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="audit-filter-pill"
                    transition={{ type: "spring", stiffness: 450, damping: 34 }}
                    className="absolute inset-0 rounded-full bg-ink"
                  />
                )}
                <span className="relative z-10">
                  {f === "ALL" ? "All events" : f === "WRITE" ? "Writes" : "Deletions"}
                </span>
              </button>
            );
          })}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[780px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-rule text-muted">
                <th className="py-2.5 pr-3 font-semibold">Seq</th>
                <th className="px-3 py-2.5 font-semibold">Action</th>
                <th className="px-3 py-2.5 font-semibold">Vault</th>
                <th className="px-3 py-2.5 font-semibold">Key SHA-256</th>
                <th className="px-3 py-2.5 text-right font-semibold">Latency ms</th>
                <th className="px-3 py-2.5 font-semibold">Entry hash</th>
                <th className="py-2.5 pl-3 text-right font-semibold">Certificate</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule tabular-nums">
              {filtered.map((entry) => {
                const isDel = entry.action.toUpperCase() === "DELETE";
                return (
                  <tr key={entry.entry_hash}>
                    <td className="py-3 pr-3 text-muted">#{entry.seq}</td>
                    <td className="px-3 py-3">
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                          isDel
                            ? "bg-ink text-paper"
                            : "bg-signal-soft text-signal"
                        }`}
                      >
                        {entry.action}
                      </span>
                    </td>
                    <td className="px-3 py-3">
                      <code className="font-mono text-ink">{entry.vault_id}</code>
                    </td>
                    <td className="px-3 py-3 text-ink-2">
                      <code className="font-mono">{entry.key_hash.slice(0, 14)}…</code>
                    </td>
                    <td className="px-3 py-3 text-right text-ink">
                      {entry.latency_ms.toFixed(4)}
                    </td>
                    <td className="px-3 py-3 text-ink-2">
                      <code className="font-mono">{entry.entry_hash.slice(0, 16)}…</code>
                    </td>
                    <td className="py-3 pl-3 text-right">
                      {isDel ? (
                        <div className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => openCertificatePreview(entry.entry_hash)}
                            className="h-7 rounded-full bg-paper-2 px-3 text-xs font-medium text-ink hover:bg-paper-3"
                          >
                            Inspect
                          </button>
                          <a
                            href={api.certificateUrl(entry.entry_hash)}
                            download
                            className="inline-flex h-7 items-center gap-1 rounded-full bg-ink px-3 text-xs font-medium text-paper hover:bg-ink/85"
                          >
                            <Download className="h-3 w-3" aria-hidden="true" />
                            <span>.json</span>
                          </a>
                        </div>
                      ) : (
                        <span className="text-muted">N/A</span>
                      )}
                    </td>
                  </tr>
                );
              })}
              {filtered.length === 0 && (
                <tr>
                  <td colSpan={7} className="py-8 text-center text-xs text-muted">
                    No matching audit records. Write or delete a fact in the Workspace to populate the hash chain.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Certificate Drawer */}
      <AnimatePresence>
        {certData && certHash && (
          <motion.section
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 8 }}
            transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
            className="overflow-hidden rounded-[24px] bg-paper shadow-[0_14px_40px_-16px_rgba(11,12,15,0.12)] ring-1 ring-ink/10"
          >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-rule bg-paper-2/70 px-6 py-4">
            <div>
              <h2 className="text-sm font-semibold text-ink">
                Physical memory erasure certificate
              </h2>
              <div className="text-xs text-muted tabular-nums">
                Audit hash: <code className="font-mono text-ink">{certHash}</code>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={copyCert}
                className="inline-flex h-8 items-center gap-1.5 rounded-full bg-paper px-3.5 text-xs font-medium text-ink ring-1 ring-ink/10 hover:bg-paper-3"
              >
                {copiedCert ? (
                  <Check className="h-3.5 w-3.5 text-signal" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                <span>{copiedCert ? "Copied" : "Copy JSON"}</span>
              </button>
              <a
                href={api.certificateUrl(certHash)}
                download
                className="inline-flex h-8 items-center gap-1.5 rounded-full bg-ink px-3.5 text-xs font-medium text-paper hover:bg-ink/85"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Download .json</span>
              </a>
              <button
                type="button"
                onClick={() => {
                  setCertData(null);
                  setCertHash(null);
                }}
                aria-label="Close certificate preview"
                className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-paper text-ink ring-1 ring-ink/10 hover:bg-paper-3"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          <PrintCode code={JSON.stringify(certData, null, 2)} lang="json" />
          </motion.section>
        )}
      </AnimatePresence>
    </div>
  );
}
