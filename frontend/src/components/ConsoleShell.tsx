"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { motion } from "framer-motion";
import {
  Check,
  Copy,
  Database,
  Menu,
  RefreshCw,
  Scale,
  ShieldCheck,
  Upload,
  X,
} from "lucide-react";
import { useConsole } from "@/components/ConsoleContext";
import { BrandMark } from "@/components/BrandMark";

const RAIL_ITEMS = [
  { href: "/console", label: "Vaults & Chat", icon: Database },
  { href: "/console/arena", label: "Engram vs. RAG", icon: Scale },
  { href: "/console/ingest", label: "Document Ingest", icon: Upload },
  { href: "/console/audit", label: "Audit & Proofs", icon: ShieldCheck },
];

const START_CMD = "engram serve --model /path/to/local-model --offline";

export function ConsoleShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const {
    health,
    online,
    loadingHealth,
    totalRamMb,
    seeding,
    statusBanner,
    seedYcDemo,
    refreshAll,
  } = useConsole();
  const [railOpen, setRailOpen] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState(false);

  const copyCmd = async () => {
    try {
      await navigator.clipboard.writeText(START_CMD);
      setCopiedCmd(true);
      setTimeout(() => setCopiedCmd(false), 1600);
    } catch {
      setCopiedCmd(false);
    }
  };

  return (
    <div className="min-h-screen bg-paper-2 text-ink">
      {/* Persistent Top Air-Gapped Telemetry Bar */}
      <header className="sticky top-0 z-[300] border-b border-rule bg-paper/85 backdrop-blur-xl">
        <div className="mx-auto flex min-h-[60px] max-w-[1520px] flex-wrap items-center justify-between gap-3 px-4 py-2 lg:px-6">
          <div className="flex items-center gap-4">
            <button
              type="button"
              onClick={() => setRailOpen((v) => !v)}
              aria-label={railOpen ? "Close console navigation" : "Open console navigation"}
              aria-expanded={railOpen}
              className="inline-flex h-9 w-9 items-center justify-center rounded-full bg-paper-2 text-ink lg:hidden"
            >
              {railOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </button>

            <Link
              href="/"
              aria-label="Engram Zero home"
              className="flex items-center gap-2.5 whitespace-nowrap text-sm font-semibold tracking-[-0.02em] text-ink"
            >
              <BrandMark size={25} />
              <span>Engram Zero</span>
            </Link>

            <div
              role="status"
              className={`flex items-center gap-2 rounded-full px-3 py-1 text-xs font-medium ${
                online
                  ? "bg-signal-soft text-signal"
                  : "bg-paper-2 text-ink-2"
              }`}
            >
              <span className="relative flex h-2 w-2" aria-hidden="true">
                {online && (
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-signal opacity-60" />
                )}
                <span
                  className={`relative inline-flex h-2 w-2 rounded-full ${
                    online ? "bg-signal" : "bg-muted"
                  }`}
                />
              </span>
              <span>
                {loadingHealth ? "Checking…" : online ? "Engine online" : "Backend offline"}
              </span>
            </div>

            {health && online && (
              <div className="hidden flex-wrap items-center gap-3 text-xs text-ink-2 tabular-nums xl:flex">
                <code className="rounded-full bg-paper-2 px-3 py-1 font-mono text-ink">
                  {health.model_id}
                </code>
                <span>{health.device}</span>
                <span>L{health.hook_layer}</span>
                <span>{totalRamMb.toFixed(1)} MB RAM</span>
                <span className="rounded-full bg-signal-soft px-2.5 py-0.5 font-medium text-signal">
                  Air-gapped
                </span>
              </div>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => refreshAll()}
              className="inline-flex h-9 items-center gap-1.5 rounded-full bg-paper-2 px-3.5 text-xs font-medium text-ink transition-colors hover:bg-paper-3"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Refresh</span>
            </button>
            <button
              type="button"
              disabled={!online || seeding}
              onClick={seedYcDemo}
              className="inline-flex h-9 items-center whitespace-nowrap rounded-full bg-ink px-4 text-xs font-medium text-paper transition-colors hover:bg-ink/85"
            >
              {seeding ? "Seeding…" : "Seed demo vaults"}
            </button>
          </div>
        </div>
      </header>

      <div className="mx-auto flex max-w-[1520px] gap-6 px-4 py-6 lg:px-6">
        {/* Left Navigation Rail */}
        <aside
          className={`${
            railOpen ? "block" : "hidden"
          } fixed inset-y-[61px] left-0 z-[200] w-[240px] shrink-0 bg-paper-2 p-4 lg:static lg:block lg:w-[220px] lg:p-0`}
        >
          <div className="rounded-[24px] bg-paper p-3 shadow-[0_10px_30px_-14px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
            <nav aria-label="Console sections" className="flex flex-col gap-1">
              {RAIL_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = pathname === item.href;
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    onClick={() => setRailOpen(false)}
                    className={`relative flex h-10 items-center gap-2.5 rounded-2xl px-3.5 text-sm transition-colors duration-150 ${
                      active
                        ? "font-medium text-paper"
                        : "text-ink-2 hover:bg-paper-2 hover:text-ink"
                    }`}
                  >
                    {active && (
                      <motion.span
                        layoutId="console-rail-pill"
                        transition={{ type: "spring", stiffness: 450, damping: 34 }}
                        className="absolute inset-0 rounded-2xl bg-ink"
                      />
                    )}
                    <Icon
                      className={`relative z-10 h-4 w-4 shrink-0 ${active ? "text-[#10B981]" : ""}`}
                      aria-hidden="true"
                    />
                    <span className="relative z-10 whitespace-nowrap">{item.label}</span>
                  </Link>
                );
              })}
            </nav>

            <div className="mt-5 border-t border-rule pt-4 px-2 text-xs text-ink-2">
              <div className="font-semibold text-muted">Site</div>
              <div className="mt-2 flex flex-col gap-1.5">
                <Link href="/" className="hover:text-ink">
                  Overview
                </Link>
                <Link href="/benchmarks" className="hover:text-ink">
                  Benchmarks
                </Link>
                <Link href="/security" className="hover:text-ink">
                  Security
                </Link>
                <Link href="/docs" className="hover:text-ink">
                  Docs
                </Link>
              </div>
            </div>
          </div>
        </aside>

        {/* Main Console Workspace */}
        <main className="min-w-0 flex-1">
          {!loadingHealth && !online && (
            <div
              role="alert"
              className="mb-6 rounded-[24px] bg-[#0B0C0F] p-5 text-paper shadow-[0_18px_48px_-18px_rgba(11,12,15,0.28)]"
            >
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-sm font-semibold text-paper">
                    Local Engram Zero backend is offline
                  </div>
                  <p className="mt-1 text-xs text-paper/70">
                    Start your local frozen-model engine to execute live RAM writes, multi-hop queries, RAG Arena comparisons, and physical deletion.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={copyCmd}
                  className="inline-flex h-9 items-center gap-1.5 rounded-full bg-paper px-4 text-xs font-medium text-ink hover:bg-paper-2"
                >
                  {copiedCmd ? (
                    <Check className="h-3.5 w-3.5 text-signal" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" />
                  )}
                  <span>{copiedCmd ? "Copied command" : "Copy command"}</span>
                </button>
              </div>
              <pre className="mt-3 overflow-x-auto rounded-2xl bg-paper/10 px-4 py-2.5 font-mono text-xs text-[#10B981]">
                <code>{START_CMD}</code>
              </pre>
            </div>
          )}

          {statusBanner && (
            <div
              role="status"
              className="mb-6 rounded-2xl bg-signal-soft px-4 py-3 text-xs font-medium text-signal ring-1 ring-signal/20"
            >
              <code className="font-mono">{statusBanner}</code>
            </div>
          )}

          {children}
        </main>
      </div>
    </div>
  );
}
