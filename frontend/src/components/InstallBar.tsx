"use client";

import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Check, Copy, Sparkles, Terminal } from "lucide-react";

type InstallTab = "pip" | "agent" | "cli";

const MODES: Record<
  InstallTab,
  { label: string; prefix: string; text: string; note: string }
> = {
  pip: {
    label: "pip",
    prefix: "$",
    text: "pip install engram-zero",
    note: "Python 3.10+ · Works with local open-weights models",
  },
  agent: {
    label: "Agent prompt",
    prefix: "›",
    text: "Install engram-zero, connect it to my local HuggingFace model, and add live write, role-isolated query, and instant delete to my app.",
    note: "Paste into Cursor, Antigravity, or Claude Code",
  },
  cli: {
    label: "Local server",
    prefix: "$",
    text: "engram serve --model /path/to/local-model --offline --port 8000",
    note: "Local OpenAI-compatible API · no external calls",
  },
};

export function InstallBar({ className = "" }: { className?: string }) {
  const [tab, setTab] = useState<InstallTab>("pip");
  const [copied, setCopied] = useState(false);

  const current = MODES[tab];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(current.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div
      className={`w-full max-w-[660px] rounded-[20px] border border-ink/10 bg-paper p-2 shadow-[0_18px_45px_-16px_rgba(12,13,16,0.12)] ${className}`}
    >
      {/* Top Pill Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-1.5 pt-1 pb-2">
        <div
          role="tablist"
          aria-label="Installation method"
          className="inline-flex items-center gap-1 rounded-full bg-paper-2 p-1"
        >
          {(Object.keys(MODES) as InstallTab[]).map((key) => {
            const active = tab === key;
            return (
              <button
                key={key}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => {
                  setTab(key);
                  setCopied(false);
                }}
                className={`relative inline-flex h-7 items-center gap-1.5 whitespace-nowrap rounded-full px-3 text-xs font-medium transition-colors duration-150 ${
                  active ? "text-paper" : "text-ink-2 hover:text-ink"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="install-bar-pill"
                    transition={{ type: "spring", stiffness: 460, damping: 34 }}
                    className="absolute inset-0 rounded-full bg-ink"
                  />
                )}
                <span className="relative z-10 inline-flex items-center gap-1.5">
                  {key === "agent" ? (
                    <Sparkles className="h-3 w-3" aria-hidden="true" />
                  ) : (
                    <Terminal className="h-3 w-3" aria-hidden="true" />
                  )}
                  {MODES[key].label}
                </span>
              </button>
            );
          })}
        </div>

        <span className="hidden pr-1 text-[11px] text-muted sm:inline">
          {current.note}
        </span>
      </div>

      {/* Tactile Command Well */}
      <div className="flex items-center justify-between gap-3 rounded-[14px] bg-paper-2/85 px-4 py-3">
        <AnimatePresence mode="wait">
          <motion.div
            key={tab}
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.14 }}
            className="flex min-w-0 flex-1 items-start gap-2.5 overflow-x-auto text-left"
          >
            <span
              aria-hidden="true"
              className="mt-[1px] shrink-0 font-mono text-sm font-semibold text-signal"
            >
              {current.prefix}
            </span>
            <code
              className={`font-mono text-[13px] leading-relaxed text-ink ${
                tab === "agent" ? "whitespace-normal" : "whitespace-nowrap"
              }`}
            >
              {current.text}
            </code>
          </motion.div>
        </AnimatePresence>

        <button
          type="button"
          onClick={handleCopy}
          aria-label={`Copy ${current.label}`}
          className={`inline-flex h-9 shrink-0 items-center gap-1.5 rounded-full px-4 text-xs font-medium transition-colors duration-150 ${
            copied
              ? "bg-signal text-signal-ink"
              : "bg-ink text-paper hover:bg-ink/85"
          }`}
        >
          {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
          <span>{copied ? "Copied" : "Copy"}</span>
        </button>
      </div>
    </div>
  );
}
