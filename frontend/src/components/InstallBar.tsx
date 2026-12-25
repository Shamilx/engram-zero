"use client";

import { useState } from "react";
import { Check, Copy } from "lucide-react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";

type InstallTab = "pip" | "agent" | "vllm" | "server";

const TABS: {
  id: InstallTab;
  label: string;
  command: string;
}[] = [
  {
    id: "pip",
    label: "pip",
    command: "pip install engram-zero",
  },
  {
    id: "agent",
    label: "Agent prompt",
    command:
      "Install the latest engram-zero package, attach it to my local Qwen/Llama model, and wire role-isolated write, streaming query, and delete.",
  },
  {
    id: "vllm",
    label: "vLLM",
    command: 'pip install "engram-zero[vllm]"',
  },
  {
    id: "server",
    label: "Server",
    command: 'pip install "engram-zero[serve]" && engram serve --backend vllm',
  },
];

export function InstallBar() {
  const [active, setActive] = useState<InstallTab>("pip");
  const [copied, setCopied] = useState(false);
  const prefersReduced = useReducedMotion();

  const current = TABS.find((t) => t.id === active) ?? TABS[0];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(current.command);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="w-full max-w-[520px] overflow-hidden rounded-2xl border border-rule bg-paper text-left">
      <div className="flex items-center justify-between gap-2 border-b border-rule bg-paper-2 px-4">
        <div role="tablist" aria-label="Install methods" className="flex items-center gap-4 sm:gap-5">
          {TABS.map((tab) => {
            const isSelected = tab.id === active;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={isSelected}
                onClick={() => {
                  setActive(tab.id);
                  setCopied(false);
                }}
                className={`relative py-2.5 text-[12.5px] font-medium transition-colors duration-150 ${
                  isSelected ? "text-ink" : "text-muted hover:text-ink"
                }`}
              >
                <span>{tab.label}</span>
                {isSelected ? (
                  <motion.span
                    layoutId="install-tab-underline"
                    transition={
                      prefersReduced
                        ? { duration: 0 }
                        : { type: "spring", stiffness: 460, damping: 36 }
                    }
                    className="absolute inset-x-0 bottom-0 h-[1.5px] bg-ink"
                  />
                ) : null}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={handleCopy}
          aria-label={copied ? "Copied to clipboard" : `Copy ${current.label} command`}
          className="inline-flex items-center gap-1.5 py-2 text-[12px] font-medium text-muted transition-colors duration-150 hover:text-ink"
        >
          {copied ? (
            <>
              <Check className="h-3.5 w-3.5 text-ink" />
              <span className="text-ink">Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-3.5 w-3.5" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>

      <div className="px-4 py-3.5">
        <AnimatePresence mode="wait" initial={false}>
          <motion.code
            key={current.id}
            initial={prefersReduced ? false : { opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={prefersReduced ? { opacity: 0 } : { opacity: 0, y: -4 }}
            transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
            className="block whitespace-normal break-words font-mono text-[12.5px] leading-relaxed text-ink sm:text-[13px]"
          >
            {active === "agent" ? current.command : `$ ${current.command}`}
          </motion.code>
        </AnimatePresence>
      </div>
    </div>
  );
}
