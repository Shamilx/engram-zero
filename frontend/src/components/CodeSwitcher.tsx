"use client";

import { useState } from "react";
import { motion } from "framer-motion";
import { Check, Copy } from "lucide-react";
import { PrintCode } from "@/components/PrintCode";

type TabKey = "python" | "cli" | "api";

const CODE_TABS: Record<
  TabKey,
  { label: string; filename: string; lang: "python" | "bash"; code: string }
> = {
  python: {
    label: "Python SDK",
    filename: "quickstart.py",
    lang: "python",
    code: `from engram_vault import EngramEngine

# Attach to any local open-weights model (Qwen, Llama, Mistral, Gemma, Phi)
engine = EngramEngine.from_pretrained("/path/to/local-model", offline=True)
engine.write("exec_vault", "EntityA", "jurisdiction", "Switzerland", mode="balanced")

# Ask as a specific role (no extra prompt tokens)
res = engine.query("What currency is used in EntityA's jurisdiction?", role="executive")

# Delete permanently + log verifiable audit receipt (0.086 ms)
engine.delete("exec_vault", "EntityA", "jurisdiction", role="admin")`,
  },
  cli: {
    label: "Local server",
    filename: "terminal",
    lang: "bash",
    code: `pip install "engram-zero[serve]"
engram keygen --role executive --label "internal-copilot"

engram serve \\
  --model /path/to/local-model \\
  --quantization 4bit \\
  --offline \\
  --port 8000`,
  },
  api: {
    label: "OpenAI API",
    filename: "request.sh",
    lang: "bash",
    code: `curl -X POST http://localhost:8000/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "X-API-Key: evk_your_role_key" \\
  -d '{
    "messages": [
      {"role": "user", "content": "Your direct or multi-hop query"}
    ],
    "max_tokens": 32
  }'`,
  },
};

export function CodeSwitcher() {
  const [active, setActive] = useState<TabKey>("python");
  const [copied, setCopied] = useState(false);

  const current = CODE_TABS[active];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(current.code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="overflow-hidden rounded-[24px] border border-ink/10 bg-paper shadow-[0_18px_50px_-20px_rgba(12,13,16,0.1)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-rule bg-paper-2/80 px-4 py-3 sm:px-5">
        <div
          role="tablist"
          aria-label="Integration examples"
          className="inline-flex flex-wrap items-center gap-1 rounded-full bg-paper p-1 shadow-[inset_0_0_0_1px_rgba(12,13,16,0.06)]"
        >
          {(Object.keys(CODE_TABS) as TabKey[]).map((key) => {
            const isSelected = active === key;
            return (
              <button
                key={key}
                type="button"
                role="tab"
                aria-selected={isSelected}
                onClick={() => {
                  setActive(key);
                  setCopied(false);
                }}
                className={`relative h-8 whitespace-nowrap rounded-full px-3.5 text-xs font-medium transition-colors duration-150 ${
                  isSelected ? "text-paper" : "text-ink-2 hover:text-ink"
                }`}
              >
                {isSelected && (
                  <motion.span
                    layoutId="code-switcher-pill"
                    transition={{ type: "spring", stiffness: 450, damping: 34 }}
                    className="absolute inset-0 rounded-full bg-ink"
                  />
                )}
                <span className="relative z-10">{CODE_TABS[key].label}</span>
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-3">
          <code className="hidden font-mono text-xs text-muted sm:inline">
            {current.filename}
          </code>
          <button
            type="button"
            onClick={handleCopy}
            className={`inline-flex h-8 items-center gap-1.5 rounded-full px-3.5 text-xs font-medium transition-colors duration-150 ${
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

      <PrintCode code={current.code} lang={current.lang} />
    </div>
  );
}
