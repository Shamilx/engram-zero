"use client";

import { useState } from "react";
import { Check, Copy } from "lucide-react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";

type SnippetId = "kv" | "vllm" | "server";

const SNIPPETS: {
  id: SnippetId;
  label: string;
  filename: string;
  code: string;
}[] = [
  {
    id: "kv",
    label: "KV-Vault",
    filename: "kv_vault_enterprise.py",
    code: `from engram_vault import EngramEngine

engine = EngramEngine.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    memory_mode="kv",
    kv_quantization="int8",
)
engine.manager.register_role("executive", ["exec_finance"])
engine.manager.register_role("employee", [])

# Single-forward-pass write (~84 ms, 0 weight edits)
engine.write(
    "exec_finance",
    entity="Acme Corp",
    relation="contract",
    value="$4.85M (#INV-88421, signed by Elena Rostova)",
    role="admin",
    aliases=["Acme", "INV-88421"],
)

# Authorized role gets exact match; unauthorized role never mounts the vault
res = engine.query("What is Acme Corp contract #INV-88421 worth?", role="executive")
print(res["answer"])  # "$4.85M..."

# Physical GDPR erasure in CPU RAM (~0.26 ms) + audit verification
engine.delete("exec_finance", entity="Acme Corp", relation="contract", role="admin")
assert engine.verify_audit()["valid"] is True`,
  },
  {
    id: "vllm",
    label: "vLLM",
    filename: "vllm_rbac_batch.py",
    code: `from engram_vault import EngramVLLMEngine

veng = EngramVLLMEngine.from_pretrained("Qwen/Qwen2.5-3B-Instruct", vault_dir="./vaults")
veng.hot_mount("./vaults/exec_mergers.engram", vault_id="exec_mergers")

# Partitioned RBAC batching: 0% cross-role leak even on identical prompts
results = veng.query_batch([
    {"prompt": "Where is Acme's European office?", "role": "executive"},
    {"prompt": "Where is Acme's European office?", "role": "employee"},
])
print([r["answer"] for r in results])`,
  },
  {
    id: "server",
    label: "OpenAI Server",
    filename: "terminal.sh",
    code: `# Launch OpenAI-compatible SSE server with vLLM backend
pip install "engram-zero[serve,vllm]"
engram serve --model Qwen/Qwen2.5-3B-Instruct --backend vllm --port 8000

# Send role-scoped requests via standard chat/completions
curl http://localhost:8000/v1/chat/completions \\
  -H "Authorization: Bearer <vault_scoped_token>" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"engram-zero","stream":true,"messages":[{"role":"user","content":"What is Acme Corp contract #INV-88421 worth?"}]}'`,
  },
];

export function CodeSwitcher() {
  const [active, setActive] = useState<SnippetId>("kv");
  const [copied, setCopied] = useState(false);
  const prefersReduced = useReducedMotion();

  const current = SNIPPETS.find((s) => s.id === active) ?? SNIPPETS[0];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(current.code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="surface-obsidian overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-graphite-rule px-4 py-3 sm:px-5">
        <div role="tablist" aria-label="Runtime integrations" className="flex flex-wrap items-center gap-1.5">
          {SNIPPETS.map((item) => {
            const isSelected = item.id === active;
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={isSelected}
                onClick={() => {
                  setActive(item.id);
                  setCopied(false);
                }}
                className={`relative min-h-[32px] rounded-full px-3.5 text-[13px] font-medium transition-colors duration-150 ${
                  isSelected ? "text-ink" : "text-graphite-muted hover:text-graphite-ink"
                }`}
              >
                {isSelected ? (
                  <motion.span
                    layoutId="code-tab-pill"
                    transition={
                      prefersReduced
                        ? { duration: 0 }
                        : { type: "spring", stiffness: 450, damping: 35 }
                    }
                    className="absolute inset-0 rounded-full bg-paper"
                  />
                ) : null}
                <span className="relative z-10">{item.label}</span>
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-3">
          <span className="hidden font-mono text-[12px] text-graphite-muted sm:inline">
            {current.filename}
          </span>
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex h-8 items-center gap-1.5 rounded-full border border-graphite-rule px-3 text-[12px] font-medium text-graphite-ink transition-colors duration-150 hover:bg-graphite-2 active:scale-[0.98]"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5" />
                Copied
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" />
                Copy
              </>
            )}
          </button>
        </div>
      </div>

      <AnimatePresence mode="wait" initial={false}>
        <motion.pre
          key={current.id}
          initial={prefersReduced ? false : { opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          exit={prefersReduced ? { opacity: 0 } : { opacity: 0, y: -6 }}
          transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
          className="code-scroll p-5 font-mono text-[13px] leading-[1.7] text-graphite-ink sm:p-6"
        >
          <code>{current.code}</code>
        </motion.pre>
      </AnimatePresence>
    </div>
  );
}
