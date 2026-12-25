"use client";

import { useState } from "react";
import { Check, Copy } from "lucide-react";
import { SiteNav } from "@/components/SiteNav";
import { SiteFooter } from "@/components/SiteFooter";
import { PrintCode } from "@/components/PrintCode";

const DOC_SECTIONS = [
  { id: "install", label: "Installation" },
  { id: "hf-sdk", label: "KV-Vault & HF SDK" },
  { id: "vllm", label: "vLLM Engine" },
  { id: "cli", label: "CLI Reference" },
  { id: "api", label: "OpenAI & REST API" },
];

const CLI_ROWS = [
  {
    name: "engram serve",
    cmd: "engram serve --model /path/to/local-model --backend vllm --offline --port 8000",
    desc: "Starts the OpenAI-compatible server with SSE streaming. Supports --backend (hf|vllm), --quantization (none|4bit|8bit), --offline, --production, --port.",
  },
  {
    name: "engram keygen",
    cmd: 'engram keygen --role executive --label "exec-copilot"',
    desc: "Issues a role-bound API key (evk_...) for employee, executive, or admin and stores only its SHA-256 hash.",
  },
  {
    name: "engram keys",
    cmd: "engram keys",
    desc: "Lists active hashed API keys, their assigned roles, labels, and creation timestamps.",
  },
  {
    name: "engram revoke",
    cmd: "engram revoke --id key_id_here",
    desc: "Revokes an issued API key immediately so subsequent requests cannot mount vaults.",
  },
  {
    name: "engram inspect",
    cmd: "engram inspect --model /path/to/local-model --offline",
    desc: "Prints detected architecture, hidden size, hook layer, SHA-256 model fingerprint, and calibration settings.",
  },
  {
    name: "engram migrate",
    cmd: "engram migrate --from ./vaults/exec.engram --target /path/to/new-model",
    desc: "Migrates saved vault facts to a newer checkpoint and updates the Model Fingerprint Guard.",
  },
  {
    name: "engram bench",
    cmd: "engram bench --facts 200 --buckets 4096",
    desc: "Benchmarks Sparse v2 .engram disk footprint, lookup speed, and physical deletion latency.",
  },
  {
    name: "engram stress",
    cmd: "engram stress --model /path/to/local-model --facts 200 --buckets 4096 --mode instant --offline",
    desc: "Runs 200-fact scaling stress tests and outputs benchmarks/stress_report.json.",
  },
];

const API_ROWS: { method: "POST" | "GET" | "DELETE"; path: string; desc: string }[] = [
  {
    method: "POST",
    path: "/v1/chat/completions",
    desc: "Drop-in OpenAI-compatible chat endpoint supporting SSE streaming (stream: true) and role-isolated vault traces.",
  },
  {
    method: "POST",
    path: "/v1/memory/write",
    desc: "Writes or updates a fact in a vault (vault_id, entity, relation, value, optional aliases, mode).",
  },
  {
    method: "DELETE",
    path: "/v1/memory/delete",
    desc: "Zeroes the RAM slice in under 0.2 ms and appends a zero-PII DELETE record to the audit chain.",
  },
  {
    method: "POST",
    path: "/v1/ingest/extract",
    desc: "Extracts structured entity facts from local text or PDFs using your offline model.",
  },
  {
    method: "POST",
    path: "/v1/ingest/sync",
    desc: "Idempotent webhook and CRM sync returning added, updated, deleted, and skipped counts.",
  },
  {
    method: "GET",
    path: "/v1/audit/verify",
    desc: "Recomputes the SHA-256 hash chain from genesis to head.",
  },
  {
    method: "GET",
    path: "/v1/audit/certificate/{hash}",
    desc: "Exports a verifiable zero-PII JSON physical erasure certificate.",
  },
];

function CodePanel({
  filename,
  lang,
  code,
}: {
  filename: string;
  lang: "python" | "bash";
  code: string;
}) {
  const [copied, setCopied] = useState(false);

  const onCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="cut mt-5 overflow-hidden">
      <div className="flex items-center justify-between border-b border-rule bg-paper-2 px-4 py-2.5">
        <code className="font-mono text-xs text-muted">{filename}</code>
        <button type="button" onClick={onCopy} className="key key--sm">
          {copied ? (
            <Check className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
          ) : (
            <Copy className="h-3.5 w-3.5" aria-hidden="true" />
          )}
          <span>{copied ? "Copied" : "Copy"}</span>
        </button>
      </div>
      <PrintCode code={code} lang={lang} />
    </div>
  );
}

export default function DocsPage() {
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null);

  const copyCli = async (cmd: string) => {
    try {
      await navigator.clipboard.writeText(cmd);
      setCopiedCmd(cmd);
      setTimeout(() => setCopiedCmd(null), 1500);
    } catch {
      setCopiedCmd(null);
    }
  };

  return (
    <div className="min-h-screen bg-paper text-ink">
      <SiteNav />

      <div className="mx-auto max-w-[1360px] px-4 pt-12 pb-12 sm:px-6 lg:px-8">
        <header className="max-w-[64ch] border-b border-rule pb-10">
          <h1 className="text-[clamp(2.4rem,4.5vw,3.75rem)] leading-[1.03] text-ink">
            Documentation (v0.3.2)
          </h1>
          <p className="mt-4 text-base leading-relaxed text-ink-2 sm:text-[17px]">
            Install engram-zero for HuggingFace, vLLM, or the local OpenAI server.
          </p>
        </header>

        <div className="mt-12 grid grid-cols-1 gap-12 lg:grid-cols-[220px_minmax(0,1fr)]">
          <aside className="lg:sticky lg:top-[84px] lg:self-start">
            <nav aria-label="Documentation sections" className="border-l border-rule pl-4">
              <div className="font-display text-xs font-medium text-muted">On this page</div>
              <ul className="mt-3 space-y-2 text-sm">
                {DOC_SECTIONS.map((sec) => (
                  <li key={sec.id}>
                    <a
                      href={`#${sec.id}`}
                      className="block py-1 text-ink-2 transition-colors hover:text-accent-deep"
                    >
                      {sec.label}
                    </a>
                  </li>
                ))}
              </ul>
            </nav>
          </aside>

          <main className="min-w-0 space-y-16">
            {/* 1. Installation */}
            <section id="install" className="scroll-mt-24">
              <h2 className="text-[clamp(1.65rem,2.8vw,2.25rem)] leading-[1.1] text-ink">
                Installation and optional extras
              </h2>
              <p className="mt-2 max-w-[65ch] text-base text-ink-2">
                Requires Python 3.10+ and PyTorch. Install only the extras your deployment needs.
              </p>
              <CodePanel
                filename="install.sh"
                lang="bash"
                code={`# Core HuggingFace SDK
pip install engram-zero

# OpenAI-compatible local server + SSE streaming
pip install "engram-zero[serve]"

# 4-bit and 8-bit quantization support
pip install "engram-zero[quant]"

# vLLM production backend with hot-mount and RBAC batching
pip install "engram-zero[vllm]"`}
              />
            </section>

            {/* 2. KV-Vault & HuggingFace SDK */}
            <section id="hf-sdk" className="scroll-mt-24 border-t border-rule pt-12">
              <h2 className="text-[clamp(1.65rem,2.8vw,2.25rem)] leading-[1.1] text-ink">
                KV-Vault SDK: exact-match writes, RBAC, and streaming
              </h2>
              <p className="mt-2 max-w-[65ch] text-base text-ink-2">
                Use <code className="font-mono text-sm text-ink">memory_mode=&quot;kv&quot;</code> for single-pass exact-match writes (numbers, names, IDs, dates) or <code className="font-mono text-sm text-ink">memory_mode=&quot;latent&quot;</code> for ultra-compact Layer L//3 residual vaults.
              </p>
              <CodePanel
                filename="kv_vault_quickstart.py"
                lang="python"
                code={`from engram_vault import EngramEngine

engine = EngramEngine.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    memory_mode="kv",        # "kv" (exact-match) or "latent"
    kv_quantization="int8",  # "int8" or "fp16"
    vault_dir="./vaults",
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

# Role-isolated streaming query
for evt in engine.query_stream("What is Acme Corp contract #INV-88421 worth?", role="executive"):
    if evt["event"] == "delta":
        print(evt["content"], end="", flush=True)

# Employee session never mounts exec_finance (0% cross-role leak)
emp_res = engine.query("What is Acme Corp contract #INV-88421 worth?", role="employee")

# Permanent CPU RAM erasure (~0.26 ms) + SHA-256 audit verification
receipt = engine.delete("exec_vault", "Helios", "hq", role="admin")
print(receipt["erasure_latency_ms"])`}
              />
            </section>

            {/* 3. vLLM Engine */}
            <section id="vllm" className="scroll-mt-24 border-t border-rule pt-12">
              <h2 className="text-[clamp(1.65rem,2.8vw,2.25rem)] leading-[1.1] text-ink">
                vLLM production engine
              </h2>
              <p className="mt-2 max-w-[65ch] text-base text-ink-2">
                <code className="font-mono text-sm text-ink">EngramVLLMEngine</code> hot-mounts updated <code className="font-mono text-sm text-ink">.engram</code> files with zero server downtime and enforces per-request RBAC inside concurrent batches.
              </p>
              <CodePanel
                filename="vllm_server.py"
                lang="python"
                code={`from engram_vault import EngramVLLMEngine

engine = EngramVLLMEngine(
    model="/path/to/local-model",
    vault_dir="./vaults",
)

# Zero-downtime hot-mount of a new or updated .engram vault
engine.mount_vault("exec_vault", "./vaults/exec_vault.engram")

# Run mixed-role requests safely in the same concurrent batch
results = engine.generate_batch([
    {"prompt": "Which country is Helios HQ in?", "role": "executive"},
    {"prompt": "Which country is Helios HQ in?", "role": "employee"},
])`}
              />
            </section>

            {/* 4. CLI Reference */}
            <section id="cli" className="scroll-mt-24 border-t border-rule pt-12">
              <h2 className="text-[clamp(1.65rem,2.8vw,2.25rem)] leading-[1.1] text-ink">
                CLI reference
              </h2>
              <p className="mt-2 max-w-[65ch] text-base text-ink-2">
                All server, key management, migration, and benchmark commands work offline.
              </p>

              <div className="mt-6 overflow-x-auto">
                <table className="w-full min-w-[600px] border-collapse text-left text-sm">
                  <thead>
                    <tr className="border-b border-rule-2 font-display text-sm font-medium text-muted">
                      <th className="py-3 pr-4">Command</th>
                      <th className="px-4 py-3">Purpose and flags</th>
                      <th className="py-3 pl-4 text-right">Example</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule">
                    {CLI_ROWS.map((item) => (
                      <tr key={item.name} className="hover:bg-paper-2">
                        <td className="py-4 pr-4 whitespace-nowrap align-top">
                          <code className="font-mono text-xs font-semibold text-ink">
                            {item.name}
                          </code>
                        </td>
                        <td className="px-4 py-4 text-ink-2">{item.desc}</td>
                        <td className="py-4 pl-4 text-right align-top">
                          <button
                            type="button"
                            onClick={() => copyCli(item.cmd)}
                            aria-label={`Copy ${item.name} command`}
                            className="key key--sm"
                          >
                            {copiedCmd === item.cmd ? (
                              <Check className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
                            ) : (
                              <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                            )}
                            <span>{copiedCmd === item.cmd ? "Copied" : "Copy"}</span>
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            {/* 5. REST & OpenAI API */}
            <section id="api" className="scroll-mt-24 border-t border-rule pt-12">
              <h2 className="text-[clamp(1.65rem,2.8vw,2.25rem)] leading-[1.1] text-ink">
                OpenAI and REST API
              </h2>
              <p className="mt-2 max-w-[65ch] text-base text-ink-2">
                Pass <code className="font-mono text-sm text-ink">X-API-Key</code> on every request when running with <code className="font-mono text-sm text-ink">--production</code>.
              </p>

              <div className="mt-6 overflow-x-auto">
                <table className="w-full min-w-[600px] border-collapse text-left text-sm">
                  <thead>
                    <tr className="border-b border-rule-2 font-display text-sm font-medium text-muted">
                      <th className="py-3 pr-4">Endpoint</th>
                      <th className="py-3 pl-4">Description</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule">
                    {API_ROWS.map((ep) => (
                      <tr key={ep.path} className="hover:bg-paper-2">
                        <td className="py-4 pr-4 whitespace-nowrap align-top">
                          <span
                            className={`mr-2 inline-block rounded px-2 py-0.5 font-mono text-xs font-medium ${
                              ep.method === "POST"
                                ? "bg-accent-wash text-accent-deep"
                                : ep.method === "DELETE"
                                ? "bg-danger-wash text-danger"
                                : "bg-paper-2 text-ink"
                            }`}
                          >
                            {ep.method}
                          </span>
                          <code className="font-mono text-xs text-ink">{ep.path}</code>
                        </td>
                        <td className="py-4 pl-4 text-ink-2">{ep.desc}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </main>
        </div>
      </div>

      <SiteFooter />
    </div>
  );
}
