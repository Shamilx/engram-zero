"use client";

import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { Check, Copy } from "lucide-react";
import { SiteNav } from "@/components/SiteNav";
import { SiteFooter } from "@/components/SiteFooter";
import { InstallBar } from "@/components/InstallBar";
import { PrintCode } from "@/components/PrintCode";
import { AppleReveal } from "@/components/AppleReveal";

const DOC_SECTIONS = [
  { id: "quickstart", num: "01", label: "Quickstart & SDK" },
  { id: "server", num: "02", label: "Offline server" },
  { id: "cli", num: "03", label: "CLI reference" },
  { id: "api", num: "04", label: "REST & OpenAI API" },
  { id: "compatibility", num: "05", label: "Model compatibility" },
];

const CLI_ROWS = [
  {
    cmd: "engram serve --model /path/to/local-model --offline",
    name: "engram serve",
    desc: "Starts the local OpenAI-compatible vault server. Flags: --model, --quantization (none|4bit|8bit), --offline, --production, --port.",
  },
  {
    cmd: "engram inspect --model /path/to/local-model --offline",
    name: "engram inspect",
    desc: "Prints detected layer structure, hidden size, L/3 hook layer, SHA-256 model fingerprint, and calibration ratio.",
  },
  {
    cmd: "engram migrate --from ./vaults/exec.engram --target /path/to/new-model",
    name: "engram migrate",
    desc: "Transfers your saved vault facts onto a newer model automatically and updates the compatibility lock.",
  },
  {
    cmd: "engram bench --facts 200 --buckets 4096",
    name: "engram bench",
    desc: "Measures sparse .engram disk size, lookup speed, and sub-millisecond deletion latency locally.",
  },
  {
    cmd: "engram stress --model /path/to/local-model --facts 200 --buckets 4096 --mode instant --offline",
    name: "engram stress",
    desc: "Runs high-occupancy scaling tests and saves benchmarks/stress_report.json.",
  },
  {
    cmd: 'engram keygen --role executive --label "internal-agent"',
    name: "engram keygen",
    desc: "Issues a role-bound API key (evk_...) for employee, executive, or admin and stores only its SHA-256 hash.",
  },
];

const API_ROWS: { method: "POST" | "GET" | "DELETE"; path: string; desc: string }[] = [
  {
    method: "POST",
    path: "/v1/chat/completions",
    desc: "Drop-in OpenAI-compatible chat endpoint returning vault trace metadata.",
  },
  {
    method: "POST",
    path: "/v1/memory/write",
    desc: "Save or update a fact in a vault (vault_id, entity, relation, value, mode).",
  },
  {
    method: "DELETE",
    path: "/v1/memory/delete",
    desc: "Wipes the stored record to zero and logs an immutable DELETE audit entry.",
  },
  {
    method: "POST",
    path: "/v1/ingest/extract",
    desc: "Extracts structured facts from internal memos or PDFs offline using your local model.",
  },
  {
    method: "POST",
    path: "/v1/ingest/sync",
    desc: "Idempotent CRM/webhook sync returning added, updated, deleted, and skipped counts.",
  },
  {
    method: "POST",
    path: "/v1/arena/compare",
    desc: "Runs Engram Zero vs. In-Context RAG side by side on the same loaded model.",
  },
  {
    method: "GET",
    path: "/v1/audit/verify",
    desc: "Recomputes the entire SHA-256 audit hash chain from genesis to head.",
  },
  {
    method: "GET",
    path: "/v1/audit/certificate/{hash}",
    desc: "Downloads a verifiable, zero-PII JSON deletion certificate.",
  },
];

function CodeBlock({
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
    <div className="mt-5 overflow-hidden rounded-[22px] bg-paper shadow-[0_10px_30px_-14px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
      <div className="flex items-center justify-between border-b border-rule bg-paper-2/70 px-5 py-2.5">
        <code className="font-mono text-xs text-muted">{filename}</code>
        <button
          type="button"
          onClick={onCopy}
          className={`inline-flex h-7 items-center gap-1.5 rounded-full px-3 text-xs font-medium transition-colors ${
            copied
              ? "bg-signal text-signal-ink"
              : "bg-ink text-paper hover:bg-ink/85"
          }`}
        >
          {copied ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
          <span>{copied ? "Copied" : "Copy"}</span>
        </button>
      </div>
      <PrintCode code={code} lang={lang} />
    </div>
  );
}

export default function DocsPage() {
  const [activeId, setActiveId] = useState<string>("quickstart");
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null);

  useEffect(() => {
    const elements = DOC_SECTIONS.map((s) => document.getElementById(s.id)).filter(
      (el): el is HTMLElement => el !== null
    );
    if (elements.length === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length > 0 && visible[0].target.id) {
          setActiveId(visible[0].target.id);
        }
      },
      { rootMargin: "-18% 0px -60% 0px", threshold: 0.05 }
    );

    elements.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, []);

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
    <div className="min-h-screen bg-paper-2 text-ink">
      <div className="progress-spine" aria-hidden="true" />
      <SiteNav />

      {/* Centered Cinematic Header */}
      <header className="mx-auto max-w-[1280px] px-4 pt-14 pb-10 sm:px-6 lg:px-8">
        <div className="mx-auto flex max-w-[820px] flex-col items-center text-center">
          <h1 className="text-[clamp(2.8rem,6.2vw,5rem)] font-semibold leading-[0.97] tracking-[-0.048em] text-ink">
            Documentation.{" "}
            <span className="text-muted">SDK, CLI, and REST API.</span>
          </h1>
          <p className="mt-4 max-w-[54ch] text-base leading-relaxed text-ink-2 sm:text-[18px]">
            Attach Engram Zero to any frozen HuggingFace CausalLM in Python or serve an OpenAI-compatible local endpoint.
          </p>
          <div className="mt-8 flex w-full justify-center">
            <InstallBar />
          </div>
        </div>
      </header>

      <div className="mx-auto grid max-w-[1280px] grid-cols-1 gap-10 px-4 pt-6 pb-16 sm:px-6 lg:grid-cols-[240px_minmax(0,1fr)] lg:px-8">
        {/* Sticky Scroll-Spy Rail */}
        <aside className="lg:sticky lg:top-[96px] lg:self-start">
          <div className="rounded-[26px] bg-paper p-4 shadow-[0_12px_36px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
            <div className="px-3 pb-2 text-xs font-semibold text-muted">Chapters</div>
            <nav aria-label="Documentation sections" className="flex flex-col gap-1">
              {DOC_SECTIONS.map((sec) => {
                const active = activeId === sec.id;
                return (
                  <a
                    key={sec.id}
                    href={`#${sec.id}`}
                    onClick={() => setActiveId(sec.id)}
                    className={`relative flex items-center gap-2.5 rounded-2xl px-3 py-2.5 text-sm transition-colors duration-150 ${
                      active ? "font-medium text-paper" : "text-ink-2 hover:bg-paper-2 hover:text-ink"
                    }`}
                  >
                    {active && (
                      <motion.span
                        layoutId="docs-toc-pill"
                        transition={{ type: "spring", stiffness: 450, damping: 34 }}
                        className="absolute inset-0 rounded-2xl bg-ink"
                      />
                    )}
                    <span
                      className={`relative z-10 font-mono text-[11px] font-semibold tabular-nums ${
                        active ? "text-[#10B981]" : "text-muted"
                      }`}
                    >
                      {sec.num}
                    </span>
                    <span className="relative z-10">{sec.label}</span>
                  </a>
                );
              })}
            </nav>
          </div>
        </aside>

        <main className="min-w-0 space-y-10">
          <AppleReveal>
            <section
              id="quickstart"
              className="scroll-mt-24 rounded-[28px] bg-paper p-7 shadow-[0_14px_40px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6 sm:p-9"
            >
              <span className="font-mono text-xs font-semibold text-signal">01</span>
              <h2 className="mt-1.5 text-2xl font-semibold tracking-[-0.03em] text-ink sm:text-3xl">
                Installation and 3-line Python quickstart
              </h2>
              <p className="mt-2 text-sm leading-relaxed text-ink-2">
                Install into a Python 3.10+ environment with PyTorch and HuggingFace Transformers.
              </p>
              <CodeBlock
                filename="install.sh"
                lang="bash"
                code={`pip install engram-zero
# Optional: server, PDF ingestion, & 4-bit/8-bit local GPU mode
pip install "engram-zero[serve,quant]" pypdf`}
              />
              <CodeBlock
                filename="sdk_example.py"
                lang="python"
                code={`from engram_vault import EngramEngine

engine = EngramEngine.from_pretrained(
    "/path/to/local-model",
    quantization="none",  # or "4bit" / "8bit"
    offline=True,
    vault_dir="./vaults",
)

engine.write("exec_vault", "EntityA", "jurisdiction", "Switzerland", mode="balanced")

exec_ans = engine.query("What currency is used in EntityA's jurisdiction?", role="executive")
emp_ans  = engine.query("What currency is used in EntityA's jurisdiction?", role="employee")

receipt = engine.delete("exec_vault", "EntityA", "jurisdiction", role="admin")
print(receipt["erase_ms"])`}
              />
            </section>
          </AppleReveal>

          <AppleReveal>
            <section
              id="server"
              className="scroll-mt-24 rounded-[28px] bg-paper p-7 shadow-[0_14px_40px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6 sm:p-9"
            >
              <span className="font-mono text-xs font-semibold text-signal">02</span>
              <h2 className="mt-1.5 text-2xl font-semibold tracking-[-0.03em] text-ink sm:text-3xl">
                Air-gapped server deployment
              </h2>
              <p className="mt-2 text-sm leading-relaxed text-ink-2">
                Launch with local model weights. Pass <code className="font-mono text-xs text-ink">--production</code> to enforce hashed role-bound API keys on every request.
              </p>
              <CodeBlock
                filename="airgap_deploy.sh"
                lang="bash"
                code={`engram keygen --role executive --label "exec-copilot"
engram keygen --role employee  --label "support-desk"

export HF_HUB_OFFLINE=1
export ENGRAM_VAULT_KEY="your-32-byte-secret-passphrase"

engram serve \\
  --model /path/to/local-model \\
  --quantization 4bit \\
  --offline \\
  --production \\
  --host 0.0.0.0 \\
  --port 8000`}
              />
            </section>
          </AppleReveal>

          <AppleReveal>
            <section
              id="cli"
              className="scroll-mt-24 rounded-[28px] bg-paper p-7 shadow-[0_14px_40px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6 sm:p-9"
            >
              <span className="font-mono text-xs font-semibold text-signal">03</span>
              <h2 className="mt-1.5 text-2xl font-semibold tracking-[-0.03em] text-ink sm:text-3xl">
                CLI reference
              </h2>
              <div className="mt-6 overflow-x-auto">
                <table className="w-full min-w-[600px] border-collapse text-left text-sm">
                  <thead>
                    <tr className="border-b border-rule text-xs text-muted">
                      <th className="py-3 pr-4 font-semibold">Command</th>
                      <th className="px-4 py-3 font-semibold">Purpose and key flags</th>
                      <th className="py-3 pl-4 text-right font-semibold">Copy</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule">
                    {CLI_ROWS.map((item) => (
                      <tr key={item.name} className="transition-colors hover:bg-paper-2/60">
                        <td className="py-4 pr-4 whitespace-nowrap">
                          <code className="rounded-lg bg-paper-2 px-2.5 py-1 font-mono text-xs font-semibold text-ink">
                            {item.name}
                          </code>
                        </td>
                        <td className="px-4 py-4 text-ink-2">{item.desc}</td>
                        <td className="py-4 pl-4 text-right">
                          <button
                            type="button"
                            onClick={() => copyCli(item.cmd)}
                            aria-label={`Copy ${item.name} example`}
                            className="inline-flex h-8 items-center gap-1.5 rounded-full bg-paper-2 px-3.5 text-xs font-medium text-ink transition-colors hover:bg-ink hover:text-paper"
                          >
                            {copiedCmd === item.cmd ? (
                              <Check className="h-3 w-3 text-signal" />
                            ) : (
                              <Copy className="h-3 w-3" />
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
          </AppleReveal>

          <AppleReveal>
            <section
              id="api"
              className="scroll-mt-24 rounded-[28px] bg-paper p-7 shadow-[0_14px_40px_-16px_rgba(11,12,15,0.08)] ring-1 ring-ink/6 sm:p-9"
            >
              <span className="font-mono text-xs font-semibold text-signal">04</span>
              <h2 className="mt-1.5 text-2xl font-semibold tracking-[-0.03em] text-ink sm:text-3xl">
                REST and OpenAI-compatible API
              </h2>
              <div className="mt-6 overflow-x-auto">
                <table className="w-full min-w-[600px] border-collapse text-left text-sm">
                  <thead>
                    <tr className="border-b border-rule text-xs text-muted">
                      <th className="py-3 pr-4 font-semibold">Endpoint</th>
                      <th className="py-3 pl-4 font-semibold">Description</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule">
                    {API_ROWS.map((ep) => (
                      <tr key={ep.path} className="transition-colors hover:bg-paper-2/60">
                        <td className="py-4 pr-4 whitespace-nowrap">
                          <div className="inline-flex items-center gap-2">
                            <span
                              className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] font-semibold ${
                                ep.method === "POST"
                                  ? "bg-signal-soft text-signal"
                                  : ep.method === "DELETE"
                                  ? "bg-ink text-paper"
                                  : "bg-paper-2 text-ink"
                              }`}
                            >
                              {ep.method}
                            </span>
                            <code className="font-mono text-xs font-medium text-ink">
                              {ep.path}
                            </code>
                          </div>
                        </td>
                        <td className="py-4 pl-4 text-ink-2">{ep.desc}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </AppleReveal>

          <AppleReveal>
            <section
              id="compatibility"
              className="scroll-mt-24 rounded-[28px] bg-[#0B0C0F] p-7 text-paper shadow-[0_24px_60px_-20px_rgba(11,12,15,0.28)] sm:p-9"
            >
              <span className="font-mono text-xs font-semibold text-[#10B981]">05</span>
              <h2 className="mt-1.5 text-2xl font-semibold tracking-[-0.03em] text-paper sm:text-3xl">
                Model compatibility &amp; storage format
              </h2>
              <dl className="mt-6 grid grid-cols-1 gap-5 sm:grid-cols-2">
                <div className="rounded-2xl bg-paper/8 p-5 ring-1 ring-paper/10">
                  <dt className="font-semibold text-paper">Supported open-weights families</dt>
                  <dd className="mt-2 text-sm leading-relaxed text-paper/72">
                    Qwen2.5, Llama 3.x, Mistral, Gemma 2/3, DeepSeek, and Phi (any standard HuggingFace AutoModelForCausalLM).
                  </dd>
                </div>
                <div className="rounded-2xl bg-paper/8 p-5 ring-1 ring-paper/10">
                  <dt className="font-semibold text-paper">Compact Sparse v2 .engram files</dt>
                  <dd className="mt-2 text-sm leading-relaxed text-paper/72">
                    Stores only active memory entries (21.96 KB on disk for 200 facts) locked to the exact model checkpoint fingerprint.
                  </dd>
                </div>
              </dl>
            </section>
          </AppleReveal>
        </main>
      </div>

      <SiteFooter />
    </div>
  );
}
