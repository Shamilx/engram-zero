import Link from "next/link";
import { SiteNav } from "@/components/SiteNav";
import { SiteFooter } from "@/components/SiteFooter";
import { InstallBar } from "@/components/InstallBar";
import { EngramSculpture3D } from "@/components/EngramSculpture3D";
import { QuickstartInfographic } from "@/components/QuickstartInfographic";
import { RoleIsolationStage } from "@/components/RoleIsolationStage";
import { CodeSwitcher } from "@/components/CodeSwitcher";
import { ParallaxLayer, ScrollReveal } from "@/components/MotionPrimitives";

const PROOF_METRICS = [
  {
    value: "100%",
    label: "Exact-match enterprise recall",
    detail: "Verbatim $4.85M, names, IDs, dates, and 2-hop chains on Qwen2.5-3B (0% weight edits).",
  },
  {
    value: "25.4x",
    label: "Faster TTFT than 100-fact RAG",
    detail: "62.1 ms vs 1,580 ms on Tesla T4 with 99.3% fewer prompt tokens.",
  },
  {
    value: "0.26 ms",
    label: "Physical RAM erasure",
    detail: "In-place zeroing across KV blocks and aliases with zero recall bleed.",
  },
];

const COMPARISON_ROWS = [
  {
    method: "Engram Zero (KV-Vault)",
    weights: "Frozen (0 changes)",
    rbac: "Pre-inference vault mount",
    erase: "0.26 ms physical zero",
    tokens: "-99.3% vs 100-fact RAG",
    fit: "Live facts, multi-tenant state",
    highlight: true,
  },
  {
    method: "Prompt stuffing / RAG",
    weights: "Frozen",
    rbac: "App-layer retrieval filter",
    erase: "Index delete + re-chunk",
    tokens: "Grows per chunk",
    fit: "Long PDFs and documents",
    highlight: false,
  },
  {
    method: "ROME / MEMIT",
    weights: "Overwrites MLP layers",
    rbac: "None (shared weights)",
    erase: "Degrades on sequential edits",
    tokens: "0 extra tokens",
    fit: "Single-tenant research edits",
    highlight: false,
  },
  {
    method: "LoRA fine-tuning",
    weights: "Adapter training required",
    rbac: "One adapter per tenant",
    erase: "Full retrain required",
    tokens: "0 extra tokens",
    fit: "Style and domain adaptation",
    highlight: false,
  },
];

export default function HomePage() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <SiteNav />

      <main>
        {/* HERO: Side-by-side on desktop (left editorial + install, right seamless 3D stage), stacked on mobile */}
        <section className="bg-paper py-12 sm:py-16 lg:flex lg:min-h-[calc(100svh-56px)] lg:items-center lg:py-12">
          <div className="site-container">
            <div className="grid grid-cols-1 items-center gap-12 lg:grid-cols-12 lg:gap-10">
              <div className="min-w-0 lg:col-span-5">
                <h1 className="text-[clamp(2.4rem,4.4vw,3.9rem)] leading-[1.04] tracking-[-0.04em] text-ink">
                  Pluggable memory for local LLMs.
                </h1>

                <p className="mt-4 max-w-md text-[16px] leading-[1.55] text-muted sm:text-[17px]">
                  Update and erase model knowledge without retraining or adding prompt tokens.
                </p>

                <div className="mt-7">
                  <InstallBar />
                </div>

                <div className="mt-6 flex flex-wrap items-center gap-x-6 gap-y-3">
                  <Link href="/docs" className="btn-primary btn-sm">
                    Read quickstart
                  </Link>
                  <a
                    href="https://github.com/Shamilx/engram-zero"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 text-[13.5px] font-medium text-ink transition-opacity duration-150 hover:opacity-65"
                  >
                    <svg viewBox="0 0 24 24" className="h-4 w-4 fill-current" aria-hidden="true">
                      <path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.11.79-.25.79-.56 0-.28-.01-1.02-.02-2-3.2.7-3.87-1.54-3.87-1.54-.52-1.33-1.28-1.69-1.28-1.69-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.71 1.26 3.37.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.68 0-1.25.45-2.28 1.19-3.08-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.18 1.18a11.08 11.08 0 0 1 5.78 0c2.21-1.49 3.18-1.18 3.18-1.18.63 1.59.23 2.76.11 3.05.74.8 1.19 1.83 1.19 3.08 0 4.41-2.69 5.39-5.26 5.67.42.36.79 1.07.79 2.15 0 1.55-.01 2.8-.01 3.18 0 .31.21.68.8.56A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5Z" />
                    </svg>
                    GitHub
                  </a>
                  <a
                    href="https://zenodo.org/records/25570355"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-[13.5px] text-muted underline decoration-rule-2 underline-offset-4 transition-colors duration-150 hover:text-ink hover:decoration-ink"
                  >
                    Paper
                  </a>
                </div>
              </div>

              <div className="min-w-0 lg:col-span-7">
                <EngramSculpture3D />
              </div>
            </div>
          </div>
        </section>

        {/* SIMPLE VISUAL QUICKSTART + 3 KEY NUMBERS */}
        <section className="border-t border-rule bg-paper-2 py-20 sm:py-28">
          <div className="site-container">
            <QuickstartInfographic />

            <div className="mt-20 grid grid-cols-1 gap-12 border-t border-rule pt-16 md:grid-cols-3 md:gap-0">
              {PROOF_METRICS.map((item, idx) => (
                <ScrollReveal
                  key={item.label}
                  delay={idx * 0.08}
                  className={idx > 0 ? "md:border-l md:border-rule md:pl-12" : "md:pr-12"}
                >
                  <p className="text-[clamp(3.25rem,5.5vw,4.75rem)] font-semibold leading-none tracking-[-0.045em] text-ink">
                    {item.value}
                  </p>
                  <p className="mt-4 text-[15px] font-medium text-ink">{item.label}</p>
                  <p className="mt-1.5 text-[14px] leading-relaxed text-muted">{item.detail}</p>
                </ScrollReveal>
              ))}
            </div>
          </div>
        </section>

        {/* DRAMATIC MONOCHROME PRO CHAPTER: Full-bleed jet-black interactive Role Isolation + Code */}
        <section className="bg-graphite py-28 text-graphite-ink sm:py-36">
          <div className="site-container">
            <ScrollReveal>
              <RoleIsolationStage />
            </ScrollReveal>

            <div className="mt-24 border-t border-graphite-rule pt-20">
              <div className="grid grid-cols-1 items-start gap-12 lg:grid-cols-12 lg:gap-14">
                <ScrollReveal className="min-w-0 lg:col-span-4">
                  <h2 className="text-[clamp(1.9rem,3.2vw,2.65rem)] leading-[1.08] text-graphite-ink">
                    Drop into HuggingFace or vLLM.
                  </h2>
                  <p className="mt-4 text-[15px] leading-relaxed text-graphite-muted">
                    Write facts to RAM, stream answers with role isolation, or launch an OpenAI-compatible server in one command.
                  </p>
                </ScrollReveal>

                <ParallaxLayer offset={18} className="min-w-0 lg:col-span-8">
                  <CodeSwitcher />
                </ParallaxLayer>
              </div>
            </div>
          </div>
        </section>

        {/* WHITE GALLERY TECH SPECS: Clean comparison + honest RAG scope */}
        <section className="bg-paper py-28 sm:py-36">
          <div className="site-container">
            <ScrollReveal className="max-w-2xl">
              <h2 className="text-[clamp(2.1rem,3.6vw,3rem)] leading-[1.06] text-ink">
                Built for live facts, not PDF search.
              </h2>
              <p className="mt-4 text-[17px] leading-relaxed text-muted">
                Keep RAG for long documents. Use Engram Zero when facts change live, tenants must stay isolated, and deletions must be permanent.
              </p>
            </ScrollReveal>

            <ScrollReveal delay={0.08} className="mt-14 overflow-x-auto border-y border-rule">
              <table className="w-full min-w-[720px] border-collapse text-left text-[14px]">
                <thead>
                  <tr className="border-b border-rule text-muted">
                    <th className="py-4 pr-6 font-medium">Approach</th>
                    <th className="py-4 pr-6 font-medium">Model weights</th>
                    <th className="py-4 pr-6 font-medium">Role isolation</th>
                    <th className="py-4 pr-6 font-medium">Fact erasure</th>
                    <th className="py-4 pr-6 font-medium">Prompt overhead</th>
                    <th className="py-4 font-medium">Best suited for</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-rule">
                  {COMPARISON_ROWS.map((row) => (
                    <tr
                      key={row.method}
                      className={row.highlight ? "bg-paper-2 font-medium text-ink" : "text-ink-2"}
                    >
                      <td className="py-4 pr-6 font-medium text-ink">{row.method}</td>
                      <td className="py-4 pr-6">{row.weights}</td>
                      <td className="py-4 pr-6">{row.rbac}</td>
                      <td className="py-4 pr-6">{row.erase}</td>
                      <td className="py-4 pr-6">{row.tokens}</td>
                      <td className="py-4 text-muted">{row.fit}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </ScrollReveal>
          </div>
        </section>

        {/* MINIMAL APPLE CLOSING BAND */}
        <section className="border-t border-rule bg-paper-2 py-24 sm:py-32">
          <ScrollReveal className="site-container flex flex-col items-center text-center">
            <h2 className="max-w-2xl text-[clamp(2.2rem,4vw,3.4rem)] leading-[1.05] text-ink">
              Run it on your own GPU today.
            </h2>
            <p className="mt-4 max-w-lg text-[16px] text-muted">
              Supports Qwen, Llama, Mistral, Gemma, DeepSeek, and Phi. Apache-2.0 open source.
            </p>
            <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
              <Link href="/docs" className="btn-primary">
                Get started
              </Link>
              <a
                href="https://github.com/Shamilx/engram-zero"
                target="_blank"
                rel="noopener noreferrer"
                className="btn-secondary"
              >
                View source on GitHub
              </a>
            </div>
          </ScrollReveal>
        </section>
      </main>

      <SiteFooter />
    </div>
  );
}
