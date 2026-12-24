import Link from "next/link";
import { ArrowUpRight, Building2, HeartPulse, Radio, ShieldCheck } from "lucide-react";
import { SiteNav } from "@/components/SiteNav";
import { SiteFooter } from "@/components/SiteFooter";
import { InstallBar } from "@/components/InstallBar";
import { EngramVault3D } from "@/components/EngramVault3D";
import { EngramStoryChapter } from "@/components/EngramStoryChapter";
import { BentoBenchmarks } from "@/components/BentoBenchmarks";
import { CodeSwitcher } from "@/components/CodeSwitcher";
import { AppleReveal, ParallaxLayer } from "@/components/AppleReveal";

const SECTORS = [
  {
    icon: Building2,
    title: "Financial & regulated compliance",
    body: "Zero out a stored entity record in RAM and export a SHA-256 deletion receipt for audit.",
  },
  {
    icon: HeartPulse,
    title: "Clinical & local deployments",
    body: "Run updates and inference on hospital or on-premise hardware with no external API calls.",
  },
  {
    icon: ShieldCheck,
    title: "Restricted & multi-clearance teams",
    body: "Keep each clearance tier in a separate RAM hash table so unauthorized requests never mount restricted vaults.",
  },
  {
    icon: Radio,
    title: "Low-latency internal agents",
    body: "Keep prompt length constant across live entity updates without growing the KV-cache.",
  },
];

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-paper-2 text-ink">
      <div className="progress-spine" aria-hidden="true" />
      <SiteNav />

      <main>
        {/* 1. HERO: Asymmetric Split Above-the-Fold (Copy + Install Left, Interactive Stage Right) */}
        <section className="mx-auto max-w-[1320px] px-4 pt-8 pb-14 sm:px-6 lg:px-8 lg:pt-12 lg:pb-16">
          <div className="grid grid-cols-1 items-center gap-10 lg:grid-cols-12 lg:gap-10">
            {/* Left Column: Core Value + Install + Actions (100% Above the Fold) */}
            <div className="min-w-0 lg:col-span-6">
              <div className="inline-flex items-center gap-2 rounded-full border border-ink/10 bg-paper px-3 py-1 text-xs font-medium text-ink-2">
                <span className="h-1.5 w-1.5 rounded-full bg-signal" aria-hidden="true" />
                <span>Apache-2.0 Open Source · Local LLMs</span>
              </div>

              <h1 className="mt-5 text-[clamp(2.5rem,4.6vw,4.1rem)] font-semibold leading-[0.98] tracking-[-0.045em] text-ink">
                Open-source, swappable memory{" "}
                <span className="text-muted">for local AI models.</span>
              </h1>

              <p className="mt-4 max-w-[48ch] text-base leading-relaxed text-ink-2 sm:text-[17px]">
                Attach hot-swappable, role-isolated memory vaults to local Qwen, Llama, Mistral, Gemma, DeepSeek, or Phi models — without retraining, prompt bloat, or cloud APIs.
              </p>

              <div className="mt-6">
                <InstallBar className="max-w-full" />
              </div>

              <div className="mt-5 flex flex-wrap items-center gap-2.5">
                <a
                  href="https://github.com/Shamilx/engram-zero"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex h-10 items-center gap-2 whitespace-nowrap rounded-full bg-ink px-5 text-sm font-medium text-paper shadow-[0_10px_24px_-10px_rgba(11,12,15,0.38)] transition-colors duration-150 hover:bg-ink/85"
                >
                  <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" className="h-4 w-4">
                    <path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0 0 24 12c0-6.63-5.37-12-12-12Z" />
                  </svg>
                  <span>View on GitHub</span>
                </a>
                <Link
                  href="/docs"
                  className="inline-flex h-10 items-center justify-center whitespace-nowrap rounded-full bg-paper px-5 text-sm font-medium text-ink ring-1 ring-ink/10 transition-colors duration-150 hover:bg-paper-3/60"
                >
                  Read Docs
                </Link>
                <a
                  href="https://colab.research.google.com/github/Shamilx/engram-zero/blob/main/notebooks/colab_quickstart.ipynb"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex h-10 items-center gap-1 whitespace-nowrap rounded-full px-4 text-sm font-medium text-ink-2 transition-colors duration-150 hover:bg-paper hover:text-ink"
                >
                  <span>Try in Colab</span>
                  <ArrowUpRight className="h-3.5 w-3.5 text-signal" aria-hidden="true" />
                </a>
              </div>

              <p className="mt-4 text-xs text-muted">
                Research paper backed on{" "}
                <a
                  href="https://zenodo.org/records/25570355"
                  target="_blank"
                  rel="noreferrer"
                  className="font-medium text-ink underline decoration-ink/25 underline-offset-4 hover:decoration-ink"
                >
                  Zenodo (Record 25570355)
                </a>
              </p>
            </div>

            {/* Right Column: Live Interactive Stage Visible Immediately Without Scrolling */}
            <ParallaxLayer fromTop distance={32} className="min-w-0 lg:col-span-6">
              <EngramVault3D />
            </ParallaxLayer>
          </div>
        </section>

        {/* 2. APPLE STICKY 3-CHAPTER ATTENTION STORY */}
        <EngramStoryChapter />

        {/* 3. ASYMMETRIC SCULPTED BENTO */}
        <ParallaxLayer distance={24}>
          <AppleReveal>
            <BentoBenchmarks />
          </AppleReveal>
        </ParallaxLayer>

        {/* 4. THREE-LINE DEVELOPER INTEGRATION */}
        <section className="mx-auto max-w-[1280px] px-4 py-24 sm:px-6 lg:px-8">
          <AppleReveal>
            <div className="mb-10 max-w-[60ch]">
              <h2 className="text-[clamp(2.1rem,4.2vw,3.5rem)] font-semibold leading-[1.03] tracking-[-0.042em] text-ink">
                Attach in three lines.{" "}
                <span className="text-muted">Keep base weights frozen.</span>
              </h2>
              <p className="mt-3 text-base leading-relaxed text-ink-2">
                Supports HuggingFace Qwen, Llama, Mistral, Gemma, DeepSeek, and Phi checkpoints with an OpenAI-compatible local server.
              </p>
            </div>

            <CodeSwitcher />
          </AppleReveal>
        </section>

        {/* 5. REGULATED DEPLOYMENT SECTORS */}
        <section className="mx-auto max-w-[1280px] px-4 py-20 sm:px-6 lg:px-8">
          <AppleReveal>
            <div className="mb-12 max-w-[58ch]">
              <h2 className="text-[clamp(2.1rem,4vw,3.35rem)] font-semibold leading-[1.04] tracking-[-0.042em] text-ink">
                Built for local deployments.{" "}
                <span className="text-muted">No external API egress.</span>
              </h2>
            </div>

            <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
              {SECTORS.map((item) => {
                const Icon = item.icon;
                return (
                  <div
                    key={item.title}
                    className="group flex flex-col justify-between rounded-[26px] bg-paper p-7 shadow-[0_10px_30px_-14px_rgba(11,12,15,0.08)] ring-1 ring-ink/6 transition-transform duration-200 hover:-translate-y-1 hover:bg-[#0B0C0F] hover:text-paper"
                  >
                    <div>
                      <span className="flex h-10 w-10 items-center justify-center rounded-2xl bg-paper-2 text-ink transition-colors duration-200 group-hover:bg-paper/10 group-hover:text-paper">
                        <Icon className="h-5 w-5" aria-hidden="true" />
                      </span>
                      <h3 className="mt-7 text-base font-semibold leading-snug text-ink transition-colors duration-200 group-hover:text-paper">
                        {item.title}
                      </h3>
                      <p className="mt-2.5 text-sm leading-relaxed text-ink-2 transition-colors duration-200 group-hover:text-paper/70">
                        {item.body}
                      </p>
                    </div>
                  </div>
                );
              })}
            </div>
          </AppleReveal>
        </section>

        {/* 6. CLOSING SCULPTED CAPSULE */}
        <section className="mx-auto max-w-[1280px] px-4 pt-10 pb-8 sm:px-6 lg:px-8">
          <AppleReveal>
            <div className="flex flex-col items-start justify-between gap-8 rounded-[32px] bg-paper px-7 py-14 shadow-[0_16px_50px_-20px_rgba(11,12,15,0.09)] ring-1 ring-ink/6 sm:px-12 lg:flex-row lg:items-center lg:py-16">
              <div>
                <h2 className="max-w-[18ch] text-[clamp(2rem,4vw,3.35rem)] font-semibold leading-[1.03] tracking-[-0.042em] text-ink">
                  Inspect the vault engine{" "}
                  <span className="text-muted">on local weights.</span>
                </h2>
                <p className="mt-3 max-w-[50ch] text-sm leading-relaxed text-ink-2">
                  Install the Apache-2.0 SDK via pip, attach to your local checkpoint, or clone the repo to run the local console UI on your own GPU.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <a
                  href="https://github.com/Shamilx/engram-zero"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex h-12 items-center gap-2 whitespace-nowrap rounded-full bg-ink px-7 text-sm font-medium text-paper transition-colors hover:bg-ink/85"
                >
                  <span>GitHub Repository</span>
                  <ArrowUpRight className="h-4 w-4 text-[#10B981]" aria-hidden="true" />
                </a>
                <Link
                  href="/docs"
                  className="inline-flex h-12 items-center justify-center whitespace-nowrap rounded-full bg-paper-2 px-6 text-sm font-medium text-ink transition-colors hover:bg-paper-3"
                >
                  Read Docs
                </Link>
              </div>
            </div>
          </AppleReveal>
        </section>
      </main>

      <SiteFooter />
    </div>
  );
}
