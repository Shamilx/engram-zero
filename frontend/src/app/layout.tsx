import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: {
    default: "Engram Zero — Open-Source Swappable Memory for Local LLMs",
    template: "%s | Engram Zero",
  },
  description:
    "Open-source (Apache-2.0) attachable, hot-swappable memory vaults for local Qwen, Llama, Mistral, Gemma, DeepSeek, and Phi models. Update facts without retraining, isolate by role, and delete in under a millisecond. Research backed on Zenodo.",
  keywords: [
    "Engram Zero",
    "open-source LLM memory",
    "local LLM memory",
    "hot-swappable LLM memory",
    "Qwen memory",
    "Llama 3.1 memory",
    "Mistral memory",
    "zero retraining",
    "machine unlearning",
    "RBAC LLM",
    "Apache-2.0",
  ],
  authors: [{ name: "Shamil Shamiyev", url: "https://github.com/Shamilx/engram-zero" }],
  openGraph: {
    title: "Engram Zero — Open-Source Swappable Memory for Local LLMs",
    description:
      "Attach hot-swappable, role-isolated, erasable memory to local Qwen, Llama, and Mistral models without retraining or prompt bloat. Apache-2.0 open source, research backed on Zenodo.",
    type: "website",
    siteName: "Engram Zero",
  },
  twitter: {
    card: "summary_large_image",
    title: "Engram Zero — Open-Source Swappable Memory for Local LLMs",
    description:
      "Open-source (Apache-2.0) attachable memory for frozen HuggingFace models. Zero retraining, role isolation, sub-millisecond deletion.",
  },
  robots: {
    index: true,
    follow: true,
  },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-paper-2 text-ink antialiased">{children}</body>
    </html>
  );
}
