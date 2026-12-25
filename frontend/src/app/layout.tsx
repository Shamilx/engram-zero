import type { Metadata } from "next";
import Script from "next/script";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geist = Geist({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-geist",
  display: "swap",
});

const geistMono = Geist_Mono({
  subsets: ["latin"],
  weight: ["400", "500"],
  variable: "--font-geist-mono",
  display: "swap",
});

const SITE_URL = "https://engram-zero.vercel.app";
const GA_ID = process.env.NEXT_PUBLIC_GA_ID;

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: {
    default: "Engram Zero: Role-Isolated RAM Memory for Local LLMs",
    template: "%s | Engram Zero",
  },
  description:
    "Open-source (Apache-2.0) writable CPU RAM memory for local Qwen, Llama, Mistral, Gemma, DeepSeek, and Phi models. Isolate facts by role before generation and erase any record in 0.13 ms.",
  alternates: {
    canonical: "/",
  },
  authors: [{ name: "Shamil Shamiyev", url: "https://github.com/Shamilx" }],
  openGraph: {
    title: "Engram Zero: Role-Isolated RAM Memory for Local LLMs",
    description:
      "Add, isolate by role, and permanently erase live facts inside local open-weights LLMs without prompt stuffing or retraining. Apache-2.0 open source.",
    url: SITE_URL,
    type: "website",
    siteName: "Engram Zero",
    locale: "en_US",
  },
  twitter: {
    card: "summary_large_image",
    title: "Engram Zero: Role-Isolated RAM Memory for Local LLMs",
    description:
      "Attachable CPU RAM vaults for local Qwen, Llama, Mistral, Gemma, DeepSeek, and Phi models with pre-inference RBAC and sub-millisecond erasure.",
  },
  robots: {
    index: true,
    follow: true,
    googleBot: {
      index: true,
      follow: true,
    },
  },
};

const jsonLd = {
  "@context": "https://schema.org",
  "@type": "SoftwareSourceCode",
  name: "Engram Zero",
  alternateName: "engram-zero",
  version: "0.4.0",
  description:
    "Open-source pluggable CPU RAM memory vaults (exact-match KV-Vault and Layer L//3 Latent) for local open-weights LLMs with pre-inference role isolation and sub-millisecond RAM erasure.",
  url: SITE_URL,
  codeRepository: "https://github.com/Shamilx/engram-zero",
  sameAs: [
    "https://pypi.org/project/engram-zero/",
    "https://zenodo.org/records/25570355",
  ],
  license: "https://www.apache.org/licenses/LICENSE-2.0",
  programmingLanguage: "Python",
  author: {
    "@type": "Person",
    name: "Shamil Shamiyev",
    url: "https://github.com/Shamilx",
  },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${geist.variable} ${geistMono.variable}`}>
      <body className="min-h-screen bg-paper text-ink antialiased">
        <script
          type="application/ld+json"
          dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd) }}
        />
        {children}
        {GA_ID ? (
          <>
            <Script
              src={`https://www.googletagmanager.com/gtag/js?id=${GA_ID}`}
              strategy="afterInteractive"
            />
            <Script id="google-analytics" strategy="afterInteractive">
              {`
                window.dataLayer = window.dataLayer || [];
                function gtag(){dataLayer.push(arguments);}
                gtag('js', new Date());
                gtag('config', '${GA_ID}');
              `}
            </Script>
          </>
        ) : null}
      </body>
    </html>
  );
}
