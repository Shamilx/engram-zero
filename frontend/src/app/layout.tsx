import type { Metadata } from "next";
import Script from "next/script";
import "./globals.css";

const SITE_URL = "https://engram-zero.vercel.app";
const GA_ID = process.env.NEXT_PUBLIC_GA_ID;

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: {
    default: "Engram Zero — Private, Role-Isolated Memory for Local LLMs",
    template: "%s | Engram Zero",
  },
  description:
    "Open-source (Apache-2.0) memory layer for local Qwen, Llama, Mistral, Gemma, DeepSeek, and Phi models. Keep structured facts in CPU RAM, isolate by role, and delete records immediately.",
  alternates: {
    canonical: "/",
  },
  authors: [{ name: "Shamil Shamiyev", url: "https://github.com/Shamilx/engram-zero" }],
  openGraph: {
    title: "Engram Zero — Private, Role-Isolated Memory for Local LLMs",
    description:
      "Store live facts in CPU RAM for local HuggingFace models without prompt bloat or retraining. Apache-2.0 open source.",
    url: SITE_URL,
    type: "website",
    siteName: "Engram Zero",
    locale: "en_US",
  },
  twitter: {
    card: "summary_large_image",
    title: "Engram Zero — Private, Role-Isolated Memory for Local LLMs",
    description:
      "Open-source (Apache-2.0) memory for local LLMs. Keep prompts short, isolate by role, and delete facts immediately.",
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
  description:
    "Open-source role-isolated memory layer for local HuggingFace language models.",
  url: SITE_URL,
  codeRepository: "https://github.com/Shamilx/engram-zero",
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
    <html lang="en">
      <body className="min-h-screen bg-paper-2 text-ink antialiased">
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
