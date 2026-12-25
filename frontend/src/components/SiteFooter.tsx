import Link from "next/link";
import { BrandMark } from "./BrandMark";

export function SiteFooter() {
  return (
    <footer className="border-t border-rule bg-paper">
      <div className="site-container py-16">
        <div className="grid grid-cols-1 gap-12 md:grid-cols-12">
          <div className="md:col-span-5">
            <Link href="/" className="inline-flex items-center gap-2.5 text-ink no-underline">
              <BrandMark className="h-6 w-6 text-ink" />
              <span className="text-[15px] font-semibold tracking-[-0.02em] text-ink">
                Engram Zero
              </span>
            </Link>
            <p className="mt-4 max-w-sm text-[14px] leading-relaxed text-muted">
              Role-isolated CPU RAM memory for local open-weights LLMs. Apache-2.0 open source, built for HuggingFace transformers and vLLM.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-8 sm:grid-cols-3 md:col-span-7">
            <div>
              <p className="text-[13px] font-medium text-ink">Product</p>
              <ul className="mt-3 space-y-2.5 text-[14px] text-muted">
                <li>
                  <Link href="/docs" className="transition-colors duration-150 hover:text-ink">
                    Documentation
                  </Link>
                </li>
                <li>
                  <Link href="/benchmarks" className="transition-colors duration-150 hover:text-ink">
                    T4 Benchmarks
                  </Link>
                </li>
                <li>
                  <Link href="/security" className="transition-colors duration-150 hover:text-ink">
                    Security model
                  </Link>
                </li>
                <li>
                  <Link href="/pricing" className="transition-colors duration-150 hover:text-ink">
                    Licensing
                  </Link>
                </li>
              </ul>
            </div>

            <div>
              <p className="text-[13px] font-medium text-ink">Open source</p>
              <ul className="mt-3 space-y-2.5 text-[14px] text-muted">
                <li>
                  <a
                    href="https://github.com/Shamilx/engram-zero"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="transition-colors duration-150 hover:text-ink"
                  >
                    GitHub repository
                  </a>
                </li>
                <li>
                  <a
                    href="https://pypi.org/project/engram-zero/"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="transition-colors duration-150 hover:text-ink"
                  >
                    PyPI package
                  </a>
                </li>
                <li>
                  <a
                    href="https://zenodo.org/records/25570355"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="transition-colors duration-150 hover:text-ink"
                  >
                    Writable Engram paper
                  </a>
                </li>
              </ul>
            </div>

            <div>
              <p className="text-[13px] font-medium text-ink">Local UI</p>
              <ul className="mt-3 space-y-2.5 text-[14px] text-muted">
                <li>
                  <Link href="/console" className="transition-colors duration-150 hover:text-ink">
                    Local console
                  </Link>
                </li>
                <li>
                  <Link href="/docs#server" className="transition-colors duration-150 hover:text-ink">
                    OpenAI server
                  </Link>
                </li>
                <li>
                  <Link href="/docs#vllm" className="transition-colors duration-150 hover:text-ink">
                    vLLM adapter
                  </Link>
                </li>
              </ul>
            </div>
          </div>
        </div>

        <div className="mt-14 flex flex-col justify-between gap-3 border-t border-rule pt-6 text-[13px] text-muted sm:flex-row sm:items-center">
          <p>Apache-2.0 License. Runs fully on your own hardware.</p>
          <p className="font-mono text-[12px] text-muted">engram-zero</p>
        </div>
      </div>
    </footer>
  );
}
