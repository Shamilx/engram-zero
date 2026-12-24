import Link from "next/link";
import { BrandMark } from "@/components/BrandMark";

export function SiteFooter() {
  return (
    <footer className="px-4 pb-8 pt-6 sm:px-6 lg:px-8">
      <div className="mx-auto max-w-[1280px] overflow-hidden rounded-[32px] bg-[#0C0D10] px-7 pt-16 pb-10 text-paper sm:px-12 lg:px-14">
        <div className="grid grid-cols-1 gap-12 border-b border-paper/12 pb-14 lg:grid-cols-12">
          <div className="lg:col-span-5">
            <div className="flex items-center gap-3">
              <BrandMark size={30} inverted />
              <span className="text-base font-semibold tracking-[-0.02em] text-paper">
                Engram Zero
              </span>
            </div>
            <p className="mt-4 max-w-[38ch] text-sm leading-relaxed text-paper/65">
              Open-source (Apache-2.0), hot-swappable, role-isolated memory vaults for local HuggingFace models.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-8 sm:grid-cols-3 lg:col-span-7">
            <div>
              <div className="text-xs font-semibold text-paper">Product</div>
              <ul className="mt-4 space-y-2.5 text-sm text-paper/65">
                <li>
                  <Link href="/console" className="hover:text-paper">
                    Local Console (Self-hosted)
                  </Link>
                </li>
                <li>
                  <Link href="/console/arena" className="hover:text-paper">
                    Engram vs. RAG Arena
                  </Link>
                </li>
                <li>
                  <Link href="/console/ingest" className="hover:text-paper">
                    Offline Document Ingest
                  </Link>
                </li>
                <li>
                  <Link href="/pricing" className="hover:text-paper">
                    Plans &amp; Pilot
                  </Link>
                </li>
              </ul>
            </div>

            <div>
              <div className="text-xs font-semibold text-paper">Engineering</div>
              <ul className="mt-4 space-y-2.5 text-sm text-paper/65">
                <li>
                  <Link href="/benchmarks" className="hover:text-paper">
                    Benchmarks
                  </Link>
                </li>
                <li>
                  <Link href="/security" className="hover:text-paper">
                    Security &amp; Unlearning
                  </Link>
                </li>
                <li>
                  <Link href="/docs" className="hover:text-paper">
                    Documentation
                  </Link>
                </li>
                <li>
                  <Link href="/console/audit" className="hover:text-paper">
                    Audit Proofs
                  </Link>
                </li>
              </ul>
            </div>

            <div>
              <div className="text-xs font-semibold text-paper">Research</div>
              <ul className="mt-4 space-y-2.5 text-sm text-paper/65">
                <li>
                  <a
                    href="https://github.com/Shamilx/engram-zero"
                    target="_blank"
                    rel="noreferrer"
                    className="hover:text-paper"
                  >
                    GitHub (Apache-2.0)
                  </a>
                </li>
                <li>
                  <a
                    href="https://pypi.org/project/engram-zero/"
                    target="_blank"
                    rel="noreferrer"
                    className="hover:text-paper"
                  >
                    PyPI (engram-zero)
                  </a>
                </li>
                <li>
                  <a
                    href="https://zenodo.org/records/25570355"
                    target="_blank"
                    rel="noreferrer"
                    className="hover:text-paper"
                  >
                    Paper on Zenodo
                  </a>
                </li>
                <li>
                  <span className="text-paper/50">Shamil Shamiyev</span>
                </li>
              </ul>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-end justify-between gap-4 pt-9">
          <div className="text-[clamp(2.2rem,6.5vw,5.25rem)] font-semibold leading-[0.9] tracking-[-0.045em] text-paper/95 select-none">
            Engram Zero
          </div>
          <div className="pb-1 text-xs text-paper/50">
            Runs locally on Qwen, Llama, Mistral, Gemma, DeepSeek, and Phi.
          </div>
        </div>
      </div>
    </footer>
  );
}
