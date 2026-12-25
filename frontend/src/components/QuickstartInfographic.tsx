import { ScrollReveal } from "@/components/MotionPrimitives";

export function QuickstartInfographic() {
  return (
    <div>
      <ScrollReveal className="mx-auto max-w-2xl text-center">
        <h2 className="text-[clamp(1.9rem,3.4vw,2.75rem)] leading-[1.08] text-ink">
          How it works in three steps.
        </h2>
        <p className="mt-3 text-[16px] text-muted">
          Update what your local AI knows, choose who sees it, and delete it anytime.
        </p>
      </ScrollReveal>

      <div className="mt-12 grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* STEP 1 */}
        <ScrollReveal delay={0.04} className="h-full">
          <article className="h-full rounded-2xl border border-rule bg-paper p-6 transition-transform duration-200 hover:-translate-y-0.5">
          <div className="flex items-center justify-between text-[13px] text-muted">
            <span className="font-mono text-ink">01</span>
            <span>Add facts</span>
          </div>

          <div className="mt-5 flex h-40 items-center justify-center rounded-xl bg-paper-2 px-4">
            <svg
              viewBox="0 0 280 120"
              className="h-full w-full text-ink"
              role="img"
              aria-label="Diagram showing a local AI connected to an external memory card holding a new fact"
            >
              <rect
                x="16"
                y="20"
                width="86"
                height="76"
                rx="8"
                fill="var(--color-paper)"
                stroke="var(--color-rule-2)"
                strokeWidth="1.2"
              />
              <line x1="28" y1="36" x2="90" y2="36" stroke="var(--color-rule-2)" strokeWidth="2.5" strokeLinecap="round" />
              <line x1="28" y1="48" x2="90" y2="48" stroke="var(--color-rule-2)" strokeWidth="2.5" strokeLinecap="round" />
              <rect x="26" y="56" width="66" height="10" rx="3" fill="currentColor" />
              <line x1="28" y1="76" x2="90" y2="76" stroke="var(--color-rule-2)" strokeWidth="2.5" strokeLinecap="round" />
              <text x="59" y="112" textAnchor="middle" fontSize="9.5" fill="var(--color-muted)">
                Your local AI
              </text>

              <line
                x1="104"
                y1="61"
                x2="162"
                y2="61"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeDasharray="4 3"
              />
              <circle cx="133" cy="61" r="3" fill="currentColor" />
              <text x="133" y="49" textAnchor="middle" fontSize="9" fill="var(--color-muted)">
                Connected
              </text>

              <rect x="166" y="26" width="98" height="64" rx="8" fill="currentColor" />
              <text x="215" y="53" textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-paper)">
                Team memory
              </text>
              <text x="215" y="70" textAnchor="middle" fontSize="9.5" fill="var(--color-paper)" opacity="0.78">
                Office = Paris
              </text>
              <text x="215" y="112" textAnchor="middle" fontSize="9.5" fill="var(--color-muted)">
                Saved outside AI
              </text>
            </svg>
          </div>

          <h3 className="mt-5 text-[18px] font-semibold tracking-[-0.02em] text-ink">
            Update what your AI knows.
          </h3>
          <p className="mt-2 text-[14px] leading-relaxed text-muted">
            Add new company or user facts in seconds without retraining or writing long prompts.
          </p>
          </article>
        </ScrollReveal>

        {/* STEP 2 */}
        <ScrollReveal delay={0.12} className="h-full">
          <article className="h-full rounded-2xl border border-rule bg-paper p-6 transition-transform duration-200 hover:-translate-y-0.5">
          <div className="flex items-center justify-between text-[13px] text-muted">
            <span className="font-mono text-ink">02</span>
            <span>Access control</span>
          </div>

          <div className="mt-5 flex h-40 items-center justify-center rounded-xl bg-paper-2 px-4">
            <svg
              viewBox="0 0 280 120"
              className="h-full w-full text-ink"
              role="img"
              aria-label="Diagram showing Manager allowed to see Paris while Guest has no access"
            >
              <rect x="14" y="18" width="76" height="32" rx="16" fill="currentColor" />
              <text x="52" y="38" textAnchor="middle" fontSize="10" fontWeight="500" fill="var(--color-paper)">
                Manager
              </text>
              <line x1="92" y1="34" x2="178" y2="34" stroke="currentColor" strokeWidth="1.5" />
              <circle cx="135" cy="34" r="3.5" fill="currentColor" />
              <text x="135" y="24" textAnchor="middle" fontSize="8.5" fill="var(--color-muted)">
                allowed
              </text>
              <rect
                x="182"
                y="18"
                width="84"
                height="32"
                rx="8"
                fill="var(--color-paper)"
                stroke="currentColor"
                strokeWidth="1.4"
              />
              <text x="224" y="38" textAnchor="middle" fontSize="10.5" fontWeight="600" fill="currentColor">
                Paris
              </text>

              <line x1="14" y1="62" x2="266" y2="62" stroke="var(--color-rule)" strokeWidth="1" />

              <rect
                x="14"
                y="74"
                width="76"
                height="32"
                rx="16"
                fill="var(--color-paper)"
                stroke="var(--color-rule-2)"
                strokeWidth="1.2"
              />
              <text x="52" y="94" textAnchor="middle" fontSize="10" fill="var(--color-muted)">
                Guest
              </text>
              <line
                x1="92"
                y1="90"
                x2="128"
                y2="90"
                stroke="var(--color-rule-2)"
                strokeWidth="1.4"
                strokeDasharray="3 3"
              />
              <line x1="135" y1="77" x2="135" y2="103" stroke="currentColor" strokeWidth="2.2" />
              <text x="135" y="115" textAnchor="middle" fontSize="8.5" fill="var(--color-muted)">
                no access
              </text>
              <rect
                x="182"
                y="74"
                width="84"
                height="32"
                rx="8"
                fill="var(--color-paper)"
                stroke="var(--color-rule-2)"
                strokeWidth="1.2"
                strokeDasharray="3 3"
              />
              <text x="224" y="94" textAnchor="middle" fontSize="10" fill="var(--color-muted)">
                Hidden
              </text>
            </svg>
          </div>

          <h3 className="mt-5 text-[18px] font-semibold tracking-[-0.02em] text-ink">
            Keep private data separate.
          </h3>
          <p className="mt-2 text-[14px] leading-relaxed text-muted">
            Only authorized users load private memory. Everyone else never sees that information.
          </p>
          </article>
        </ScrollReveal>

        {/* STEP 3 */}
        <ScrollReveal delay={0.2} className="h-full">
          <article className="h-full rounded-2xl border border-rule bg-paper p-6 transition-transform duration-200 hover:-translate-y-0.5">
          <div className="flex items-center justify-between text-[13px] text-muted">
            <span className="font-mono text-ink">03</span>
            <span>Fast erase</span>
          </div>

          <div className="mt-5 flex h-40 items-center justify-center rounded-xl bg-paper-2 px-4">
            <svg
              viewBox="0 0 280 120"
              className="h-full w-full text-ink"
              role="img"
              aria-label="Diagram showing a saved fact erased immediately with zero traces left"
            >
              <rect x="16" y="28" width="88" height="58" rx="8" fill="currentColor" />
              <text x="60" y="54" textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--color-paper)">
                Saved fact
              </text>
              <text x="60" y="70" textAnchor="middle" fontSize="9" fill="var(--color-paper)" opacity="0.72">
                Active
              </text>

              <line x1="110" y1="57" x2="164" y2="57" stroke="currentColor" strokeWidth="1.5" />
              <polyline
                points="158,52 165,57 158,62"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <text x="137" y="46" textAnchor="middle" fontSize="9.5" fontWeight="600" fill="currentColor">
                Fast erase
              </text>

              <rect
                x="174"
                y="28"
                width="90"
                height="58"
                rx="8"
                fill="var(--color-paper)"
                stroke="currentColor"
                strokeWidth="1.3"
                strokeDasharray="4 3"
              />
              <text x="219" y="54" textAnchor="middle" fontSize="10.5" fontWeight="600" fill="currentColor">
                Gone
              </text>
              <text x="219" y="70" textAnchor="middle" fontSize="9" fill="var(--color-muted)">
                0 traces left
              </text>
              <text x="140" y="109" textAnchor="middle" fontSize="9.5" fill="var(--color-muted)">
                Cleared immediately
              </text>
            </svg>
          </div>

          <h3 className="mt-5 text-[18px] font-semibold tracking-[-0.02em] text-ink">
            Delete anything permanently.
          </h3>
          <p className="mt-2 text-[14px] leading-relaxed text-muted">
            Remove outdated or sensitive facts immediately with zero traces left behind.
          </p>
          </article>
        </ScrollReveal>
      </div>
    </div>
  );
}
