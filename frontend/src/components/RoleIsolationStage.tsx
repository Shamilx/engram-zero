"use client";

import { useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";

type RoleId = "manager" | "guest";

const ROLES: Record<
  RoleId,
  {
    label: string;
    scope: string;
    prompt: string;
    answer: string;
    note: string;
  }
> = {
  manager: {
    label: "Manager",
    scope: "Private team memory: attached",
    prompt: "Where is Acme's new office?",
    answer: "Paris.",
    note: "The private memory vault is loaded only for this authorized session.",
  },
  guest: {
    label: "Guest",
    scope: "Private team memory: off",
    prompt: "Where is Acme's new office?",
    answer: "Not shared.",
    note: "The private vault is never attached to guest requests, so even prompt injection cannot leak it.",
  },
};

export function RoleIsolationStage() {
  const [role, setRole] = useState<RoleId>("manager");
  const prefersReduced = useReducedMotion();
  const current = ROLES[role];

  return (
    <div className="grid grid-cols-1 items-center gap-12 lg:grid-cols-12 lg:gap-16">
      <div className="min-w-0 lg:col-span-5">
        <h2 className="text-[clamp(2.1rem,3.8vw,3.2rem)] leading-[1.05] text-graphite-ink">
          Privacy enforced before the AI replies.
        </h2>
        <p className="mt-5 text-[16px] leading-relaxed text-graphite-muted">
          Switch the user role below. Engram Zero only attaches the memory vaults that person is allowed to read.
        </p>

        <div
          role="tablist"
          aria-label="User role preview"
          className="mt-8 inline-flex rounded-full border border-graphite-rule bg-graphite-2 p-1"
        >
          {(["manager", "guest"] as RoleId[]).map((id) => {
            const active = role === id;
            return (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setRole(id)}
                className={`relative min-h-[38px] rounded-full px-5 text-[13px] font-medium transition-colors duration-150 ${
                  active ? "text-ink" : "text-graphite-muted hover:text-graphite-ink"
                }`}
              >
                {active ? (
                  <motion.span
                    layoutId="role-tab-pill"
                    transition={
                      prefersReduced
                        ? { duration: 0 }
                        : { type: "spring", stiffness: 440, damping: 35 }
                    }
                    className="absolute inset-0 rounded-full bg-paper"
                  />
                ) : null}
                <span className="relative z-10">{ROLES[id].label}</span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="min-w-0 border-t border-graphite-rule pt-8 lg:col-span-7 lg:border-t-0 lg:border-l lg:pl-14 lg:pt-0">
        <AnimatePresence mode="wait" initial={false}>
          <motion.div
            key={role}
            initial={prefersReduced ? false : { opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={prefersReduced ? { opacity: 0 } : { opacity: 0, y: -12 }}
            transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
          >
            <p className="font-mono text-[13px] text-graphite-muted">{current.scope}</p>
            <p className="mt-5 text-[18px] text-graphite-muted">{current.prompt}</p>
            <p className="mt-3 text-[clamp(3rem,6vw,5.25rem)] font-semibold leading-none tracking-[-0.045em] text-graphite-ink">
              {current.answer}
            </p>
            <p className="mt-6 max-w-lg text-[15px] leading-relaxed text-graphite-muted">
              {current.note}
            </p>
          </motion.div>
        </AnimatePresence>
      </div>
    </div>
  );
}
