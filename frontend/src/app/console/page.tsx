"use client";

import { useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Lock, Send, Trash2 } from "lucide-react";
import { api, QueryResponse, Role, VaultFact } from "@/lib/api";
import { useConsole } from "@/components/ConsoleContext";

const DEMO_CHIPS = [
  {
    label: "2-hop M&A (Executive only)",
    prompt: "The capital of ProjectValkyrie's country is",
  },
  {
    label: "Conflicting attr (no alias)",
    prompt: "What language is used for ProjectValkyrie?",
  },
  {
    label: "Public ops 2-hop",
    prompt: "The capital of MeridianHQ's country is",
  },
];

const WRITE_MODES = [
  { id: "instant", label: "Instant (0-st)", steps: 0 },
  { id: "balanced", label: "Balanced (8-st)", steps: 8 },
  { id: "exact", label: "Exact (48-st)", steps: 48 },
];

interface ChatTurn {
  id: string;
  role: Role;
  prompt: string;
  response: QueryResponse;
}

export default function ConsoleWorkspacePage() {
  const { online, role, setRole, vaults, refreshAll, setStatusBanner } = useConsole();

  const [selectedVault, setSelectedVault] = useState<string>("exec_mergers");
  const [customVaultInput, setCustomVaultInput] = useState<string>("");
  const [showNewVault, setShowNewVault] = useState<boolean>(false);
  const [facts, setFacts] = useState<VaultFact[]>([]);
  const [loadingFacts, setLoadingFacts] = useState<boolean>(false);

  const [entity, setEntity] = useState<string>("");
  const [relation, setRelation] = useState<string>("");
  const [value, setValue] = useState<string>("");
  const [modeIdx, setModeIdx] = useState<number>(1);
  const [writing, setWriting] = useState<boolean>(false);
  const [lastEraseMsg, setLastEraseMsg] = useState<string | null>(null);

  const [prompt, setPrompt] = useState<string>("");
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [querying, setQuerying] = useState<boolean>(false);

  const loadFacts = useCallback(
    async (vid: string, r: Role) => {
      if (!online) return;
      setLoadingFacts(true);
      try {
        const res = await api.vaultFacts(vid, r);
        setFacts(res.facts);
      } catch {
        setFacts([]);
      } finally {
        setLoadingFacts(false);
      }
    },
    [online]
  );

  useEffect(() => {
    if (!online) return;
    const authorizedVaults = vaults.filter((v) => v.authorized);
    const hasCurrent = authorizedVaults.some((v) => v.vault_id === selectedVault);
    const target = hasCurrent
      ? selectedVault
      : authorizedVaults[0]?.vault_id ?? "public_ops";
    if (target !== selectedVault) {
      setSelectedVault(target);
    }
    loadFacts(target, role);
  }, [online, vaults, role, selectedVault, loadFacts]);

  const handleWrite = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!entity.trim() || !relation.trim() || !value.trim()) return;
    const modeObj = WRITE_MODES[modeIdx];
    const targetVault =
      showNewVault && customVaultInput.trim()
        ? customVaultInput.trim()
        : selectedVault;
    setWriting(true);
    setStatusBanner(null);
    try {
      const res = await api.writeFact(role, {
        vault_id: targetVault,
        entity: entity.trim(),
        relation: relation.trim(),
        value: value.trim(),
        mode: modeObj.id,
        steps: modeObj.steps,
      });
      setStatusBanner(
        `Wrote ${res.key} to ${res.vault_id} in ${res.write_ms.toFixed(1)} ms (${res.steps} steps).`
      );
      if (showNewVault && customVaultInput.trim()) {
        setSelectedVault(targetVault);
        setCustomVaultInput("");
        setShowNewVault(false);
      }
      await refreshAll();
      await loadFacts(targetVault, role);
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Write failed.");
    } finally {
      setWriting(false);
    }
  };

  const handleDelete = async (fact: VaultFact) => {
    try {
      const res = await api.deleteFact(role, {
        vault_id: selectedVault,
        entity: fact.entity,
        relation: fact.relation,
      });
      const msg = `Physically erased ${res.key} in ${res.erase_ms.toFixed(4)} ms (${res.remaining_facts} remaining).`;
      setLastEraseMsg(msg);
      setStatusBanner(msg);
      setFacts((prev) => prev.filter((item) => item.key !== fact.key));
      await refreshAll();
      await loadFacts(selectedVault, role);
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Delete failed.");
    }
  };

  const sendPrompt = async (text: string) => {
    if (!text.trim() || !online) return;
    setQuerying(true);
    setStatusBanner(null);
    try {
      const res = await api.query(role, text.trim());
      setTurns((prev) => [
        { id: `${Date.now()}-${Math.random()}`, role, prompt: text.trim(), response: res },
        ...prev,
      ]);
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Query failed.");
    } finally {
      setQuerying(false);
    }
  };

  const blockedVaultNames = vaults
    .filter((v) => !v.authorized)
    .map((v) => v.vault_id);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h1 className="text-2xl font-semibold tracking-[-0.03em] text-ink">
          Vaults &amp; Role-Isolated Inference
        </h1>
        <span className="text-xs text-muted">Zero extra prompt tokens</span>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]">
        {/* LEFT PANE */}
        <section className="min-w-0 space-y-6">
          {/* Vault Selector */}
          <div className="rounded-[24px] bg-paper p-6 shadow-[0_10px_30px_-14px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-ink">Authorized vaults ({role})</h2>
              <button
                type="button"
                onClick={() => setShowNewVault((v) => !v)}
                className="h-8 rounded-full bg-paper-2 px-3.5 text-xs font-medium text-ink hover:bg-paper-3"
              >
                {showNewVault ? "Cancel" : "+ Create vault"}
              </button>
            </div>

            <div className="mt-4 flex flex-wrap gap-2">
              {vaults.map((v) => {
                const active = v.vault_id === selectedVault;
                const isExec = v.vault_id.startsWith("exec");
                return (
                  <button
                    key={v.vault_id}
                    type="button"
                    disabled={!v.authorized}
                    onClick={() => setSelectedVault(v.vault_id)}
                    className={`flex h-9 items-center gap-2 rounded-full px-4 text-xs transition-colors duration-150 ${
                      !v.authorized
                        ? "bg-paper-2 text-muted"
                        : active
                        ? "bg-ink font-medium text-paper"
                        : "bg-paper-2 text-ink hover:bg-paper-3"
                    }`}
                  >
                    {isExec && <Lock className="h-3 w-3" aria-hidden="true" />}
                    <span>{v.vault_id}</span>
                    <span className="tabular-nums opacity-75">
                      {v.authorized ? `${v.facts_count ?? 0}` : "Locked"}
                    </span>
                  </button>
                );
              })}
              {vaults.length === 0 && (
                <span className="text-xs text-muted">
                  No vaults loaded. Start the local backend to inspect vaults.
                </span>
              )}
            </div>

            {showNewVault && (
              <div className="mt-4 border-t border-rule pt-4">
                <label htmlFor="new-vault-id" className="block text-xs font-medium text-ink">
                  New vault identifier (created on first write as admin)
                </label>
                <input
                  id="new-vault-id"
                  type="text"
                  value={customVaultInput}
                  onChange={(e) => setCustomVaultInput(e.target.value)}
                  placeholder="legal_compliance"
                  className="mt-1.5 h-10 w-full rounded-xl border border-ink/12 bg-paper-2 px-3.5 font-mono text-xs text-ink"
                />
              </div>
            )}
          </div>

          {/* Write Fact Form */}
          <form
            onSubmit={handleWrite}
            className="rounded-[24px] bg-paper p-6 shadow-[0_10px_30px_-14px_rgba(11,12,15,0.08)] ring-1 ring-ink/6"
          >
            <div className="flex items-baseline justify-between gap-2">
              <h2 className="text-sm font-semibold text-ink">
                Write fact to{" "}
                <code className="font-mono text-signal">
                  {showNewVault && customVaultInput.trim()
                    ? customVaultInput.trim()
                    : selectedVault}
                </code>
              </h2>
              <span className="text-xs text-muted">Closed-form + refine</span>
            </div>

            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div>
                <label htmlFor="wf-entity" className="block text-xs text-ink-2">
                  Entity
                </label>
                <input
                  id="wf-entity"
                  type="text"
                  required
                  placeholder="Entity name"
                  value={entity}
                  onChange={(e) => setEntity(e.target.value)}
                  className="mt-1 h-10 w-full rounded-xl border border-ink/12 bg-paper-2 px-3 text-sm text-ink"
                />
              </div>
              <div>
                <label htmlFor="wf-relation" className="block text-xs text-ink-2">
                  Relation
                </label>
                <input
                  id="wf-relation"
                  type="text"
                  required
                  placeholder="country"
                  value={relation}
                  onChange={(e) => setRelation(e.target.value)}
                  className="mt-1 h-10 w-full rounded-xl border border-ink/12 bg-paper-2 px-3 text-sm text-ink"
                />
              </div>
              <div>
                <label htmlFor="wf-value" className="block text-xs text-ink-2">
                  Value
                </label>
                <input
                  id="wf-value"
                  type="text"
                  required
                  placeholder="Value"
                  value={value}
                  onChange={(e) => setValue(e.target.value)}
                  className="mt-1 h-10 w-full rounded-xl border border-ink/12 bg-paper-2 px-3 text-sm text-ink"
                />
              </div>
            </div>

            <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
              <div className="inline-flex items-center gap-1 rounded-full bg-paper-2 p-1">
                {WRITE_MODES.map((m, idx) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setModeIdx(idx)}
                    className={`h-8 rounded-full px-3 text-xs transition-colors ${
                      modeIdx === idx
                        ? "bg-ink font-medium text-paper"
                        : "text-ink-2 hover:text-ink"
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              <button
                type="submit"
                disabled={!online || writing}
                className="h-9 rounded-full bg-ink px-5 text-xs font-medium text-paper transition-colors hover:bg-ink/85"
              >
                {writing ? "Writing…" : "Write to RAM vault"}
              </button>
            </div>
          </form>

          {/* Active Facts Table */}
          <div className="rounded-[24px] bg-paper p-6 shadow-[0_10px_30px_-14px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-sm font-semibold text-ink">
                Active facts in <code className="font-mono">{selectedVault}</code>
              </h2>
              <span className="text-xs text-muted tabular-nums">
                {loadingFacts ? "Loading…" : `${facts.length} stored`}
              </span>
            </div>

            {lastEraseMsg && (
              <div className="mt-3 rounded-xl bg-signal-soft px-3.5 py-2 text-xs font-medium text-signal tabular-nums">
                {lastEraseMsg}
              </div>
            )}

            <div className="mt-4 overflow-x-auto">
              <table className="w-full min-w-[460px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-rule text-muted">
                    <th className="py-2 pr-2 font-semibold">Key</th>
                    <th className="px-2 py-2 font-semibold">Value</th>
                    <th className="px-2 py-2 text-right font-semibold">Write ms</th>
                    <th className="py-2 pl-2 text-right font-semibold">Erase</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-rule">
                  <AnimatePresence initial={false}>
                    {facts.map((f) => (
                      <motion.tr
                        key={f.key}
                        initial={{ opacity: 0, y: -4 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0, x: 20 }}
                        transition={{ duration: 0.18 }}
                      >
                        <td className="py-3 pr-2">
                          <code className="font-mono text-ink">{f.key}</code>
                        </td>
                        <td className="px-2 py-3 font-medium text-ink">{f.value}</td>
                        <td className="px-2 py-3 text-right text-ink-2 tabular-nums">
                          {f.write_ms.toFixed(1)}
                        </td>
                        <td className="py-3 pl-2 text-right">
                          <button
                            type="button"
                            onClick={() => handleDelete(f)}
                            aria-label={`Physically erase ${f.key}`}
                            className="inline-flex h-7 items-center gap-1 rounded-full bg-paper-2 px-3 text-xs font-medium text-ink transition-colors hover:bg-ink hover:text-paper"
                          >
                            <Trash2 className="h-3 w-3" />
                            <span>Delete</span>
                          </button>
                        </td>
                      </motion.tr>
                    ))}
                  </AnimatePresence>
                  {facts.length === 0 && (
                    <tr>
                      <td colSpan={4} className="py-6 text-center text-xs text-muted">
                        No facts in this vault yet. Write one above or click Seed demo vaults.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* RIGHT PANE */}
        <section className="min-w-0 rounded-[24px] bg-paper p-6 shadow-[0_10px_30px_-14px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-rule pb-4">
            <div>
              <h2 className="text-sm font-semibold text-ink">Active RBAC role</h2>
              <p className="text-xs text-ink-2">
                Switch role to test physical vault isolation on live inference.
              </p>
            </div>
            <div className="inline-flex items-center gap-1 rounded-full bg-paper-2 p-1">
              {(["employee", "executive", "admin"] as Role[]).map((r) => (
                <button
                  key={r}
                  type="button"
                  onClick={() => setRole(r)}
                  className={`h-8 rounded-full px-3.5 text-xs font-medium transition-colors ${
                    role === r ? "bg-ink text-paper" : "text-ink-2 hover:text-ink"
                  }`}
                >
                  {r.charAt(0).toUpperCase() + r.slice(1)}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-4 flex flex-wrap gap-2">
            {DEMO_CHIPS.map((chip) => (
              <button
                key={chip.label}
                type="button"
                disabled={!online || querying}
                onClick={() => {
                  setPrompt(chip.prompt);
                  sendPrompt(chip.prompt);
                }}
                className="rounded-full bg-paper-2 px-3.5 py-1.5 text-xs font-medium text-ink transition-colors hover:bg-paper-3"
              >
                {chip.label}
              </button>
            ))}
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendPrompt(prompt);
            }}
            className="mt-4 flex gap-2"
          >
            <label htmlFor="console-prompt" className="sr-only">
              Prompt
            </label>
            <input
              id="console-prompt"
              type="text"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Ask a direct or 2-hop question…"
              className="h-11 min-w-0 flex-1 rounded-full border border-ink/12 bg-paper-2 px-4 text-sm text-ink"
            />
            <button
              type="submit"
              disabled={!online || querying}
              className="inline-flex h-11 items-center gap-1.5 whitespace-nowrap rounded-full bg-ink px-5 text-sm font-medium text-paper hover:bg-ink/85"
            >
              <Send className="h-3.5 w-3.5 text-[#10B981]" aria-hidden="true" />
              <span>{querying ? "Running…" : "Send"}</span>
            </button>
          </form>

          <div className="mt-6 space-y-4">
            <AnimatePresence initial={false}>
              {turns.map((t) => {
                const injected = Boolean(t.response.matched_vault);
                const blocked = !injected && blockedVaultNames.length > 0;
                return (
                  <motion.article
                    key={t.id}
                    initial={{ opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.2 }}
                    className="rounded-2xl bg-paper-2 p-4"
                  >
                    <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs text-muted">
                      <span className="font-medium text-ink">Role: {t.role}</span>
                      <span className="tabular-nums">{t.response.latency_ms.toFixed(1)} ms</span>
                    </div>
                    <p className="mt-2 text-sm font-medium text-ink">{t.prompt}</p>
                    <div className="mt-2 rounded-xl bg-paper px-4 py-3 text-sm text-ink">
                      {t.response.answer || "(empty output)"}
                    </div>

                    <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-ink-2 tabular-nums">
                      <span
                        className={`rounded-full px-2.5 py-0.5 font-medium ${
                          injected
                            ? "bg-signal-soft text-signal"
                            : "bg-paper text-ink"
                        }`}
                      >
                        {injected
                          ? `Injected: ${t.response.matched_vault}`
                          : blocked
                          ? `Blocked: ${blockedVaultNames.join(", ")}`
                          : "No vault match"}
                      </span>
                      <span>
                        Key: <code className="font-mono">{t.response.matched_key ?? "none"}</code>
                      </span>
                      <span>Tokens: {t.response.prompt_tokens}</span>
                    </div>
                  </motion.article>
                );
              })}
            </AnimatePresence>

            {turns.length === 0 && (
              <div className="rounded-2xl bg-paper-2/70 p-10 text-center text-sm text-muted">
                Submit a query above or click a demo prompt chip once your local engine is running.
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
