"use client";

import { useState } from "react";
import { FileText, Plus, Trash2, Upload } from "lucide-react";
import { api, ExtractedFactItem, SyncReport } from "@/lib/api";
import { useConsole } from "@/components/ConsoleContext";

const SAMPLE_MEMO = `INTERNAL M&A BRIEFING (AIR-GAPPED)
ProjectValkyrie was relocated to France for European regulatory review.
ProjectValkyrie uses Japanese internally with the Tokyo desk.
HeliosTarget is headquartered in Italy.
MeridianHQ operates in Germany and conducts daily operations in English.`;

export default function IngestPage() {
  const { online, role, vaults, refreshAll, setStatusBanner } = useConsole();
  const [text, setText] = useState<string>("");
  const [targetVault, setTargetVault] = useState<string>("exec_mergers");
  const [rows, setRows] = useState<ExtractedFactItem[]>([]);
  const [extracting, setExtracting] = useState<boolean>(false);
  const [committing, setCommitting] = useState<boolean>(false);
  const [extractMs, setExtractMs] = useState<number | null>(null);
  const [syncReport, setSyncReport] = useState<SyncReport | null>(null);

  const authorizedVaults = vaults.filter((v) => v.authorized);

  const handleExtractText = async () => {
    if (!text.trim() || !online) return;
    setExtracting(true);
    setSyncReport(null);
    setStatusBanner(null);
    try {
      const res = await api.extractFacts(text.trim());
      setRows(res.facts);
      setExtractMs(res.extraction_ms);
      setStatusBanner(
        `Extracted ${res.count} structured triples offline in ${res.extraction_ms.toFixed(1)} ms.`
      );
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Extraction failed.");
    } finally {
      setExtracting(false);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !online) return;
    setExtracting(true);
    setSyncReport(null);
    setStatusBanner(`Extracting facts from ${file.name} offline…`);
    try {
      const res = await api.extractFile(file);
      setRows(res.facts);
      setExtractMs(res.extraction_ms);
      setStatusBanner(
        `Extracted ${res.count} triples from ${res.filename} in ${res.extraction_ms.toFixed(1)} ms.`
      );
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "File extraction failed.");
    } finally {
      setExtracting(false);
      e.target.value = "";
    }
  };

  const updateRow = (idx: number, field: keyof ExtractedFactItem, val: string) => {
    setRows((prev) => prev.map((r, i) => (i === idx ? { ...r, [field]: val } : r)));
  };

  const removeRow = (idx: number) => {
    setRows((prev) => prev.filter((_, i) => i !== idx));
  };

  const addEmptyRow = () => {
    setRows((prev) => [...prev, { entity: "", relation: "", value: "", source_span: "manual" }]);
  };

  const handleCommit = async (useSync: boolean) => {
    const valid = rows
      .filter((r) => r.entity.trim() && r.relation.trim() && r.value.trim())
      .map((r) => ({
        entity: r.entity.trim(),
        relation: r.relation.trim(),
        value: r.value.trim(),
      }));
    if (valid.length === 0 || !online) return;

    setCommitting(true);
    setSyncReport(null);
    try {
      if (useSync) {
        const rep = await api.syncFacts(role, targetVault, valid, false, "balanced");
        setSyncReport(rep);
        setStatusBanner(
          `Idempotent sync to ${rep.vault_id}: +${rep.added} added, ${rep.updated} updated, ${rep.skipped} skipped (${rep.total_time_ms.toFixed(1)} ms).`
        );
      } else {
        const res = await api.commitFacts(role, targetVault, valid, "balanced");
        setStatusBanner(
          `Committed ${res.committed} facts to ${res.vault_id} in ${(res.total_write_ms / 1000).toFixed(2)} s.`
        );
      }
      await refreshAll();
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Commit failed.");
    } finally {
      setCommitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h1 className="text-2xl font-semibold tracking-[-0.03em] text-ink">
            Offline Document-to-Vault Ingestion
          </h1>
          <p className="mt-1 text-sm text-ink-2">
            Extracts structured triples using your loaded local model with hooks bypassed.
          </p>
        </div>
        <code className="rounded-full bg-paper px-3 py-1 font-mono text-xs text-muted ring-1 ring-ink/6">
          POST /v1/ingest/extract + commit
        </code>
      </div>

      {/* Input Panel */}
      <section className="rounded-[24px] bg-paper p-6 shadow-[0_10px_30px_-14px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setText(SAMPLE_MEMO)}
              className="inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-full bg-paper-2 px-4 text-xs font-medium text-ink transition-colors hover:bg-paper-3"
            >
              <FileText className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Load sample memo</span>
            </button>

            <label className="inline-flex h-9 cursor-pointer items-center gap-1.5 rounded-full bg-paper-2 px-4 text-xs font-medium text-ink transition-colors hover:bg-paper-3">
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Upload .txt / .md / .pdf</span>
              <input
                type="file"
                accept=".txt,.md,.pdf"
                disabled={!online || extracting}
                onChange={handleFileUpload}
                className="sr-only"
              />
            </label>
          </div>

          <label className="flex items-center gap-2 text-xs text-ink-2">
            <span>Target vault</span>
            <select
              value={targetVault}
              onChange={(e) => setTargetVault(e.target.value)}
              className="h-9 rounded-full border border-ink/12 bg-paper-2 px-3.5 font-mono text-xs text-ink"
            >
              {(authorizedVaults.length > 0
                ? authorizedVaults
                : [{ vault_id: "exec_mergers" }, { vault_id: "public_ops" }]
              ).map((v) => (
                <option key={v.vault_id} value={v.vault_id}>
                  {v.vault_id}
                </option>
              ))}
            </select>
          </label>
        </div>

        <label htmlFor="ingest-memo" className="sr-only">
          Unstructured memo or policy text
        </label>
        <textarea
          id="ingest-memo"
          rows={5}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Paste an internal memo, legal brief, or policy document…"
          className="mt-4 w-full rounded-2xl border border-ink/10 bg-paper-2 p-4 text-sm leading-relaxed text-ink"
        />

        <div className="mt-4 flex items-center justify-between gap-3">
          <span className="text-xs text-muted tabular-nums">
            {extractMs !== null
              ? `Last extraction: ${extractMs.toFixed(1)} ms`
              : "100% local execution"}
          </span>
          <button
            type="button"
            disabled={!online || extracting || !text.trim()}
            onClick={handleExtractText}
            className="h-10 rounded-full bg-ink px-5 text-xs font-medium text-paper hover:bg-ink/85"
          >
            {extracting ? "Extracting offline…" : "Extract facts (offline)"}
          </button>
        </div>
      </section>

      {/* Preview Table */}
      <section className="rounded-[24px] bg-paper p-6 shadow-[0_10px_30px_-14px_rgba(11,12,15,0.08)] ring-1 ring-ink/6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-ink">
              Extracted triples preview ({rows.length})
            </h2>
            <p className="text-xs text-ink-2">
              Review, edit, or remove rows before writing into{" "}
              <code className="font-mono text-signal">{targetVault}</code>.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={addEmptyRow}
              className="inline-flex h-9 items-center gap-1 rounded-full bg-paper-2 px-3.5 text-xs font-medium text-ink hover:bg-paper-3"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Add row</span>
            </button>
            <button
              type="button"
              disabled={!online || committing || rows.length === 0}
              onClick={() => handleCommit(true)}
              className="h-9 rounded-full bg-paper-2 px-4 text-xs font-medium text-ink hover:bg-paper-3"
            >
              Idempotent sync
            </button>
            <button
              type="button"
              disabled={!online || committing || rows.length === 0}
              onClick={() => handleCommit(false)}
              className="h-9 rounded-full bg-ink px-4 text-xs font-medium text-paper hover:bg-ink/85"
            >
              {committing ? "Writing…" : "Commit to vault"}
            </button>
          </div>
        </div>

        {syncReport && (
          <div className="mt-4 rounded-xl bg-signal-soft px-4 py-3 text-xs font-medium text-signal tabular-nums">
            Sync report ({syncReport.vault_id}): added {syncReport.added}, updated {syncReport.updated}, skipped {syncReport.skipped}, deleted {syncReport.deleted} ({syncReport.total_time_ms.toFixed(1)} ms)
          </div>
        )}

        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[640px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-rule text-muted">
                <th className="py-2 pr-2 font-semibold">Entity</th>
                <th className="px-2 py-2 font-semibold">Relation</th>
                <th className="px-2 py-2 font-semibold">Value</th>
                <th className="px-2 py-2 font-semibold">Source span</th>
                <th className="py-2 pl-2 text-right font-semibold">Remove</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule">
              {rows.map((row, idx) => (
                <tr key={idx}>
                  <td className="py-2.5 pr-2">
                    <input
                      aria-label={`Entity row ${idx + 1}`}
                      value={row.entity}
                      onChange={(e) => updateRow(idx, "entity", e.target.value)}
                      className="h-9 w-full rounded-xl border border-ink/10 bg-paper-2 px-3 text-xs text-ink"
                    />
                  </td>
                  <td className="px-2 py-2.5">
                    <input
                      aria-label={`Relation row ${idx + 1}`}
                      value={row.relation}
                      onChange={(e) => updateRow(idx, "relation", e.target.value)}
                      className="h-9 w-full rounded-xl border border-ink/10 bg-paper-2 px-3 font-mono text-xs text-ink"
                    />
                  </td>
                  <td className="px-2 py-2.5">
                    <input
                      aria-label={`Value row ${idx + 1}`}
                      value={row.value}
                      onChange={(e) => updateRow(idx, "value", e.target.value)}
                      className="h-9 w-full rounded-xl border border-ink/10 bg-paper-2 px-3 text-xs text-ink"
                    />
                  </td>
                  <td className="px-2 py-2.5 text-ink-2">{row.source_span}</td>
                  <td className="py-2.5 pl-2 text-right">
                    <button
                      type="button"
                      onClick={() => removeRow(idx)}
                      aria-label={`Remove row ${idx + 1}`}
                      className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-paper-2 text-ink-2 hover:bg-ink hover:text-paper"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </td>
                </tr>
              ))}
              {rows.length === 0 && (
                <tr>
                  <td colSpan={5} className="py-8 text-center text-xs text-muted">
                    No extracted triples yet. Paste text or upload a document to extract facts offline.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
