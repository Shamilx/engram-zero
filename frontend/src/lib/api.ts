const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export type Role = "employee" | "executive" | "admin";

export interface ChainStatus {
  valid: boolean;
  entries: number;
  total_records?: number;
  broken_at: number | null;
  corrupted_index?: number | null;
  head_hash?: string;
}

export interface HealthResponse {
  status: string;
  demo_mode: boolean;
  model_id: string;
  arch_class: string;
  model_fingerprint: string;
  device: string;
  dtype: string;
  hook_layer: string;
  hidden_size: number;
  roles: string[];
  audit_chain: ChainStatus;
}

export interface VaultSummary {
  vault_id: string;
  authorized: boolean;
  facts_count: number | null;
  ram_mb: number;
  collision_rate_pct: number | null;
}

export interface VaultFact {
  key: string;
  entity: string;
  relation: string;
  value: string;
  updated_at: number;
  steps: number;
  write_ms: number;
}

export interface QueryResponse {
  answer: string;
  role: string;
  authorized_vaults: string[];
  matched_vault: string | null;
  matched_key: string | null;
  route_method: string;
  route_confidence: number;
  prompt_tokens: number;
  latency_ms: number;
}

export interface ArenaResponse {
  engram: {
    answer: string;
    latency_ms: number;
    prompt_tokens: number;
    matched_vault: string | null;
    matched_key: string | null;
    injected: boolean;
  };
  rag: {
    answer: string;
    latency_ms: number;
    prompt_tokens: number;
    facts_stuffed: number;
  };
  speedup_ratio: number;
  token_reduction_pct: number;
}

export interface ExtractedFactItem {
  entity: string;
  relation: string;
  value: string;
  source_span: string;
}

export interface SyncReport {
  vault_id: string;
  added: number;
  updated: number;
  deleted: number;
  skipped: number;
  total_time_ms: number;
  delete_latencies_ms: number[];
}

export interface AuditEntry {
  seq: number;
  timestamp: number;
  action: string;
  vault_id: string;
  key_hash: string;
  latency_ms: number;
  operator: string;
  role: string;
  detail: string;
  entry_hash: string;
}

export interface StressMilestone {
  facts_written: number;
  occupancy_pct: number;
  measured_collision_pct: number;
  theoretical_collision_pct: number;
  avg_write_ms: number;
  sparse_disk_mb: number;
  ram_mb: number;
  decode_latency_ms: number;
  prompt_tokens: number;
}

export interface StressReportResponse {
  available: boolean;
  path?: string;
  command?: string;
  error?: string;
  report?: {
    model_id: string;
    quantization: string;
    hook_layer: string;
    mode: string;
    num_buckets: number;
    total_facts: number;
    avg_write_ms: number;
    avg_delete_ms: number;
    milestones: StressMilestone[];
  };
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export const api = {
  baseUrl: API_BASE,
  health: () => req<HealthResponse>("/api/health"),
  vaults: (role: Role) =>
    req<{ role: string; vaults: VaultSummary[] }>("/api/vaults", {
      headers: { "X-Engram-Role": role },
    }),
  vaultFacts: (vaultId: string, role: Role) =>
    req<{ vault_id: string; facts: VaultFact[] }>(
      `/api/vaults/${encodeURIComponent(vaultId)}/facts`,
      { headers: { "X-Engram-Role": role } }
    ),
  writeFact: (
    role: Role,
    body: { vault_id: string; entity: string; relation: string; value: string; steps: number; mode?: string }
  ) =>
    req<{
      vault_id: string;
      key: string;
      mode: string;
      steps: number;
      write_ms: number;
      final_loss: number;
      overwritten: boolean;
      collision_rate_pct: number;
    }>("/api/write", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Engram-Role": role },
      body: JSON.stringify(body),
    }),
  deleteFact: (role: Role, body: { vault_id: string; entity: string; relation: string }) =>
    req<{ vault_id: string; key: string; erase_ms: number; remaining_facts: number }>("/api/delete", {
      method: "DELETE",
      headers: { "Content-Type": "application/json", "X-Engram-Role": role },
      body: JSON.stringify(body),
    }),
  query: (role: Role, prompt: string) =>
    req<QueryResponse>("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Engram-Role": role },
      body: JSON.stringify({ prompt, max_new_tokens: 24 }),
    }),
  arenaCompare: (role: Role, prompt: string) =>
    req<ArenaResponse>("/v1/arena/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Engram-Role": role },
      body: JSON.stringify({ prompt, role, max_new_tokens: 24 }),
    }),
  seedDemo: (mode = "balanced") =>
    req<{ seeded: number; total_ms: number; facts: { vault_id: string; key: string; write_ms: number }[] }>(
      "/v1/demo/seed",
      {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Engram-Role": "admin" },
        body: JSON.stringify({ mode }),
      }
    ),
  extractFacts: (text: string) =>
    req<{ extraction_ms: number; count: number; facts: ExtractedFactItem[] }>("/v1/ingest/extract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    }),
  extractFile: async (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(`${API_BASE}/v1/ingest/extract-file`, {
      method: "POST",
      body: fd,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    return res.json() as Promise<{
      filename: string;
      extraction_ms: number;
      count: number;
      facts: ExtractedFactItem[];
    }>;
  },
  commitFacts: (
    role: Role,
    vault_id: string,
    facts: { entity: string; relation: string; value: string }[],
    mode = "balanced"
  ) =>
    req<{
      vault_id: string;
      committed: number;
      total_write_ms: number;
      results: { key: string; write_ms: number; steps: number; final_loss: number; overwritten: boolean }[];
    }>("/v1/ingest/commit", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Engram-Role": role },
      body: JSON.stringify({ vault_id, facts, mode }),
    }),
  syncFacts: (
    role: Role,
    vault_id: string,
    facts: { entity: string; relation: string; value: string }[],
    prune_missing = false,
    mode = "balanced"
  ) =>
    req<SyncReport>("/v1/ingest/sync", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Engram-Role": role },
      body: JSON.stringify({ vault_id, facts, prune_missing, mode }),
    }),
  audit: (limit = 50) =>
    req<{ chain: ChainStatus; entries: AuditEntry[] }>(`/api/audit?limit=${limit}`),
  verifyAudit: () => req<ChainStatus>("/v1/audit/verify"),
  certificateUrl: (auditHash: string) =>
    `${API_BASE}/v1/audit/certificate/${encodeURIComponent(auditHash)}`,
  fetchCertificate: (auditHash: string) =>
    req<Record<string, unknown>>(`/v1/audit/certificate/${encodeURIComponent(auditHash)}`),
  stressReport: () => req<StressReportResponse>("/v1/benchmarks/stress"),
};
