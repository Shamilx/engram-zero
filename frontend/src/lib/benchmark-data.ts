/**
 * Verified experimental results for Engram Zero (Shamil Shamiyev).
 * Sources:
 * 1) MQuAKE-CF-3k filtered base-known 2-hop subset (N=50 + 20 locality controls),
 *    100% frozen Qwen/Qwen2.5-3B (Layer 12/36), Colab T4 (bfloat16) & RTX 4070 (bfloat16).
 * 2) Instruct & 4-bit T4 suite (N=10): Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct (4-bit),
 *    and Llama-3.1-8B-Instruct (4-bit).
 * Zero invented numbers.
 */

export interface MethodBenchmarkRow {
  id: string;
  method: string;
  shortLabel: string;
  hardware: string;
  directPct: number;
  multiHopPct: number;
  hop2RetentionPct: number;
  localityPct: number;
  promptTokens: number;
  decodeMs: number;
  writeSecPerFact: number | null;
  totalAdaptSec: number | null;
  category: "engram" | "rag" | "lora" | "base";
  highlight?: boolean;
}

export interface Instruct4BitRow {
  model: string;
  precision: string;
  directPct: string;
  twoHopPct: string;
  deleteMs: string;
  postDeleteBleed: string;
  speedupVsRag10: string;
}

export const INSTRUCT_4BIT_BENCHMARKS: Instruct4BitRow[] = [
  {
    model: "Qwen2.5-3B-Instruct",
    precision: "bf16 (T4, N=10)",
    directPct: "100%",
    twoHopPct: "90%",
    deleteMs: "0.133 ms",
    postDeleteBleed: "0 / 10",
    speedupVsRag10: "Baseline",
  },
  {
    model: "Qwen2.5-7B-Instruct",
    precision: "4-bit NF4 (T4, N=10)",
    directPct: "100%",
    twoHopPct: "100%",
    deleteMs: "0.153 ms",
    postDeleteBleed: "0 / 10",
    speedupVsRag10: "2.16x vs RAG-10",
  },
  {
    model: "Llama-3.1-8B-Instruct",
    precision: "4-bit NF4 (T4, N=10)",
    directPct: "100%",
    twoHopPct: "100%",
    deleteMs: "0.157 ms",
    postDeleteBleed: "0 / 10",
    speedupVsRag10: "2.09x vs RAG-10",
  },
];

export const MQUAKE_BENCHMARKS: MethodBenchmarkRow[] = [
  {
    id: "engram-cf-8",
    method: "Writable Engram (L12, CF + 8 steps)",
    shortLabel: "Engram CF+8",
    hardware: "Colab T4",
    directPct: 78.0,
    multiHopPct: 88.0,
    hop2RetentionPct: 100.0,
    localityPct: 100.0,
    promptTokens: 18.7,
    decodeMs: 294.5,
    writeSecPerFact: 2.552,
    totalAdaptSec: 127.6,
    category: "engram",
    highlight: true,
  },
  {
    id: "engram-cf-4",
    method: "Writable Engram (L12, CF + 4 steps)",
    shortLabel: "Engram CF+4",
    hardware: "Colab T4",
    directPct: 66.0,
    multiHopPct: 86.0,
    hop2RetentionPct: 100.0,
    localityPct: 100.0,
    promptTokens: 18.7,
    decodeMs: 296.0,
    writeSecPerFact: 1.538,
    totalAdaptSec: 76.9,
    category: "engram",
  },
  {
    id: "engram-rand-48-t4",
    method: "Writable Engram (L12, Rand + 48 steps)",
    shortLabel: "Engram 48-st (T4)",
    hardware: "Colab T4",
    directPct: 96.0,
    multiHopPct: 80.0,
    hop2RetentionPct: 100.0,
    localityPct: 100.0,
    promptTokens: 18.7,
    decodeMs: 334.5,
    writeSecPerFact: 12.36,
    totalAdaptSec: 618.02,
    category: "engram",
  },
  {
    id: "engram-rand-48-4070",
    method: "Writable Engram (L12, Rand + 48 steps)",
    shortLabel: "Engram 48-st (4070)",
    hardware: "RTX 4070",
    directPct: 96.0,
    multiHopPct: 76.0,
    hop2RetentionPct: 100.0,
    localityPct: 100.0,
    promptTokens: 18.7,
    decodeMs: 295.0,
    writeSecPerFact: 4.92,
    totalAdaptSec: 246.0,
    category: "engram",
  },
  {
    id: "engram-cf-0",
    method: "Writable Engram (L12, Closed-Form 0-step)",
    shortLabel: "Engram CF 0-st",
    hardware: "Colab T4",
    directPct: 24.0,
    multiHopPct: 66.0,
    hop2RetentionPct: 100.0,
    localityPct: 100.0,
    promptTokens: 18.7,
    decodeMs: 299.4,
    writeSecPerFact: 0.52,
    totalAdaptSec: 25.99,
    category: "engram",
  },
  {
    id: "rag-1",
    method: "In-Context RAG-1 (Oracle Single Fact)",
    shortLabel: "RAG-1 Oracle",
    hardware: "Colab T4",
    directPct: 92.0,
    multiHopPct: 64.0,
    hop2RetentionPct: 100.0,
    localityPct: 100.0,
    promptTokens: 33.6,
    decodeMs: 431.3,
    writeSecPerFact: null,
    totalAdaptSec: 0.0,
    category: "rag",
  },
  {
    id: "rag-50",
    method: "In-Context RAG-50 (All 50 Facts Stuffed)",
    shortLabel: "RAG-50",
    hardware: "Colab T4",
    directPct: 98.0,
    multiHopPct: 24.0,
    hop2RetentionPct: 82.0,
    localityPct: 65.0,
    promptTokens: 668.7,
    decodeMs: 1987.8,
    writeSecPerFact: null,
    totalAdaptSec: 0.0,
    category: "rag",
  },
  {
    id: "lora",
    method: "Online LoRA (r=8, 10 epochs)",
    shortLabel: "Online LoRA",
    hardware: "Colab T4",
    directPct: 98.0,
    multiHopPct: 14.0,
    hop2RetentionPct: 38.0,
    localityPct: 25.0,
    promptTokens: 18.7,
    decodeMs: 912.7,
    writeSecPerFact: 6.238,
    totalAdaptSec: 311.92,
    category: "lora",
  },
  {
    id: "base",
    method: "Frozen Base Model (Qwen2.5-3B, Unedited)",
    shortLabel: "Frozen Base",
    hardware: "Colab T4",
    directPct: 2.0,
    multiHopPct: 0.0,
    hop2RetentionPct: 100.0,
    localityPct: 100.0,
    promptTokens: 18.7,
    decodeMs: 321.3,
    writeSecPerFact: null,
    totalAdaptSec: 0.0,
    category: "base",
  },
];

export const SPEED_ACCURACY_CURVE = [
  {
    label: "CF 0-step",
    steps: 0,
    writeSec: 0.52,
    speedupVs48: "23.8x",
    multiHopPct: 66.0,
    directPct: 24.0,
  },
  {
    label: "CF + 4 steps",
    steps: 4,
    writeSec: 1.54,
    speedupVs48: "8.0x",
    multiHopPct: 86.0,
    directPct: 66.0,
  },
  {
    label: "CF + 8 steps",
    steps: 8,
    writeSec: 2.55,
    speedupVs48: "4.8x",
    multiHopPct: 88.0,
    directPct: 78.0,
  },
  {
    label: "Rand + 48 steps",
    steps: 48,
    writeSec: 12.36,
    speedupVs48: "1.0x",
    multiHopPct: 80.0,
    directPct: 96.0,
  },
];

export const EXP6_LIFECYCLE_SCORECARD = [
  { metric: "Overwritten direct recall (B1 to B2)", value: "3 / 3 (100%)", note: "In-place bucket update" },
  { metric: "Overwritten 2-hop composition (A to C2)", value: "3 / 3 (100%)", note: "No base weight retraining" },
  { metric: "Stale C1 bleed after overwrite", value: "0 / 3 (0.0%)", note: "Complete suppression" },
  { metric: "Same-entity untouched attribute (language)", value: "3 / 3 (100%)", note: "entity::relation keying" },
  { metric: "Untouched entities & old-world retention", value: "5 / 5 (100%)", note: "Zero collateral drift" },
  { metric: "Physical delete latency (zero_key)", value: "0.0861 ms", note: "CPU RAM slice zeroing" },
  { metric: "Hash collision rate (H=4, B=4096)", value: "0.00%", note: "BLAKE2b deterministic" },
];

export const POS0_SINK_DATA = [
  {
    label: 'Isolated 1-token prompt (" France", pos=0)',
    norm: 3720.07,
    rangeText: "3,720.07",
    note: "~65x attention-sink outlier at position 0",
    isOutlier: true,
  },
  {
    label: "Normal entity residual norm (pos > 0)",
    norm: 56.9,
    rangeText: "51.79 to 62.06",
    note: "Natural Layer 12/36 residual magnitude",
    isOutlier: false,
  },
  {
    label: 'Neutral template ("The country is France", pos > 0)',
    norm: 39.9,
    rangeText: "38.02 to 41.79",
    note: "Aligned target extraction used by Engram Zero",
    isOutlier: false,
  },
];

export const SAMPLE_ERASURE_CERTIFICATE = {
  certificate_version: "1.0",
  event_type: "PHYSICAL_WEIGHT_SLICE_ZEROING",
  vault_id: "exec_mergers",
  key_sha256: "9b74c9897bac770ffc029102a200c5de9a3c4a2b17f6f2e2d8c7a3e8b5f1c042",
  erasure_latency_ms: 0.133,
  timestamp_utc: "2026-12-24T07:45:23.000000+00:00",
  operator: "compliance_officer",
  role: "admin",
  model_fingerprint: "sha256:4f8d2c9e1a6b7c3d",
  prev_audit_hash: "0000000000000000000000000000000000000000000000000000000000000000",
  audit_hash: "c4e2a8f9103b74d56e8c2f109a4b7d3e5f8a2c1d6e9b0a3f4c7d8e1b2a5c6d90",
  chain_verified: true,
};
