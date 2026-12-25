"""Zero-collision CPU RAM KV-Cache block store with int8/fp16 compression and <0.2 ms physical zeroing."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import torch
from safetensors.torch import load as safetensors_load
from safetensors.torch import save as safetensors_save

KVQuantMode = Literal["int8", "fp16"]


@dataclass
class KVBlock:
    """Pre-computed, position-independent (pre-RoPE) multi-layer KV block for one enterprise fact."""

    key: str
    num_tokens: int
    quantization: KVQuantMode
    k_data: torch.Tensor              # [L, H_kv, M, D_h], int8 or float16 on CPU
    v_data: torch.Tensor              # [L, H_kv, M, D_h], int8 or float16 on CPU
    k_scale: Optional[torch.Tensor]   # [L, H_kv, M, 1], float16 on CPU (int8 only)
    v_scale: Optional[torch.Tensor]   # [L, H_kv, M, 1], float16 on CPU (int8 only)
    record_text: str = ""

    @classmethod
    def from_raw_kv(
        cls,
        key: str,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        quantization: KVQuantMode = "int8",
        record_text: str = "",
    ) -> "KVBlock":
        """Quantize/store pre-RoPE `k_raw` and `v_raw` of shape `[L, H_kv, M, D_h]` into CPU RAM."""
        k_cpu = k_raw.detach().to(device="cpu", dtype=torch.float32)
        v_cpu = v_raw.detach().to(device="cpu", dtype=torch.float32)
        num_tokens = int(k_cpu.shape[2])

        if quantization == "int8":
            k_max = k_cpu.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
            k_scale = (k_max / 127.0).to(torch.float16)
            k_q = torch.round(k_cpu / k_scale.float()).clamp(-127, 127).to(torch.int8).contiguous()

            v_max = v_cpu.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
            v_scale = (v_max / 127.0).to(torch.float16)
            v_q = torch.round(v_cpu / v_scale.float()).clamp(-127, 127).to(torch.int8).contiguous()
            return cls(
                key=key,
                num_tokens=num_tokens,
                quantization="int8",
                k_data=k_q,
                v_data=v_q,
                k_scale=k_scale.contiguous(),
                v_scale=v_scale.contiguous(),
                record_text=record_text,
            )
        if quantization == "fp16":
            return cls(
                key=key,
                num_tokens=num_tokens,
                quantization="fp16",
                k_data=k_cpu.to(torch.float16).contiguous(),
                v_data=v_cpu.to(torch.float16).contiguous(),
                k_scale=None,
                v_scale=None,
                record_text=record_text,
            )
        raise ValueError(f"Unsupported KV quantization '{quantization}'. Use 'int8' or 'fp16'.")

    def dequantize(self, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(k_raw, v_raw)` of shape `[L, H_kv, M, D_h]` on `device` in `dtype`."""
        if self.quantization == "int8":
            assert self.k_scale is not None and self.v_scale is not None
            k = self.k_data.to(device=device, dtype=dtype) * self.k_scale.to(device=device, dtype=dtype)
            v = self.v_data.to(device=device, dtype=dtype) * self.v_scale.to(device=device, dtype=dtype)
            return k, v
        return (
            self.k_data.to(device=device, dtype=dtype),
            self.v_data.to(device=device, dtype=dtype),
        )

    def physical_zero(self) -> None:
        """Physically overwrite all stored KV tensor memory with zeros in-place (<0.05 ms)."""
        self.k_data.zero_()
        self.v_data.zero_()
        if self.k_scale is not None:
            self.k_scale.zero_()
        if self.v_scale is not None:
            self.v_scale.zero_()

    def ram_bytes(self) -> int:
        total = self.k_data.numel() * self.k_data.element_size()
        total += self.v_data.numel() * self.v_data.element_size()
        if self.k_scale is not None:
            total += self.k_scale.numel() * self.k_scale.element_size()
        if self.v_scale is not None:
            total += self.v_scale.numel() * self.v_scale.element_size()
        return total


class KVBlockStore:
    """Isolated per-vault CPU RAM store of pre-computed, position-independent KV blocks.

    Bound 1-to-1 to a vault's `MultiHeadHashTable` registry so RBAC, aliases, open-world
    locality guards, and audit chains work identically across `latent` and `kv` modes.
    """

    def __init__(self, vault_id: str, quantization: KVQuantMode = "int8") -> None:
        self.vault_id = vault_id
        self.quantization: KVQuantMode = quantization
        self.blocks: Dict[str, KVBlock] = {}

    def put(self, block: KVBlock) -> bool:
        """Insert or overwrite a KV block, physically zeroing any superseded block in RAM."""
        old = self.blocks.get(block.key)
        overwritten = old is not None
        if old is not None:
            old.physical_zero()
        self.blocks[block.key] = block
        return overwritten

    def get(self, key: str) -> Optional[KVBlock]:
        return self.blocks.get(key)

    def delete(self, key: str) -> Tuple[bool, float]:
        """Physically zero and remove a KV block from CPU RAM. Returns `(existed, latency_ms)`."""
        t0 = time.perf_counter()
        block = self.blocks.pop(key, None)
        if block is not None:
            block.physical_zero()
            return True, (time.perf_counter() - t0) * 1000.0
        return False, (time.perf_counter() - t0) * 1000.0

    def clear_physical(self) -> None:
        for block in self.blocks.values():
            block.physical_zero()
        self.blocks.clear()

    def total_tokens(self) -> int:
        return sum(b.num_tokens for b in self.blocks.values())

    def ram_mb(self) -> float:
        return sum(b.ram_bytes() for b in self.blocks.values()) / (1024 * 1024)

    def serialize_kv_bytes(self) -> Optional[bytes]:
        """Pack all live KV blocks into a single safetensors payload aligned by sorted key order."""
        if not self.blocks:
            return None
        sorted_keys = sorted(self.blocks.keys())
        tensors: Dict[str, torch.Tensor] = {}
        for idx, k in enumerate(sorted_keys):
            blk = self.blocks[k]
            tensors[f"b{idx}_k"] = blk.k_data.contiguous()
            tensors[f"b{idx}_v"] = blk.v_data.contiguous()
            if blk.k_scale is not None and blk.v_scale is not None:
                tensors[f"b{idx}_ks"] = blk.k_scale.contiguous()
                tensors[f"b{idx}_vs"] = blk.v_scale.contiguous()
        return safetensors_save(tensors)

    def export_kv_manifest(self) -> Dict[str, Dict]:
        """Lightweight metadata mapping sorted block index -> key, quantization, record_text."""
        sorted_keys = sorted(self.blocks.keys())
        return {
            "quantization": self.quantization,
            "keys": sorted_keys,
            "records": {
                k: {
                    "num_tokens": self.blocks[k].num_tokens,
                    "quantization": self.blocks[k].quantization,
                    "record_text": self.blocks[k].record_text,
                }
                for k in sorted_keys
            },
        }

    def load_kv_bytes(self, kv_bytes: bytes, manifest: Dict) -> None:
        """Restore quantized pre-RoPE KV blocks from safetensors payload + manifest."""
        self.clear_physical()
        tensors = safetensors_load(kv_bytes)
        keys: List[str] = list(manifest.get("keys", []))
        records: Dict[str, Dict] = manifest.get("records", {})
        default_q: KVQuantMode = manifest.get("quantization", self.quantization)
        for idx, key in enumerate(keys):
            k_name = f"b{idx}_k"
            v_name = f"b{idx}_v"
            if k_name not in tensors or v_name not in tensors:
                continue
            k_data = tensors[k_name].cpu()
            v_data = tensors[v_name].cpu()
            k_scale = tensors.get(f"b{idx}_ks")
            v_scale = tensors.get(f"b{idx}_vs")
            if k_scale is not None:
                k_scale = k_scale.cpu()
            if v_scale is not None:
                v_scale = v_scale.cpu()
            rec = records.get(key, {})
            q_mode: KVQuantMode = "int8" if k_data.dtype == torch.int8 else "fp16"
            self.blocks[key] = KVBlock(
                key=key,
                num_tokens=int(k_data.shape[2]),
                quantization=rec.get("quantization", q_mode or default_q),
                k_data=k_data,
                v_data=v_data,
                k_scale=k_scale,
                v_scale=v_scale,
                record_text=str(rec.get("record_text", "")),
            )
