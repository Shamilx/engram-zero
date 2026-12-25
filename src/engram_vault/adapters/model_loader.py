"""4-bit / 8-bit quantized and standard HuggingFace backbone loader."""

from __future__ import annotations

import os
from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

QuantizationMode = Literal["none", "4bit", "8bit"]


def load_backbone(
    model_id: Optional[str] = None,
    quantization: QuantizationMode = "none",
    device: str = "auto",
    offline: Optional[bool] = None,
) -> Tuple[nn.Module, object, str]:
    """Load a frozen HuggingFace CausalLM with optional 4-bit NF4 or 8-bit quantization."""
    resolved_id = model_id or os.environ.get("ENGRAM_MODEL_ID", "Qwen/Qwen2.5-3B")
    is_offline = (
        offline
        if offline is not None
        else os.environ.get("HF_HUB_OFFLINE", "0") in ("1", "true", "True")
    )
    if quantization not in ("none", "4bit", "8bit"):
        raise ValueError(f"Unsupported quantization '{quantization}'. Use: none, 4bit, 8bit.")

    tokenizer = AutoTokenizer.from_pretrained(resolved_id, local_files_only=is_offline)

    if quantization in ("4bit", "8bit"):
        try:
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise ImportError(
                f"Quantization='{quantization}' requires `bitsandbytes` and `accelerate`. "
                "Install with: pip install bitsandbytes accelerate"
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Quantization='{quantization}' via bitsandbytes requires a CUDA GPU."
            )

        has_hw_bf16 = torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if has_hw_bf16 else torch.float16
        if quantization == "4bit":
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
        else:
            bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)

        model = AutoModelForCausalLM.from_pretrained(
            resolved_id,
            quantization_config=bnb_cfg,
            device_map=device if device != "cpu" else "auto",
            local_files_only=is_offline,
        ).eval()
        return model, tokenizer, resolved_id

    # Standard full-precision / bf16 loading
    if device == "auto":
        target_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target_dev = torch.device(device)

    if target_dev.type == "cuda":
        has_hw_bf16 = torch.cuda.get_device_capability(target_dev)[0] >= 8 and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if has_hw_bf16 else torch.float16
    else:
        dtype = torch.float32

    model = (
        AutoModelForCausalLM.from_pretrained(
            resolved_id, dtype=dtype, local_files_only=is_offline
        )
        .to(target_dev)
        .eval()
    )
    return model, tokenizer, resolved_id
