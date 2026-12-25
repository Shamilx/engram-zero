"""Closed-form residual initialization + Layer 0..L/3 prefix-cached refinement writer."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from engram_vault.adapters.token_locator import find_entity_final_token_pos
from engram_vault.core.hash_table import FactEntry, MultiHeadHashTable
from engram_vault.core.hook_context import EarlyExitCapture, HookContextController

_LOG = logging.getLogger("engram_vault")


class WriteMode(str, Enum):
    """Pre-calibrated write speed/accuracy operating points from MQuAKE-CF benchmarks."""

    INSTANT = "instant"    # 0 steps: pure closed-form offset (0 backprop)
    FAST = "fast"          # 4 steps: ~8x faster than 48-step
    BALANCED = "balanced"  # 8 steps (12 for multi-token): peak zero-shot multi-hop
    EXACT = "exact"        # 48 steps: peak direct surface recall (96% MQuAKE-CF)


_MODE_CONFIG: Dict[WriteMode, Tuple[int, float]] = {
    WriteMode.INSTANT: (0, 0.0),
    WriteMode.FAST: (4, 0.10),
    WriteMode.BALANCED: (8, 0.10),
    WriteMode.EXACT: (48, 0.15),
}


@dataclass
class WriteTelemetry:
    vault_id: str
    key: str
    mode: str
    steps: int
    write_ms: float
    final_loss: float
    overwritten: bool
    collision_rate_pct: float
    prefix_cached: bool = False
    aliases_compiled: int = 0


@dataclass
class _CachedTemplatePrefix:
    full_ids: torch.Tensor
    prompt_len: int
    pos: int
    target_tensor: torch.Tensor
    h_base: Optional[torch.Tensor] = None
    next_is_tuple: bool = False
    next_kwargs: Optional[Dict[str, Any]] = None


def _detach_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach()
    if isinstance(obj, tuple):
        return tuple(_detach_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_detach_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _detach_tree(v) for k, v in obj.items()}
    return obj


class EngramWriter:
    """Writes facts into a vault's float32 hash table with 0% backbone weight updates."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        hook_ctrl: HookContextController,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.hook_ctrl = hook_ctrl
        self._suffix_parts = self._resolve_suffix_parts()

    def _resolve_suffix_parts(self) -> Optional[Tuple[nn.Module, nn.Module]]:
        """Resolve `(final_norm, lm_head)` for Llama/Qwen2/Mistral/Gemma/Phi suffix execution."""
        inner = getattr(self.model, "model", None)
        norm = getattr(inner, "norm", None) if inner is not None else None
        lm_head = getattr(self.model, "lm_head", None)
        if isinstance(norm, nn.Module) and isinstance(lm_head, nn.Module):
            return norm, lm_head
        return None

    def _input_device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _layer_device(self) -> torch.device:
        return next(self.hook_ctrl.layers[self.hook_ctrl.hook_layer].parameters()).device

    def _forward_to_hook(self, ids: torch.Tensor) -> None:
        """Run forward pass with early-exit support right after Layer L//3."""
        try:
            self.model(ids, use_cache=False)
        except EarlyExitCapture:
            pass

    def _default_templates(self, entity: str, rel_phrase: str) -> List[str]:
        templates = [
            f"The {rel_phrase} of {entity} is",
            f"{entity}'s {rel_phrase} is",
            f"Q: What is the {rel_phrase} of {entity}?\nA:",
        ]
        # For Instruct/Chat models, add a chat-formatted template so the leaf aligns
        # with chat-template hidden states and counters Instruct refusal priors.
        if getattr(self.tokenizer, "chat_template", None) and hasattr(
            self.tokenizer, "apply_chat_template"
        ):
            try:
                chat_tmpl = self.tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": "Answer concisely with the fact."},
                        {"role": "user", "content": f"What is the {rel_phrase} of {entity}?"},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(chat_tmpl, str) and entity in chat_tmpl:
                    templates.append(chat_tmpl)
            except Exception:
                pass
        return templates

    def _target_ids_for_template(
        self,
        tmpl: str,
        space_tensor: torch.Tensor,
        bare_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """Select leading-space vs bare target tokens (chat templates ending in `\\n` expect no leading space)."""
        if tmpl.endswith(("\n", " ", "\t")):
            return bare_tensor
        return space_tensor

    @torch.no_grad()
    def extract_target_latent(self, relation: str, value: str) -> torch.Tensor:
        """Position-0 attention-sink avoidance + multi-token value pooling at Layer L//3.

        For single-token values (e.g. "France"), returns the exact value token latent
        (identical to `cap[-1]`). For multi-token values (e.g. "Elena Rostova", "$4.85M",
        "September 15"), pools across ALL value tokens `[val_start:seq_len]` with `val_start >= 1`
        and preserves the Layer L//3 manifold L2 norm.
        """
        rel_clean = relation.strip().replace("_", " ")
        val_clean = value.strip()
        prefix = f"The {rel_clean} is" if rel_clean else "The entity is"
        prompt = f"{prefix} {val_clean}"
        in_dev = self._input_device()

        p_ids = self.tokenizer(prefix, return_tensors="pt").input_ids
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(in_dev)
        if ids.shape[1] < 2:
            prefix = "The entity is"
            p_ids = self.tokenizer(prefix, return_tensors="pt").input_ids
            ids = self.tokenizer(f"{prefix} {val_clean}", return_tensors="pt").input_ids.to(in_dev)

        seq_len = int(ids.shape[1])
        val_start = min(max(1, int(p_ids.shape[1])), seq_len - 1)
        extra: Dict[str, torch.Tensor] = {}
        with self.hook_ctrl.capture(
            positions=[-1],
            capture_span=(val_start, seq_len),
            stop_early=True,
            extra=extra,
        ) as cap:
            self._forward_to_hook(ids)

        span = extra.get("span")
        if span is not None and span.shape[0] > 1:
            pooled = span.mean(dim=0)
            target_norm = span.norm(dim=-1).mean()
            pooled = pooled * (target_norm / (pooled.norm() + 1e-8))
            return pooled.to(self._layer_device())
        return cap[-1].to(self._layer_device())

    @torch.no_grad()
    def extract_query_delta(self, prompt: str, entity: str) -> torch.Tensor:
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self._input_device())
        pos = find_entity_final_token_pos(self.tokenizer, prompt, ids[0], entity)
        with self.hook_ctrl.capture([pos, -1], stop_early=True) as cap:
            self._forward_to_hook(ids)
        return cap[-1] - cap[pos]

    @torch.no_grad()
    def extract_prompt_semantic_sig(self, prompt: str) -> torch.Tensor:
        """Backbone-native Layer L//3 mean-pooled semantic signature (skips pos-0 sink, early exit)."""
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self._input_device())
        extra: Dict[str, torch.Tensor] = {}
        with self.hook_ctrl.capture(
            positions=[],
            capture_mean_skip_pos0=True,
            stop_early=True,
            extra=extra,
        ):
            self._forward_to_hook(ids)
        vec = extra["mean_skip_pos0"]
        return F.normalize(vec, dim=0)

    @torch.no_grad()
    def _capture_template_prefix(
        self, full_ids: torch.Tensor, prompt_len: int, pos: int, target_tensor: torch.Tensor
    ) -> _CachedTemplatePrefix:
        """Capture `layers[hook_layer]` output + `layers[hook_layer+1]` kwargs once per template."""
        item = _CachedTemplatePrefix(
            full_ids=full_ids, prompt_len=prompt_len, pos=pos, target_tensor=target_tensor
        )
        hook_layer = self.hook_ctrl.hook_layer
        layers = self.hook_ctrl.layers
        if self._suffix_parts is None or hook_layer + 1 >= len(layers):
            return item

        cap_state: Dict[str, Any] = {}

        def _cap_out(_m, _in, out):
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            cap_state["h_base"] = h.detach()
            cap_state["is_tuple"] = is_tup

        def _cap_next_in(_m, args, kwargs):
            kw = {k: _detach_tree(v) for k, v in kwargs.items() if k != "hidden_states"}
            if len(args) > 0 and "hidden_states" not in kwargs:
                cap_state["next_extra_args"] = tuple(_detach_tree(a) for a in args[1:])
            else:
                cap_state["next_extra_args"] = ()
            cap_state["next_kwargs"] = kw
            raise EarlyExitCapture()

        h1 = layers[hook_layer].register_forward_hook(_cap_out)
        h2 = layers[hook_layer + 1].register_forward_pre_hook(_cap_next_in, with_kwargs=True)
        try:
            self._forward_to_hook(full_ids)
        finally:
            h1.remove()
            h2.remove()

        if "h_base" in cap_state and "next_kwargs" in cap_state and not cap_state.get("next_extra_args"):
            item.h_base = cap_state["h_base"]
            item.next_is_tuple = bool(cap_state.get("is_tuple", False))
            item.next_kwargs = cap_state["next_kwargs"]
        return item

    @staticmethod
    def _compute_loss(
        h_post: torch.Tensor,
        h_target: torch.Tensor,
        shift_logits: torch.Tensor,
        target_tensor: torch.Tensor,
        is_multi_token: bool,
    ) -> torch.Tensor:
        l_cos = 1.0 - F.cosine_similarity(h_post.unsqueeze(0), h_target.unsqueeze(0)).mean()
        l_mse = F.mse_loss(h_post, h_target)
        tgt = target_tensor.to(shift_logits.device)
        if is_multi_token and tgt.numel() > 1:
            ce_per_tok = F.cross_entropy(shift_logits, tgt, reduction="none")
            weights = torch.linspace(1.5, 1.0, ce_per_tok.numel(), device=shift_logits.device)
            l_lm = (ce_per_tok * weights).sum() / weights.sum()
            return 0.35 * l_cos + 0.015 * l_mse + 0.50 * l_lm
        l_lm = F.cross_entropy(shift_logits, tgt)
        return l_cos + 0.05 * l_mse + 0.10 * l_lm

    def _suffix_step(
        self,
        item: _CachedTemplatePrefix,
        leaf: torch.Tensor,
        h_target: torch.Tensor,
        is_multi_token: bool,
    ) -> torch.Tensor:
        """Run ONLY `layers[hook_layer+1 :] -> norm -> lm_head` using cached prefix state."""
        assert item.h_base is not None and item.next_kwargs is not None
        assert self._suffix_parts is not None
        norm, lm_head = self._suffix_parts

        h_base = item.h_base
        h_p = h_base[:, item.pos, :]
        h_norm = h_p.detach().float().norm(dim=-1, keepdim=True)
        v = leaf.unsqueeze(0).to(device=h_base.device)
        v_norm = v.float().norm(dim=-1, keepdim=True)
        scale = torch.clamp((self.hook_ctrl.tau * h_norm) / (v_norm + 1e-8), max=1.0).to(v.dtype)
        h_post_vec = h_p + (v * scale).to(h_base.dtype)

        hidden = h_base.clone()
        hidden[:, item.pos, :] = h_post_vec

        for layer in self.hook_ctrl.layers[self.hook_ctrl.hook_layer + 1 :]:
            out = layer(hidden, **item.next_kwargs)
            hidden = out[0] if isinstance(out, tuple) else out

        # Project only the target prediction positions (saves full-sequence vocab projection)
        normed = norm(hidden[:, item.prompt_len - 1 : -1, :])
        shift_logits = lm_head(normed)[0].float()
        h_post = h_post_vec[0].float()
        return self._compute_loss(h_post, h_target, shift_logits, item.target_tensor, is_multi_token)

    def _full_step(
        self,
        item: _CachedTemplatePrefix,
        leaf: torch.Tensor,
        h_target: torch.Tensor,
        is_multi_token: bool,
    ) -> torch.Tensor:
        post_cap: Dict[str, torch.Tensor] = {}
        with self.hook_ctrl.inject(item.pos, leaf, post_capture=post_cap, only_prefill=False):
            logits = self.model(item.full_ids, use_cache=False).logits
        h_post = post_cap["h_post"]
        shift_logits = logits[0, item.prompt_len - 1 : -1, :].float()
        return self._compute_loss(h_post, h_target, shift_logits, item.target_tensor, is_multi_token)

    def _compile_entity_vector(
        self,
        entity_span: str,
        templates: List[str],
        space_target_tensor: torch.Tensor,
        bare_target_tensor: torch.Tensor,
        h_target: torch.Tensor,
        n_steps: int,
        opt_lr: float,
        is_multi_token: bool,
        init_leaf_fn,
    ) -> Tuple[
        List[int],
        nn.Parameter,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        float,
        bool,
        int,
    ]:
        """Compute closed-form e_0 + optional prefix-cached suffix refinement for one entity/alias span."""
        in_dev = self._input_device()
        layer_dev = self._layer_device()
        encoded: List[_CachedTemplatePrefix] = []
        ent_states: List[torch.Tensor] = []
        delta_sigs: List[torch.Tensor] = []
        sem_sigs: List[torch.Tensor] = []

        with torch.no_grad():
            for tmpl in templates:
                p_ids = self.tokenizer(tmpl, return_tensors="pt").input_ids.to(in_dev)
                prompt_len = int(p_ids.shape[1])
                pos = find_entity_final_token_pos(self.tokenizer, tmpl, p_ids[0], entity_span)
                t_tensor = self._target_ids_for_template(tmpl, space_target_tensor, bare_target_tensor)
                full_ids = torch.cat([p_ids, t_tensor.unsqueeze(0)], dim=1)

                if n_steps > 0:
                    item = self._capture_template_prefix(full_ids, prompt_len, pos, t_tensor)
                    encoded.append(item)
                    if item.h_base is not None:
                        h_pos = item.h_base[0, pos].float().to(layer_dev)
                        h_last = item.h_base[0, prompt_len - 1].float().to(layer_dev)
                        ent_states.append(h_pos)
                        delta_sigs.append(F.normalize(h_last - h_pos, dim=0))
                        p_start = 1 if prompt_len > 1 else 0
                        sem_sigs.append(
                            F.normalize(item.h_base[0, p_start:prompt_len].float().mean(dim=0).cpu(), dim=0)
                        )
                        continue
                else:
                    encoded.append(
                        _CachedTemplatePrefix(
                            full_ids=full_ids, prompt_len=prompt_len, pos=pos, target_tensor=t_tensor
                        )
                    )

                extra: Dict[str, torch.Tensor] = {}
                with self.hook_ctrl.capture(
                    [pos, -1],
                    capture_mean_skip_pos0=True,
                    stop_early=True,
                    extra=extra,
                ) as cap:
                    self._forward_to_hook(p_ids)
                ent_states.append(cap[pos].to(layer_dev))
                delta_sigs.append(F.normalize(cap[-1] - cap[pos], dim=0))
                sem_vec = extra.get("mean_skip_pos0", cap[-1].float().cpu())
                sem_sigs.append(F.normalize(sem_vec, dim=0))

        # Step A: Closed-Form Initialization (0 backprop)
        h_entity_mean = torch.stack(ent_states, dim=0).mean(dim=0)
        e_0 = h_target - h_entity_mean
        indices, leaf = init_leaf_fn(e_0)
        last_loss = 0.0
        actual_steps = n_steps
        used_prefix_cache = n_steps > 0 and all(item.h_base is not None for item in encoded)

        # Step B: Local Refinement on leaf ONLY
        if n_steps > 0:
            optimizer = torch.optim.AdamW([leaf], lr=opt_lr, weight_decay=0.0)
            for step in range(n_steps):
                item = encoded[step % len(encoded)]
                optimizer.zero_grad()
                try:
                    if used_prefix_cache:
                        try:
                            loss = self._suffix_step(item, leaf, h_target, is_multi_token)
                        except Exception as exc:
                            _LOG.debug("Suffix prefix-cache fallback to full forward: %s", exc)
                            used_prefix_cache = False
                            optimizer.zero_grad()
                            loss = self._full_step(item, leaf, h_target, is_multi_token)
                    else:
                        loss = self._full_step(item, leaf, h_target, is_multi_token)

                    loss.backward()
                    optimizer.step()
                    last_loss = float(loss.detach().item())
                except RuntimeError as exc:
                    _LOG.warning(
                        "Quantized/frozen backward pass unavailable (%s); falling back to Closed-Form 0-Step.",
                        exc,
                    )
                    with torch.no_grad():
                        leaf.copy_(e_0)
                    actual_steps = 0
                    last_loss = 0.0
                    used_prefix_cache = False
                    break

        # Compute post-injection canonical target latent h_post_canon for dynamic shift
        with torch.no_grad():
            h_norm = h_entity_mean.detach().float().norm()
            v_norm = leaf.detach().float().norm()
            scale = min(1.0, float((self.hook_ctrl.tau * h_norm) / (v_norm + 1e-8)))
            h_post_canon = (h_entity_mean.detach().float() + leaf.detach().float() * scale).cpu()

        mean_sig = F.normalize(torch.stack(delta_sigs, dim=0).mean(dim=0), dim=0).cpu()
        mean_sem = F.normalize(torch.stack(sem_sigs, dim=0).mean(dim=0), dim=0).cpu()
        return indices, leaf, h_post_canon, mean_sig, mean_sem, last_loss, used_prefix_cache, actual_steps

    def write(
        self,
        hash_table: MultiHeadHashTable,
        entity: str,
        relation: str,
        value: str,
        mode: WriteMode | str = WriteMode.BALANCED,
        steps: Optional[int] = None,
        lr: Optional[float] = None,
        templates: Optional[List[str]] = None,
        aliases: Optional[List[str]] = None,
        _cached_h_target: Optional[torch.Tensor] = None,
    ) -> WriteTelemetry:
        t0 = time.perf_counter()
        entity = entity.strip()
        relation_clean = relation.strip().lower()
        value = value.strip()
        if not entity or not relation_clean or not value:
            raise ValueError("entity, relation, and value must be non-empty.")

        in_dev = self._input_device()
        layer_dev = self._layer_device()
        space_ids = self.tokenizer(f" {value}", add_special_tokens=False).input_ids
        bare_ids = self.tokenizer(value, add_special_tokens=False).input_ids
        if not space_ids:
            space_ids = bare_ids
        if not bare_ids:
            bare_ids = space_ids
        is_multi_token = len(space_ids) > 1

        resolved_mode = WriteMode(mode) if isinstance(mode, str) else mode
        default_steps, default_lr = _MODE_CONFIG[resolved_mode]
        if steps is None and resolved_mode == WriteMode.BALANCED and is_multi_token:
            n_steps = 12
        else:
            n_steps = default_steps if steps is None else int(steps)
        opt_lr = default_lr if lr is None else float(lr)
        if n_steps > 0 and opt_lr <= 0.0:
            opt_lr = 0.10

        key = hash_table.make_key(entity, relation_clean)
        was_existing = hash_table.has_key(entity, relation_clean)

        rel_phrase = relation_clean.replace("_", " ")
        resolved_templates = templates if templates is not None else self._default_templates(entity, rel_phrase)

        space_tensor = torch.tensor(space_ids, dtype=torch.long, device=in_dev)
        bare_tensor = torch.tensor(bare_ids, dtype=torch.long, device=in_dev)

        h_target = (
            _cached_h_target
            if _cached_h_target is not None
            else self.extract_target_latent(relation_clean, value)
        )

        indices, leaf, h_post_canon, mean_sig, mean_sem, last_loss, used_prefix_cache, actual_steps = (
            self._compile_entity_vector(
                entity_span=entity,
                templates=resolved_templates,
                space_target_tensor=space_tensor,
                bare_target_tensor=bare_tensor,
                h_target=h_target,
                n_steps=n_steps,
                opt_lr=opt_lr,
                is_multi_token=is_multi_token,
                init_leaf_fn=lambda e_0: hash_table.prepare_leaf(key, layer_dev, init_vec=e_0),
            )
        )

        # Resolve aliases to compile: explicit aliases OR existing entity aliases on overwrite
        alias_pool: List[str] = []
        seen_al: set[str] = {entity.lower()}
        raw_alias_list = list(aliases or [])
        if was_existing and aliases is None:
            raw_alias_list = sorted(hash_table.entity_aliases.get(entity, ()))
        for al in raw_alias_list:
            al_c = al.strip()
            if al_c and al_c.lower() not in seen_al:
                seen_al.add(al_c.lower())
                alias_pool.append(al_c)

        alias_vectors: Dict[str, torch.Tensor] = {}
        for al in alias_pool:
            al_templates = self._default_templates(al, rel_phrase)
            _, al_leaf, _, _, _, _, _, _ = self._compile_entity_vector(
                entity_span=al,
                templates=al_templates,
                space_target_tensor=space_tensor,
                bare_target_tensor=bare_tensor,
                h_target=h_target,
                n_steps=actual_steps,
                opt_lr=opt_lr,
                is_multi_token=is_multi_token,
                init_leaf_fn=lambda e_0: ([], nn.Parameter(e_0.detach().clone().to(device=layer_dev, dtype=torch.float32))),
            )
            alias_vectors[al] = al_leaf.detach().cpu().to(torch.float32)

        write_ms = (time.perf_counter() - t0) * 1000.0
        entry = FactEntry(
            entity=entity,
            relation=relation_clean,
            value=value,
            updated_at=time.time(),
            steps=actual_steps,
            write_ms=write_ms,
            aliases=alias_pool or None,
        )
        hash_table.commit(
            indices=indices,
            vector=leaf,
            entry=entry,
            alias_vectors=alias_vectors,
            delta_sig_tensor=mean_sig,
            semantic_sig_tensor=mean_sem,
            target_latent_tensor=h_post_canon,
        )

        return WriteTelemetry(
            vault_id=hash_table.vault_id,
            key=key,
            mode=resolved_mode.value,
            steps=actual_steps,
            write_ms=round(write_ms, 2),
            final_loss=round(last_loss, 5),
            overwritten=was_existing,
            collision_rate_pct=round(hash_table.collision_rate(), 4),
            prefix_cached=used_prefix_cache,
            aliases_compiled=len(alias_vectors),
        )

    def compile_alias_for_entity(
        self,
        hash_table: MultiHeadHashTable,
        entity: str,
        alias: str,
        mode: WriteMode | str = WriteMode.BALANCED,
        steps: Optional[int] = None,
        lr: Optional[float] = None,
    ) -> int:
        """Compile and commit exact entity-aligned alias slices for all relations of `entity`."""
        ent_clean = entity.strip()
        al_clean = alias.strip()
        rels = sorted(hash_table.entity_relations.get(ent_clean, ()))
        if not rels or not al_clean or al_clean.lower() == ent_clean.lower():
            return 0

        in_dev = self._input_device()
        layer_dev = self._layer_device()
        resolved_mode = WriteMode(mode) if isinstance(mode, str) else mode
        default_steps, default_lr = _MODE_CONFIG[resolved_mode]

        compiled = 0
        for rel in rels:
            key = hash_table.make_key(ent_clean, rel)
            entry = hash_table.entries.get(key)
            if entry is None:
                continue
            rel_phrase = rel.replace("_", " ")
            space_ids = self.tokenizer(f" {entry.value}", add_special_tokens=False).input_ids
            bare_ids = self.tokenizer(entry.value, add_special_tokens=False).input_ids
            if not space_ids:
                space_ids = bare_ids
            if not bare_ids:
                bare_ids = space_ids
            is_multi = len(space_ids) > 1
            if steps is None and resolved_mode == WriteMode.BALANCED and is_multi:
                n_steps = 12
            else:
                n_steps = default_steps if steps is None else int(steps)
            opt_lr = default_lr if lr is None else float(lr)
            if n_steps > 0 and opt_lr <= 0.0:
                opt_lr = 0.10

            h_target = self.extract_target_latent(rel, entry.value)
            al_templates = self._default_templates(al_clean, rel_phrase)
            _, al_leaf, _, _, _, _, _, _ = self._compile_entity_vector(
                entity_span=al_clean,
                templates=al_templates,
                space_target_tensor=torch.tensor(space_ids, dtype=torch.long, device=in_dev),
                bare_target_tensor=torch.tensor(bare_ids, dtype=torch.long, device=in_dev),
                h_target=h_target,
                n_steps=n_steps,
                opt_lr=opt_lr,
                is_multi_token=is_multi,
                init_leaf_fn=lambda e_0: ([], nn.Parameter(e_0.detach().clone().to(device=layer_dev, dtype=torch.float32))),
            )
            hash_table.commit_alias(ent_clean, rel, al_clean, al_leaf.detach().cpu().to(torch.float32))
            compiled += 1
        return compiled

    def write_batch(
        self,
        hash_table: MultiHeadHashTable,
        items: List[Tuple],
        mode: WriteMode | str = WriteMode.BALANCED,
        steps: Optional[int] = None,
        lr: Optional[float] = None,
    ) -> List[WriteTelemetry]:
        """Write multiple `(entity, relation, value[, aliases])` facts while caching shared target latents."""
        target_cache: Dict[Tuple[str, str], torch.Tensor] = {}
        results: List[WriteTelemetry] = []
        for item in items:
            if len(item) >= 4:
                entity, relation, value, aliases = item[0], item[1], item[2], item[3]
            else:
                entity, relation, value, aliases = item[0], item[1], item[2], None
            cache_key = (relation.strip().lower(), value.strip())
            if cache_key not in target_cache:
                target_cache[cache_key] = self.extract_target_latent(*cache_key)
            results.append(
                self.write(
                    hash_table=hash_table,
                    entity=entity,
                    relation=relation,
                    value=value,
                    mode=mode,
                    steps=steps,
                    lr=lr,
                    aliases=aliases,
                    _cached_h_target=target_cache[cache_key],
                )
            )
        return results
