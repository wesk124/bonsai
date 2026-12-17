"""Exact full-prompt handoff semantics for transformers 4.56 DynamicCache.

The first generated token is selected from the sender's last prompt logits.
Only subsequent forwards attend to the received KV. New decode KV is produced
in the model's dtype (BF16 for BF16 models), never requantized by this helper.
"""
from __future__ import annotations

import dataclasses
import inspect
import time
from typing import Any

import torch

from .kv import _layers


@dataclasses.dataclass(frozen=True)
class PrefillState:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    next_token_logits: torch.Tensor
    cache: Any

    def replace_cache(self, cache: Any) -> "PrefillState":
        return dataclasses.replace(self, cache=cache)


def clone_cache(cache):
    """Fresh DynamicCache for every continuation comparison."""
    from transformers import DynamicCache
    fresh = DynamicCache()
    for i, (k, v) in enumerate(_layers(cache)):
        fresh.update(k.clone(), v.clone(), i)
    return fresh


@torch.inference_mode()
def prefill(model, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> PrefillState:
    if input_ids.ndim != 2 or input_ids.shape[1] < 1:
        raise ValueError("prefill requires nonempty [batch, sequence] input_ids")
    mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
    if mask.shape != input_ids.shape or not bool((mask[:, -1] == 1).all()):
        raise ValueError("use unpadded or left-padded prompts with matching attention masks")
    positions = mask.long().cumsum(-1) - 1
    positions.masked_fill_(mask == 0, 1)
    # Avoid allocating [sequence, vocabulary] logits for a 16K-token prompt.
    # Cache construction still processes the entire prompt.
    logits_kw = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}
    out = model(input_ids=input_ids, attention_mask=mask, position_ids=positions,
                cache_position=torch.arange(input_ids.shape[1], device=input_ids.device), use_cache=True, **logits_kw)
    return PrefillState(input_ids.clone(), mask.clone(), out.logits[:, -1].clone(), out.past_key_values)


@torch.inference_mode()
def continue_from_prefill(model, state: PrefillState, max_new_tokens: int,
                          eos_token_id: int | list[int] | None = None,
                          pad_token_id: int | None = None,
                          *, consume_cache: bool = False,
                          timings: dict[str, float] | None = None) -> torch.Tensor:
    """Greedy generated IDs only.

    By default clones ``state.cache`` so ``state`` stays reusable across
    comparisons. Pass ``consume_cache=True`` when the caller owns a freshly
    reconstructed receiver cache that will not be reused, avoiding a redundant
    full-cache copy before the first decode step.
    """
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if max_new_tokens == 0:
        return state.input_ids[:, :0].clone()
    device = next(model.parameters()).device
    ids, mask = state.input_ids.to(device), state.attention_mask.to(device)
    logits = state.next_token_logits.to(device)
    t_clone0 = time.perf_counter_ns()
    if consume_cache and hasattr(state.cache, "layers"):
        cache = state.cache
    else:
        cache = clone_cache(state.cache)
    # Receiver placement can differ from the sender's device.
    for layer in cache.layers:
        if layer.keys.device != device:
            layer.keys = layer.keys.to(device)
        if layer.values.device != device:
            layer.values = layer.values.to(device)
    if timings is not None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings["post_ack_clone_ms"] = (time.perf_counter_ns() - t_clone0) / 1e6
    eos = [] if eos_token_id is None else ([eos_token_id] if isinstance(eos_token_id, int) else eos_token_id)
    finished = torch.zeros(ids.shape[0], dtype=torch.bool, device=device)
    generated = []
    for step in range(max_new_tokens):
        token = logits.argmax(-1)
        if eos:
            pad = eos[0] if pad_token_id is None else pad_token_id
            token = torch.where(finished, pad, token)
        generated.append(token)
        if eos:
            finished |= (token[:, None] == torch.tensor(eos, device=device)).any(-1)
            if bool(finished.all()):
                break
        if step + 1 == max_new_tokens:
            break
        # token is at absolute cache position prompt_len + step. Position IDs
        # count real tokens; attention_mask still covers left-padded columns.
        t_step0 = time.perf_counter_ns() if (step == 0 and timings is not None) else 0
        positions = mask.long().sum(-1, keepdim=True)
        mask = torch.cat((mask, mask.new_ones((mask.shape[0], 1))), dim=-1)
        out = model(input_ids=token[:, None], attention_mask=mask, position_ids=positions,
                    cache_position=torch.tensor([ids.shape[1] + step], device=device),
                    past_key_values=cache, use_cache=True)
        cache, logits = out.past_key_values, out.logits[:, -1]
        if step == 0 and timings is not None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings["first_decode_step_ms"] = (time.perf_counter_ns() - t_step0) / 1e6
    return torch.stack(generated, dim=1)


@torch.inference_mode()
def continue_with_suffix(
    model,
    shared_cache: Any,
    suffix_input_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    eos_token_id: int | list[int] | None = None,
    pad_token_id: int | None = None,
    consume_cache: bool = False,
    timings: dict[str, float] | None = None,
) -> torch.Tensor:
    """Append a subagent-specific prompt suffix onto a shared prefix KV cache and decode.

    Mathematically identical to ``prefill(prefix + suffix)`` followed by
    ``continue_from_prefill`` when ``shared_cache`` is unquantized BF16, and
    enables 1-to-K shared-context subagent swarms where each worker appends its
    own role/task query to the broadcast prefix KV cache.
    """
    if suffix_input_ids.ndim != 2 or suffix_input_ids.shape[1] < 1:
        raise ValueError("suffix_input_ids must be nonempty [batch, suffix_len]")
    device = next(model.parameters()).device
    suffix_ids = suffix_input_ids.to(device)
    batch, suffix_len = suffix_ids.shape
    cache = shared_cache if (consume_cache and hasattr(shared_cache, "layers")) else clone_cache(shared_cache)
    for layer in cache.layers:
        if layer.keys.device != device:
            layer.keys = layer.keys.to(device)
        if layer.values.device != device:
            layer.values = layer.values.to(device)
    prefix_len = int(cache.get_seq_length())
    if prefix_len <= 0:
        raise ValueError("shared_cache must contain at least one prefix token")
    t0 = time.perf_counter_ns()
    cache_position = torch.arange(prefix_len, prefix_len + suffix_len, device=device)
    position_ids = cache_position.unsqueeze(0).expand(batch, -1)
    attention_mask = torch.ones((batch, prefix_len + suffix_len), dtype=torch.long, device=device)
    logits_kw = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}
    out = model(
        input_ids=suffix_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache_position=cache_position,
        past_key_values=cache,
        use_cache=True,
        **logits_kw,
    )
    if timings is not None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings["suffix_prefill_ms"] = (time.perf_counter_ns() - t0) / 1e6
    placeholder_ids = torch.zeros((batch, prefix_len + suffix_len), dtype=torch.long, device=device)
    state = PrefillState(placeholder_ids, attention_mask, out.logits[:, -1].clone(), out.past_key_values)
    return continue_from_prefill(
        model,
        state,
        max_new_tokens,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        consume_cache=True,
        timings=timings,
    )
