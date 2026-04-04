"""Segmented forward pass with KV prefix drop + detach for MKV-Detached training.

Simplified version of compaction-rl's segmented_forward: instead of importance-
scored compaction (NNLS), we drop the first `stride` assistant KV entries and
.detach() the retained KV to stop gradient flow between segments.

Between segments:
  1. Extract KV from DynamicCache via backbone hook (FSDP2 doesn't propagate it).
  2. Drop the first `stride` assistant KV entries (keep prompt + suffix).
  3. `.detach()` the retained KV -- this is the "Detached" in MKV-Detached.
  4. Create a new DynamicCache from the detached KV for the next segment.

Boundary token overlap: next segment starts from the last token of the previous
segment so its logit (predicting the first new token) is computed with the
evicted context, matching inference behavior.

FSDP padding: if different samples have different segment counts, dummy forward
passes pad the rank with fewer segments so NCCL all-gathers stay synchronized.
"""

import logging

import torch
from torch import Tensor
from transformers import DynamicCache

logger = logging.getLogger(__name__)


def _get_kv_from_cache(cache: DynamicCache) -> tuple[list[Tensor], list[Tensor], int, int]:
    """Extract key/value tensors and dimensions from a DynamicCache.

    Handles both old API (cache.key_cache) and new API (cache.layers[i].keys).

    Returns:
        keys: list of [seq, heads, dim] per layer
        values: list of [seq, heads, dim] per layer
        num_kv_heads, head_size
    """
    num_layers = len(cache)

    # Try new API first (transformers >= 4.49)
    if hasattr(cache, "layers") and len(cache.layers) > 0:
        layer0 = cache.layers[0]
        k0 = layer0.keys  # [batch, heads, seq, dim]
        num_kv_heads = k0.shape[1]
        head_size = k0.shape[3]

        keys = [
            cache.layers[l].keys[0].permute(1, 0, 2).contiguous()
            for l in range(num_layers)
        ]
        values = [
            cache.layers[l].values[0].permute(1, 0, 2).contiguous()
            for l in range(num_layers)
        ]
    # Fall back to old API
    elif hasattr(cache, "key_cache"):
        k0 = cache.key_cache[0]  # [batch, heads, seq, dim]
        num_kv_heads = k0.shape[1]
        head_size = k0.shape[3]

        keys = [
            cache.key_cache[l][0].permute(1, 0, 2).contiguous()
            for l in range(num_layers)
        ]
        values = [
            cache.value_cache[l][0].permute(1, 0, 2).contiguous()
            for l in range(num_layers)
        ]
    else:
        raise RuntimeError(f"Unknown DynamicCache API: {type(cache)}")

    return keys, values, num_kv_heads, head_size


def segmented_forward_detached(
    model: torch.nn.Module,
    input_ids: Tensor,  # [1, seq_len]
    position_ids: Tensor,  # [1, seq_len]
    segment_boundaries: list[int],  # cumulative completion token counts
    prompt_len: int,
    stride: int,  # how many assistant tokens to drop per eviction
    temperature: Tensor,  # [1, seq_len] per-token
    max_forward_passes: int | None = None,  # for FSDP padding
) -> dict[str, Tensor]:  # {"logits": [1, seq_len, vocab]}
    """Run segmented forward passes with KV prefix drop + detach between segments.

    For each segment:
    1. Forward pass with use_cache=True to get logits and KV cache.
    2. Between segments: extract KV, drop first `stride` assistant tokens,
       .detach() retained KV, create new DynamicCache.
    3. Next segment uses evicted+detached past_key_values, starting from
       boundary token.

    Edge cases handled:
    - Single segment (no eviction happened): one forward pass, no KV manipulation.
    - Short segments (stride > actual assistant tokens): use min(stride, asst_len).
    - FSDP sync: pad with dummy forward passes if max_forward_passes > actual passes.
    - DynamicCache API: supports both transformers >= 4.49 and older versions.
    - FSDP2 + past_key_values: backbone hook captures KV that FSDP may not propagate.
    - VanillaOutputLinear: unwraps PrimeLmOutput dict from logits.
    - Empty completion (prompt_len == seq_len): handled gracefully with standard forward.

    Args:
        model: HuggingFace model (e.g. Qwen3ForCausalLM)
        input_ids: Full input_ids [1, seq_len] (prompt + all completion tokens)
        position_ids: Full position_ids [1, seq_len]
        segment_boundaries: Cumulative completion token counts at end of each segment
            e.g. [3584, 7168, 10752, 14336]
        prompt_len: Number of prompt tokens
        stride: Number of assistant KV entries to drop per eviction
        temperature: Per-token temperatures [1, seq_len]
        max_forward_passes: Target forward pass count for FSDP synchronization.
            Must be >= actual segment count. If None, no padding is done.

    Returns:
        Dict with "logits" key containing [1, seq_len, vocab] temperature-scaled logits
    """
    device = input_ids.device
    seq_len = input_ids.shape[1]
    assert input_ids.shape[0] == 1, "Segmented forward only supports batch_size=1"

    # Edge case: empty completion (prompt fills entire sequence)
    completion_len = seq_len - prompt_len
    if completion_len <= 0:
        logger.warning(
            "Empty completion: prompt_len=%d >= seq_len=%d, using standard forward",
            prompt_len, seq_len,
        )
        out = model(input_ids=input_ids, position_ids=position_ids)
        raw_logits = out["logits"] if isinstance(out, dict) else out.logits
        logits = raw_logits["logits"] if isinstance(raw_logits, dict) else raw_logits
        scaled = logits / temperature.unsqueeze(-1).to(logits.dtype)
        # Still need FSDP dummy passes if max_forward_passes is set
        actual_passes = 1
        target_passes = max_forward_passes or actual_passes
        if target_passes > actual_passes:
            scaled = _pad_with_dummy_passes(
                model, input_ids, position_ids, scaled, target_passes - actual_passes, device,
            )
        return {"logits": scaled}

    # Capture past_key_values from the backbone via a hook, since the top-level
    # model output (through FSDP2 + VanillaOutputLinear) may not propagate it.
    captured_kv: dict[str, DynamicCache | None] = {}

    def _capture_kv_hook(_module, _input, output):
        if hasattr(output, "past_key_values"):
            captured_kv["past_key_values"] = output.past_key_values
        elif isinstance(output, dict):
            captured_kv["past_key_values"] = output.get("past_key_values")

    backbone = model.model if hasattr(model, "model") else model
    hook_handle = backbone.register_forward_hook(_capture_kv_hook)

    # Build segment token ranges in input_ids space.
    # segment_boundaries: cumulative completion token counts [b0, b1, b2, ...]
    # Segment 0: input_ids[0 : prompt_len + b0]
    # Segment k (k>0): input_ids[prompt_len + b_{k-1} - 1 : prompt_len + b_k]
    #   (-1 for boundary token overlap)
    seg_input_ranges: list[tuple[int, int]] = []
    prev_boundary = 0
    for i, boundary in enumerate(segment_boundaries):
        if i == 0:
            seg_start = 0
        else:
            seg_start = prompt_len + prev_boundary - 1  # -1 for boundary token overlap
        seg_end = min(prompt_len + boundary, seq_len)  # clamp to actual length
        if seg_start < seg_end:
            seg_input_ranges.append((seg_start, seg_end))
        prev_boundary = boundary

    # If segment_boundaries don't cover the full completion (e.g. truncation),
    # the last boundary should already match the completion length. But handle
    # the case where it doesn't by checking coverage.
    last_covered = prompt_len + segment_boundaries[-1] if segment_boundaries else prompt_len
    if last_covered < seq_len and seg_input_ranges:
        # Extend last segment to cover remaining tokens
        last_start, _ = seg_input_ranges[-1]
        seg_input_ranges[-1] = (last_start, seq_len)

    all_logits_pieces: list[Tensor] = []
    past_key_values: DynamicCache | None = None

    # Enable use_cache for segmented forward; restore afterward.
    saved_use_cache = getattr(model.config, "use_cache", False)
    model.config.use_cache = True

    try:
        for seg_idx, (seg_start, seg_end) in enumerate(seg_input_ranges):
            seg_ids = input_ids[:, seg_start:seg_end]
            seg_positions = position_ids[:, seg_start:seg_end]
            seg_temps = temperature[:, seg_start:seg_end]

            out = model(
                input_ids=seg_ids,
                position_ids=seg_positions,
                past_key_values=past_key_values,
                use_cache=True,
            )

            raw_logits = out["logits"] if isinstance(out, dict) else out.logits
            # VanillaOutputLinear returns PrimeLmOutput(logits=tensor), which HF wraps as
            # CausalLMOutputWithPast(logits={"logits": tensor}). Unwrap if needed.
            seg_logits = raw_logits["logits"] if isinstance(raw_logits, dict) else raw_logits
            scaled_seg_logits = seg_logits / seg_temps.unsqueeze(-1).to(seg_logits.dtype)

            is_last_segment = seg_idx == len(seg_input_ranges) - 1

            if is_last_segment:
                all_logits_pieces.append(scaled_seg_logits)
            else:
                # Drop last logit -- it will be recomputed post-eviction
                # by the next segment's forward pass (boundary token overlap)
                all_logits_pieces.append(scaled_seg_logits[:, :-1, :])

            # Between segments: KV prefix drop + detach
            if not is_last_segment:
                kv_cache = captured_kv.get("past_key_values")
                assert kv_cache is not None, (
                    "Hook did not capture past_key_values. "
                    "Ensure model uses impl='hf' which supports use_cache=True."
                )
                captured_kv.clear()

                keys, values, num_kv_heads, head_size = _get_kv_from_cache(kv_cache)
                num_layers = len(keys)
                kv_seq_len = keys[0].shape[0]

                asst_len = kv_seq_len - prompt_len
                # Don't drop more than we have (edge case: short segments)
                actual_stride = min(stride, asst_len)

                if actual_stride > 0:
                    evicted_cache = DynamicCache()
                    for l in range(num_layers):
                        # Keep prompt KV + assistant KV after dropping first `actual_stride` entries
                        new_K = torch.cat(
                            [keys[l][:prompt_len], keys[l][prompt_len + actual_stride:]],
                            dim=0,
                        )
                        new_V = torch.cat(
                            [values[l][:prompt_len], values[l][prompt_len + actual_stride:]],
                            dim=0,
                        )

                        # DETACH -- stop gradient flow between segments
                        # Permute from [seq, heads, dim] -> [1, heads, seq, dim] for DynamicCache
                        new_K = new_K.permute(1, 0, 2).unsqueeze(0).detach()
                        new_V = new_V.permute(1, 0, 2).unsqueeze(0).detach()

                        evicted_cache.update(new_K, new_V, l)
                else:
                    # Nothing to drop, just detach existing KV
                    evicted_cache = DynamicCache()
                    for l in range(num_layers):
                        new_K = keys[l].permute(1, 0, 2).unsqueeze(0).detach()
                        new_V = values[l].permute(1, 0, 2).unsqueeze(0).detach()
                        evicted_cache.update(new_K, new_V, l)

                new_kv_len = kv_seq_len - actual_stride
                logger.debug(
                    "KV eviction seg %d: kv_len %d -> %d (dropped %d assistant tokens), "
                    "prompt=%d, retained_asst=%d",
                    seg_idx,
                    kv_seq_len,
                    new_kv_len,
                    actual_stride,
                    prompt_len,
                    asst_len - actual_stride,
                )

                del keys, values, kv_cache
                past_key_values = evicted_cache
                torch.cuda.empty_cache()

    finally:
        # Always restore use_cache and remove hook, even on error
        hook_handle.remove()
        model.config.use_cache = saved_use_cache

    torch.cuda.empty_cache()
    full_logits = torch.cat(all_logits_pieces, dim=1)
    del all_logits_pieces

    # Pad with dummy forward passes to keep FSDP ranks synchronized.
    actual_passes = len(seg_input_ranges)
    target_passes = max_forward_passes or actual_passes
    if target_passes > actual_passes:
        full_logits = _pad_with_dummy_passes(
            model, input_ids, position_ids, full_logits, target_passes - actual_passes, device,
        )

    assert full_logits.shape[1] == input_ids.shape[1], (
        f"Segmented forward logits shape {full_logits.shape[1]} != input {input_ids.shape[1]}. "
        f"segments={len(seg_input_ranges)}, ranges={seg_input_ranges}"
    )

    return {"logits": full_logits}


def _pad_with_dummy_passes(
    model: torch.nn.Module,
    input_ids: Tensor,
    position_ids: Tensor,
    logits: Tensor,
    num_dummy: int,
    device: torch.device,
) -> Tensor:
    """Run dummy forward passes and add zero-gradient contribution to logits.

    This keeps FSDP all-gather/reduce-scatter counts synchronized across ranks
    that have different numbers of segments. The dummy passes contribute to the
    autograd graph (so FSDP backward hooks fire) but their gradient values are
    multiplied by 0.
    """
    dummy_sum = torch.tensor(0.0, device=device)
    for _ in range(num_dummy):
        d_out = model(
            input_ids=input_ids[:, :1],
            position_ids=position_ids[:, :1],
        )
        d_logits = d_out["logits"] if isinstance(d_out, dict) else d_out.logits
        if isinstance(d_logits, dict):
            d_logits = d_logits["logits"]
        # Use float().mean() to prevent bf16 sum overflow -> Inf.
        # Inf * 0 = NaN (IEEE 754), which would corrupt gradients.
        dummy_sum = dummy_sum + d_logits.float().mean()
    # Multiply by 0 to zero out gradient values while preserving the
    # autograd graph so FSDP backward hooks (reduce-scatter) still fire.
    # Cast to logits dtype to avoid float32 upcast allocating 2x memory.
    return logits + (dummy_sum * 0).to(logits.dtype)
