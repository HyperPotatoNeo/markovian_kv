"""WindowGenerateWorker: batched generation with per-sequence KV eviction.

Drives model forward passes manually with FlashAttention metadata.
All B sequences share a single forward pass per decode step. When any
sequence's KV length reaches window_size, that sequence's KV is evicted
independently (extract -> rebuild [prompt | suffix] -> scatter back).

vLLM can't do mid-generation KV eviction natively (blocks freed on request
completion, no pause/resume). RoPE position and physical KV position are
INTENTIONALLY SEPARATED — position_offset tracks cumulative evicted tokens
for correct RoPE, while current_seq_lens tracks physical cache occupancy
for slot mapping.

Called via collective_rpc from /window_generate endpoint.

NOTE: All torch/vLLM imports are deferred to method bodies to avoid triggering
CUDA initialization when vLLM 0.14 engine core subprocesses import this module.
"""

import logging
import time

from prime_rl.inference.vllm.worker.filesystem import FileSystemWeightUpdateWorker

logger = logging.getLogger(__name__)


class WindowGenerateWorker(FileSystemWeightUpdateWorker):
    """Worker extension with KV eviction for sliding-window RL inference.

    Inherits filesystem weight updates. Adds window_generate_batch() for
    generating text with KV eviction when the cache reaches window_size.
    All B sequences in a batch share a single forward pass per decode step.
    """

    def _get_model(self):
        model = self.model_runner.model
        if hasattr(model, "runnable"):
            model = model.runnable
        return model

    def _get_device(self):
        return next(self._get_model().parameters()).device

    def _find_free_blocks(self, num_total_blocks: int) -> list[int]:
        used = set()
        for req in self.model_runner.requests.values():
            for group_block_ids in req.block_ids:
                used.update(group_block_ids)
        return sorted(b for b in range(num_total_blocks) if b not in used)

    def _get_attn_layer_names(self, model) -> list[str]:
        from vllm.model_executor.layers.attention.attention import Attention
        return [
            name for name, module in model.named_modules()
            if isinstance(module, Attention)
        ]

    def window_generate_batch(
        self,
        prompt_ids_list: list[list[int]],
        window_size: int,
        stride: int,
        max_total_tokens: int,
        temperature: float,
        top_p: float,
        eos_token_id: int,
    ) -> list[dict]:
        """Generate B sequences with batched decode and per-sequence KV eviction.

        All active sequences share a single model forward pass per decode step.
        KV eviction is handled independently per sequence when it reaches
        window_size. Sequences that hit EOS or max_total_tokens become inactive
        but remain in the batch (their forward pass results are ignored).

        Returns list of B dicts, each with keys:
            all_token_ids: list[int]
            all_logprobs: list[float]
            segment_boundaries: list[int]
        """
        import torch
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import set_forward_context

        B = len(prompt_ids_list)
        if B == 0:
            return []

        t_start = time.time()
        model = self._get_model()
        device = self._get_device()
        vllm_config = self.model_runner.vllm_config

        kv_caches = self.model_runner.kv_caches
        num_layers = len(kv_caches)
        kv_shape = kv_caches[0].shape  # [2, num_blocks, block_size, num_kv_heads, head_size]
        num_total_blocks = kv_shape[1]
        block_size = kv_shape[2]

        max_blocks_per_seq = (window_size + block_size - 1) // block_size
        attn_layer_names = self._get_attn_layer_names(model)
        rng = torch.Generator(device=device)

        # --- Block allocation: B independent block sets ---
        free_blocks = self._find_free_blocks(num_total_blocks)
        total_needed = max_blocks_per_seq * B
        assert len(free_blocks) >= total_needed, (
            f"Need {total_needed} blocks for {B} seqs, only {len(free_blocks)} free"
        )
        per_seq_blocks: list[list[int]] = [
            free_blocks[i * max_blocks_per_seq:(i + 1) * max_blocks_per_seq]
            for i in range(B)
        ]

        # --- Per-sequence state ---
        prompt_lens: list[int] = []
        current_seq_lens = torch.zeros(B, dtype=torch.long, device=device)
        position_offsets = torch.zeros(B, dtype=torch.long, device=device)
        last_tokens = torch.zeros(B, dtype=torch.long, device=device)

        all_token_ids: list[list[int]] = [[] for _ in range(B)]
        all_logprobs: list[list[float]] = [[] for _ in range(B)]
        segment_boundaries: list[list[int]] = [[] for _ in range(B)]
        n_evictions = [0] * B
        active = [True] * B

        logger.info(
            "window_generate_batch: B=%d, window=%d, stride=%d, max_total=%d",
            B, window_size, stride, max_total_tokens,
        )

        # --- Serial prefill (each prompt has different length) ---
        t_prefill = time.time()
        for i in range(B):
            prompt_ids = prompt_ids_list[i]
            plen = len(prompt_ids)
            prompt_lens.append(plen)

            if plen >= window_size:
                logger.warning(
                    "Seq %d: prompt (%d tokens) >= window_size (%d). Skipping.",
                    i, plen, window_size,
                )
                active[i] = False
                current_seq_lens[i] = plen
                continue

            logits = _run_prefill(
                model=model,
                input_ids=torch.tensor(prompt_ids, dtype=torch.long, device=device),
                positions=torch.arange(plen, dtype=torch.long, device=device),
                seq_len=plen,
                block_ids=per_seq_blocks[i],
                block_size=block_size,
                attn_layer_names=attn_layer_names,
                vllm_config=vllm_config,
                device=device,
            )

            rng.manual_seed(i)
            token, logprob = _sample_single(logits[-1:], temperature, top_p, rng)
            all_token_ids[i].append(token.item())
            all_logprobs[i].append(logprob.item())
            current_seq_lens[i] = plen + 1
            last_tokens[i] = token

            if token.item() == eos_token_id:
                segment_boundaries[i].append(len(all_token_ids[i]))
                active[i] = False

        logger.info("Prefilled %d prompts in %.3fs", B, time.time() - t_prefill)

        if not any(active):
            return _build_results(B, all_token_ids, all_logprobs, segment_boundaries)

        # --- Build batched decode context ---
        batch_ctx = _BatchDecodeContext.create(
            B=B,
            per_seq_blocks=per_seq_blocks,
            block_size=block_size,
            max_blocks_per_seq=max_blocks_per_seq,
            attn_layer_names=attn_layer_names,
            vllm_config=vllm_config,
            device=device,
        )

        # GPU segment buffers
        seg_tokens = torch.zeros(B, window_size, dtype=torch.long, device=device)
        seg_lps = torch.zeros(B, window_size, dtype=torch.float32, device=device)
        seg_counts = [0] * B

        eos_check_interval = 64
        step = 0

        # --- Batched decode loop ---
        with set_forward_context(
            batch_ctx.attn_metadata_dict, vllm_config,
            virtual_engine=0, num_tokens=B,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            slot_mapping=batch_ctx.slot_mapping_ctx,
        ):
            while any(active):
                # --- Check eviction BEFORE decode (matches original serial code) ---
                for i in range(B):
                    if not active[i]:
                        continue
                    if int(current_seq_lens[i].item()) < window_size:
                        continue

                    # Flush segment to CPU
                    sc = seg_counts[i]
                    if sc > 0:
                        # Check for EOS in segment before flushing
                        eos_pos = (seg_tokens[i, :sc] == eos_token_id).nonzero(as_tuple=False)
                        if len(eos_pos) > 0:
                            first_eos = eos_pos[0].item()
                            current_seq_lens[i] -= (sc - first_eos - 1)
                            seg_counts[i] = first_eos + 1
                            _flush_seg(i, all_token_ids, all_logprobs,
                                       seg_tokens, seg_lps, seg_counts,
                                       segment_boundaries)
                            active[i] = False
                            continue

                    _flush_seg(i, all_token_ids, all_logprobs,
                               seg_tokens, seg_lps, seg_counts,
                               segment_boundaries)

                    # Check if last flushed token was EOS
                    if all_token_ids[i] and all_token_ids[i][-1] == eos_token_id:
                        active[i] = False
                        continue

                    # Check max_total_tokens before committing to more generation
                    if len(all_token_ids[i]) >= max_total_tokens:
                        active[i] = False
                        continue

                    # --- KV eviction for sequence i ---
                    t_evict = time.time()
                    kv_len = int(current_seq_lens[i].item()) - 1
                    plen = prompt_lens[i]

                    keys, values = _extract_kv(
                        kv_caches, per_seq_blocks[i], kv_len, block_size, num_layers,
                    )

                    suffix_len = max(0, kv_len - plen - stride)
                    new_keys, new_values = [], []
                    for li in range(num_layers):
                        kp = keys[li][:plen]
                        vp = values[li][:plen]
                        if suffix_len > 0:
                            ks = keys[li][kv_len - suffix_len:kv_len]
                            vs = values[li][kv_len - suffix_len:kv_len]
                        else:
                            ks = keys[li][:0]
                            vs = values[li][:0]
                        new_keys.append(torch.cat([kp, ks], dim=0))
                        new_values.append(torch.cat([vp, vs], dim=0))

                    new_len = plen + suffix_len
                    _scatter_kv(
                        kv_caches, new_keys, new_values,
                        per_seq_blocks[i], new_len, kv_len,
                        block_size, num_layers,
                    )

                    position_offsets[i] += (kv_len - new_len)
                    current_seq_lens[i] = new_len + 1
                    n_evictions[i] += 1

                    logger.info(
                        "Seq %d eviction %d: kv_len %d -> %d, position_offset=%d (%.3fs)",
                        i, n_evictions[i], kv_len, new_len,
                        int(position_offsets[i].item()),
                        time.time() - t_evict,
                    )

                if not any(active):
                    break

                # --- Update batch decode state ---
                batch_ctx.input_ids[:] = last_tokens
                # RoPE position = physical_pos + position_offset
                batch_ctx.positions[:] = current_seq_lens - 1 + position_offsets
                batch_ctx.seq_lens[:] = current_seq_lens.int()
                _update_batch_slots(batch_ctx, current_seq_lens)
                batch_ctx.metadata.max_seq_len = int(batch_ctx.seq_lens.max().item())

                # --- Single forward pass for all B sequences ---
                hidden = model(
                    input_ids=batch_ctx.input_ids,
                    positions=batch_ctx.positions,
                )
                logits = model.compute_logits(hidden)  # [B, vocab]

                # --- Vectorized sampling ---
                rng.manual_seed(step)
                tokens, lps = _sample_batch(logits, temperature, top_p, rng)

                # --- Per-sequence bookkeeping ---
                for i in range(B):
                    if not active[i]:
                        continue

                    # Check max_total_tokens before storing
                    total_so_far = len(all_token_ids[i]) + seg_counts[i]
                    if total_so_far >= max_total_tokens:
                        active[i] = False
                        continue

                    sc = seg_counts[i]
                    seg_tokens[i, sc] = tokens[i]
                    seg_lps[i, sc] = lps[i]
                    seg_counts[i] = sc + 1
                    last_tokens[i] = tokens[i]
                    current_seq_lens[i] += 1

                step += 1

                # --- Periodic EOS check ---
                if step % eos_check_interval == 0:
                    for i in range(B):
                        if not active[i]:
                            continue
                        sc = seg_counts[i]
                        if sc == 0:
                            continue
                        eos_pos = (seg_tokens[i, :sc] == eos_token_id).nonzero(as_tuple=False)
                        if len(eos_pos) > 0:
                            first_eos = eos_pos[0].item()
                            current_seq_lens[i] -= (sc - first_eos - 1)
                            seg_counts[i] = first_eos + 1
                            _flush_seg(i, all_token_ids, all_logprobs,
                                       seg_tokens, seg_lps, seg_counts,
                                       segment_boundaries)
                            active[i] = False

        # --- Final flush ---
        for i in range(B):
            sc = seg_counts[i]
            if sc > 0:
                eos_pos = (seg_tokens[i, :sc] == eos_token_id).nonzero(as_tuple=False)
                if len(eos_pos) > 0:
                    seg_counts[i] = eos_pos[0].item() + 1
                _flush_seg(i, all_token_ids, all_logprobs,
                           seg_tokens, seg_lps, seg_counts,
                           segment_boundaries)
            elif not segment_boundaries[i]:
                segment_boundaries[i].append(len(all_token_ids[i]))

        total_time = time.time() - t_start
        total_tokens = sum(len(t) for t in all_token_ids)
        logger.info(
            "window_generate_batch done: B=%d, %d tokens, %d evictions, %.2fs (%.1f tok/s)",
            B, total_tokens, sum(n_evictions), total_time,
            total_tokens / max(total_time, 1e-6),
        )

        return _build_results(B, all_token_ids, all_logprobs, segment_boundaries)


# ---------------------------------------------------------------------------
# _BatchDecodeContext: pre-allocated tensors for B sequences
# ---------------------------------------------------------------------------

class _BatchDecodeContext:
    """Pre-allocated tensors and metadata for batched decode steps.

    Each sequence has its own block_table row (independent block sets).
    slot_mapping is updated vectorized each step via _update_batch_slots.
    """

    __slots__ = (
        "B", "input_ids", "positions", "slot_mapping", "seq_lens",
        "block_table", "block_table_i64", "metadata", "attn_metadata_dict",
        "slot_mapping_ctx", "block_size",
    )

    @classmethod
    def create(
        cls,
        B: int,
        per_seq_blocks: list[list[int]],
        block_size: int,
        max_blocks_per_seq: int,
        attn_layer_names: list[str],
        vllm_config,
        device,
    ) -> "_BatchDecodeContext":
        import torch
        from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

        ctx = cls()
        ctx.B = B
        ctx.block_size = block_size

        ctx.input_ids = torch.zeros(B, dtype=torch.long, device=device)
        ctx.positions = torch.zeros(B, dtype=torch.long, device=device)
        ctx.slot_mapping = torch.zeros(B, dtype=torch.int64, device=device)
        ctx.seq_lens = torch.zeros(B, dtype=torch.int32, device=device)

        # Block tables: int32 for FlashAttention, int64 for slot computation
        padded = [
            blocks + [-1] * (max_blocks_per_seq - len(blocks))
            for blocks in per_seq_blocks
        ]
        ctx.block_table = torch.tensor(padded, dtype=torch.int32, device=device)
        ctx.block_table_i64 = ctx.block_table.long()

        ctx.metadata = FlashAttentionMetadata(
            num_actual_tokens=B,
            max_query_len=1,
            query_start_loc=torch.arange(B + 1, dtype=torch.int32, device=device),
            max_seq_len=0,
            seq_lens=ctx.seq_lens,
            block_table=ctx.block_table,
            slot_mapping=ctx.slot_mapping,
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
        )

        ctx.attn_metadata_dict = {name: ctx.metadata for name in attn_layer_names}
        # vLLM 0.16: slot_mapping must also be passed via set_forward_context as a
        # per-layer dict. unified_kv_cache_update reads it from forward_context, not
        # from the attention metadata object.
        ctx.slot_mapping_ctx = {name: ctx.slot_mapping for name in attn_layer_names}

        return ctx


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------

def _update_batch_slots(ctx: _BatchDecodeContext, current_seq_lens) -> None:
    """Vectorized slot_mapping update for all sequences in batch.

    CRITICAL: Uses current_seq_lens (physical KV position) for slot mapping,
    NOT positions (which include position_offset for RoPE). Without this
    separation, slot mapping overflows after eviction.
    """
    import torch

    pos_in_cache = current_seq_lens - 1
    block_indices = pos_in_cache // ctx.block_size
    offsets = pos_in_cache % ctx.block_size
    arange = torch.arange(ctx.B, device=pos_in_cache.device)
    block_ids = ctx.block_table_i64[arange, block_indices]
    ctx.slot_mapping[:] = block_ids * ctx.block_size + offsets


def _sample_batch(logits, temperature: float, top_p: float, rng):
    """Sample one token per sequence from batched logits [B, vocab]."""
    import torch

    B = logits.shape[0]
    arange = torch.arange(B, device=logits.device)

    if temperature <= 0:
        tokens = logits.argmax(dim=-1)
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        return tokens, log_probs[arange, tokens]

    logits_f = logits.float() / temperature
    log_probs = torch.log_softmax(logits_f, dim=-1)
    probs = log_probs.exp()

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        mask = (cumsum - sorted_probs) > top_p
        sorted_probs[mask] = 0.0
        sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
        idx = torch.multinomial(sorted_probs, 1, generator=rng).squeeze(-1)
        tokens = sorted_indices[arange, idx]
    else:
        tokens = torch.multinomial(probs, 1, generator=rng).squeeze(-1)

    return tokens, log_probs[arange, tokens]


def _sample_single(logits, temperature: float, top_p: float, rng):
    """Sample a single token from [1, vocab] logits. Used for prefill."""
    import torch

    if temperature <= 0:
        token = logits.argmax(dim=-1).squeeze()
        lp = torch.log_softmax(logits.float(), dim=-1).max(dim=-1).values.squeeze()
        return token, lp

    logits_f = logits.float().squeeze(0) / temperature
    log_probs = torch.log_softmax(logits_f, dim=-1)
    probs = log_probs.exp()

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        mask = (cumsum - sorted_probs) > top_p
        sorted_probs[mask] = 0.0
        sorted_probs /= sorted_probs.sum()
        idx = torch.multinomial(sorted_probs, 1, generator=rng)
        token = sorted_indices[idx].squeeze()
        lp = log_probs[token]
    else:
        token = torch.multinomial(probs, 1, generator=rng).squeeze()
        lp = log_probs[token]

    return token, lp


# ---------------------------------------------------------------------------
# Prefill (per-sequence, unchanged from serial version)
# ---------------------------------------------------------------------------

def _run_prefill(
    model, input_ids, positions,
    seq_len: int, block_ids: list[int], block_size: int,
    attn_layer_names: list[str], vllm_config, device,
):
    """Run prefill forward pass for a single sequence."""
    import torch
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import set_forward_context
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    slots = []
    for i in range(seq_len):
        bi = i // block_size
        off = i % block_size
        slots.append(block_ids[bi] * block_size + off)

    slot_mapping = torch.tensor(slots, dtype=torch.int64, device=device)
    block_table = torch.tensor(block_ids, dtype=torch.int32, device=device).unsqueeze(0)

    metadata = FlashAttentionMetadata(
        num_actual_tokens=seq_len,
        max_query_len=seq_len,
        query_start_loc=torch.tensor([0, seq_len], dtype=torch.int32, device=device),
        max_seq_len=seq_len,
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
        block_table=block_table,
        slot_mapping=slot_mapping,
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
    )

    attn_md = {name: metadata for name in attn_layer_names}
    slot_mapping_ctx = {name: slot_mapping for name in attn_layer_names}
    with set_forward_context(attn_md, vllm_config, virtual_engine=0,
                             num_tokens=seq_len, cudagraph_runtime_mode=CUDAGraphMode.NONE,
                             slot_mapping=slot_mapping_ctx):
        hidden = model(input_ids=input_ids, positions=positions)

    return model.compute_logits(hidden)


# ---------------------------------------------------------------------------
# KV cache manipulation
# ---------------------------------------------------------------------------

def _extract_kv(kv_caches, block_ids, kv_len, block_size, num_layers):
    """Extract KV from paged blocks as contiguous tensors per layer."""
    keys, values = [], []
    n_blk = (kv_len + block_size - 1) // block_size
    bids = block_ids[:n_blk]

    for li in range(num_layers):
        kv = kv_caches[li]
        k = kv[0][bids].reshape(-1, kv.shape[3], kv.shape[4])[:kv_len]
        v = kv[1][bids].reshape(-1, kv.shape[3], kv.shape[4])[:kv_len]
        keys.append(k.clone())
        values.append(v.clone())

    return keys, values


def _scatter_kv(kv_caches, new_keys, new_values, block_ids,
                new_len, old_len, block_size, num_layers):
    """Scatter rebuilt KV [prompt | suffix] back to paged blocks.
    Zeros out blocks that are no longer used."""
    n_new = (new_len + block_size - 1) // block_size
    n_old = (old_len + block_size - 1) // block_size

    for li in range(num_layers):
        kv = kv_caches[li]
        kd, vd = new_keys[li], new_values[li]

        for bi in range(n_new):
            bid = block_ids[bi]
            s = bi * block_size
            e = min(s + block_size, new_len)
            ln = e - s
            kv[0][bid, :ln] = kd[s:e]
            kv[1][bid, :ln] = vd[s:e]
            if ln < block_size:
                kv[0][bid, ln:] = 0
                kv[1][bid, ln:] = 0

        for bi in range(n_new, n_old):
            bid = block_ids[bi]
            kv[0][bid] = 0
            kv[1][bid] = 0


# ---------------------------------------------------------------------------
# Segment flush + result building
# ---------------------------------------------------------------------------

def _flush_seg(i, all_token_ids, all_logprobs,
               seg_tokens, seg_lps, seg_counts, segment_boundaries):
    """Transfer segment tokens from GPU buffer to CPU list for sequence i."""
    sc = seg_counts[i]
    if sc > 0:
        all_token_ids[i].extend(seg_tokens[i, :sc].tolist())
        all_logprobs[i].extend(seg_lps[i, :sc].tolist())
    segment_boundaries[i].append(len(all_token_ids[i]))
    seg_counts[i] = 0


def _build_results(B, all_token_ids, all_logprobs, segment_boundaries):
    """Build final result dicts for all B sequences."""
    return [
        {
            "all_token_ids": all_token_ids[i],
            "all_logprobs": all_logprobs[i],
            "segment_boundaries": segment_boundaries[i],
        }
        for i in range(B)
    ]
