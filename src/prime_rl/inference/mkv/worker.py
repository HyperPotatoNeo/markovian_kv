"""WindowGenerateWorker: per-sequence generation with KV eviction.

Drives model forward passes manually with FlashAttention metadata.
When sequence length reaches window_size, evicts oldest KV entries
(keeping prompt + most recent tokens) by extracting KV, rebuilding
with [prompt | suffix], and scattering back.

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
        from vllm.attention.layer import Attention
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
        """Generate B sequences independently, each with KV eviction at window_size."""
        results = []
        for prompt_ids in prompt_ids_list:
            result = self._window_generate_single(
                prompt_ids, window_size, stride, max_total_tokens,
                temperature, top_p, eos_token_id,
            )
            results.append(result)
        return results

    def _window_generate_single(
        self,
        prompt_ids: list[int],
        window_size: int,
        stride: int,
        max_total_tokens: int,
        temperature: float,
        top_p: float,
        eos_token_id: int,
    ) -> dict:
        """Generate one sequence with KV eviction."""
        import torch
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import set_forward_context
        from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

        t_start = time.time()
        model = self._get_model()
        device = self._get_device()
        vllm_config = self.model_runner.vllm_config

        kv_caches = self.model_runner.kv_caches
        num_layers = len(kv_caches)
        kv_shape = kv_caches[0].shape
        num_total_blocks = kv_shape[1]
        block_size = kv_shape[2]

        max_possible_len = window_size
        max_blocks_needed = (max_possible_len + block_size - 1) // block_size

        my_blocks = self._find_free_blocks(num_total_blocks)
        assert len(my_blocks) >= max_blocks_needed, (
            f"Need {max_blocks_needed} blocks, only {len(my_blocks)} free"
        )
        my_blocks = my_blocks[:max_blocks_needed]

        attn_layer_names = self._get_attn_layer_names(model)
        prompt_len = len(prompt_ids)

        # Edge case: prompt fills or exceeds the window
        if prompt_len >= window_size:
            logger.warning(
                "Prompt (%d tokens) >= window_size (%d). No room for generation.",
                prompt_len, window_size,
            )
            return {"all_token_ids": [], "all_logprobs": [], "segment_boundaries": []}

        # --- Helper: build decode context ---
        def _make_decode_ctx():
            ctx_input_ids = torch.zeros(1, dtype=torch.long, device=device)
            ctx_positions = torch.zeros(1, dtype=torch.long, device=device)
            ctx_slot_mapping = torch.zeros(1, dtype=torch.int64, device=device)
            ctx_seq_lens = torch.zeros(1, dtype=torch.int32, device=device)
            ctx_block_table = torch.tensor(my_blocks, dtype=torch.int32, device=device).unsqueeze(0)

            metadata = FlashAttentionMetadata(
                num_actual_tokens=1, max_query_len=1,
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
                max_seq_len=0, seq_lens=ctx_seq_lens,
                block_table=ctx_block_table, slot_mapping=ctx_slot_mapping,
                use_cascade=False, common_prefix_len=0,
                cu_prefix_query_lens=None, prefix_kv_lens=None, suffix_kv_lens=None,
            )
            attn_md = {name: metadata for name in attn_layer_names}
            slot_md = {name: ctx_slot_mapping for name in attn_layer_names}
            return ctx_input_ids, ctx_positions, ctx_slot_mapping, ctx_seq_lens, metadata, attn_md, slot_md

        # --- Helper: run prefill ---
        def _run_prefill(input_ids_t, positions_t, seq_len):
            slots = []
            for i in range(seq_len):
                bi = i // block_size
                off = i % block_size
                slots.append(my_blocks[bi] * block_size + off)
            sm = torch.tensor(slots, dtype=torch.int64, device=device)
            bt = torch.tensor(my_blocks, dtype=torch.int32, device=device).unsqueeze(0)
            md = FlashAttentionMetadata(
                num_actual_tokens=seq_len, max_query_len=seq_len,
                query_start_loc=torch.tensor([0, seq_len], dtype=torch.int32, device=device),
                max_seq_len=seq_len,
                seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
                block_table=bt, slot_mapping=sm,
                use_cascade=False, common_prefix_len=0,
                cu_prefix_query_lens=None, prefix_kv_lens=None, suffix_kv_lens=None,
            )
            amd = {name: md for name in attn_layer_names}
            with set_forward_context(amd, vllm_config, virtual_engine=0,
                                     num_tokens=seq_len, cudagraph_runtime_mode=CUDAGraphMode.NONE):
                hidden = model(input_ids=input_ids_t, positions=positions_t)
            return model.compute_logits(hidden)

        # --- Helper: sample token ---
        def _sample(logits_1, seed_val):
            if temperature <= 0:
                tok = logits_1.argmax(dim=-1).squeeze()
                lp = torch.log_softmax(logits_1.float(), dim=-1).max(dim=-1).values.squeeze()
                return tok, lp
            lf = logits_1.float().squeeze(0) / temperature
            lps = torch.log_softmax(lf, dim=-1)
            probs = lps.exp()
            rng.manual_seed(seed_val)
            if top_p < 1.0:
                sp, si = torch.sort(probs, descending=True)
                cs = torch.cumsum(sp, dim=-1)
                mask = (cs - sp) > top_p
                sp[mask] = 0.0
                sp /= sp.sum()
                idx = torch.multinomial(sp, 1, generator=rng)
                tok = si[idx].squeeze()
                lp = lps[tok]
            else:
                tok = torch.multinomial(probs, 1, generator=rng).squeeze()
                lp = lps[tok]
            return tok, lp

        # --- Helper: extract KV from paged blocks ---
        def _extract_kv(kv_len):
            keys, vals = [], []
            n_blk = (kv_len + block_size - 1) // block_size
            bids = my_blocks[:n_blk]
            for li in range(num_layers):
                kv = kv_caches[li]
                k = kv[0][bids].reshape(-1, kv.shape[3], kv.shape[4])[:kv_len]
                v = kv[1][bids].reshape(-1, kv.shape[3], kv.shape[4])[:kv_len]
                keys.append(k.clone())
                vals.append(v.clone())
            return keys, vals

        # --- Helper: scatter KV back to paged blocks ---
        def _scatter_kv(keys, vals, new_len, old_len):
            n_new = (new_len + block_size - 1) // block_size
            n_old = (old_len + block_size - 1) // block_size
            for li in range(num_layers):
                kv = kv_caches[li]
                kd, vd = keys[li], vals[li]
                for bi in range(n_new):
                    bid = my_blocks[bi]
                    s = bi * block_size
                    e = min(s + block_size, new_len)
                    ln = e - s
                    kv[0][bid, :ln] = kd[s:e]
                    kv[1][bid, :ln] = vd[s:e]
                    if ln < block_size:
                        kv[0][bid, ln:] = 0
                        kv[1][bid, ln:] = 0
                for bi in range(n_new, n_old):
                    bid = my_blocks[bi]
                    kv[0][bid] = 0
                    kv[1][bid] = 0

        rng = torch.Generator(device=device)

        logger.info(
            "window_generate: prompt_len=%d, window=%d, stride=%d, max_total=%d",
            prompt_len, window_size, stride, max_total_tokens,
        )

        # --- Prefill ---
        t_prefill = time.time()
        input_ids_t = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        positions_t = torch.arange(prompt_len, dtype=torch.long, device=device)
        logits = _run_prefill(input_ids_t, positions_t, prompt_len)
        logger.info("Prefill: %d tokens in %.3fs", prompt_len, time.time() - t_prefill)

        current_seq_len = prompt_len
        position_offset = 0

        first_token, first_logprob = _sample(logits[-1:], seed_val=0)
        all_token_ids = [first_token.item()]
        all_logprobs = [first_logprob.item()]
        current_seq_len += 1
        last_token_gpu = first_token.view(1)

        # GPU buffers for segment tokens
        seg_token_ids = torch.zeros(window_size, dtype=torch.long, device=device)
        seg_logprobs = torch.zeros(window_size, dtype=torch.float32, device=device)

        segment_boundaries: list[int] = []
        eos_check_interval = 64
        eos_hit = (first_token.item() == eos_token_id)
        n_evictions = 0

        # Build decode context
        ctx_ids, ctx_pos, ctx_sm, ctx_sl, ctx_md, ctx_amd, ctx_smd = _make_decode_ctx()

        # Decode loop
        with set_forward_context(ctx_amd, vllm_config, virtual_engine=0,
                                 num_tokens=1, cudagraph_runtime_mode=CUDAGraphMode.NONE):
            seg_count = 0

            while len(all_token_ids) + seg_count < max_total_tokens and not eos_hit:
                # Check if we need to evict
                if current_seq_len >= window_size:
                    # Flush segment to CPU
                    if seg_count > 0:
                        all_token_ids.extend(seg_token_ids[:seg_count].tolist())
                        all_logprobs.extend(seg_logprobs[:seg_count].tolist())
                    segment_boundaries.append(len(all_token_ids))
                    seg_count = 0

                    # Check if last flushed token was EOS
                    if all_token_ids[-1] == eos_token_id:
                        eos_hit = True
                        break

                    # KV eviction
                    kv_len = current_seq_len - 1
                    t_evict = time.time()
                    keys, values = _extract_kv(kv_len)

                    suffix_len = max(0, kv_len - prompt_len - stride)
                    new_keys, new_values = [], []
                    for li in range(num_layers):
                        kp = keys[li][:prompt_len]
                        vp = values[li][:prompt_len]
                        ks = keys[li][kv_len - suffix_len:kv_len] if suffix_len > 0 else keys[li][:0]
                        vs = values[li][kv_len - suffix_len:kv_len] if suffix_len > 0 else values[li][:0]
                        new_keys.append(torch.cat([kp, ks], dim=0))
                        new_values.append(torch.cat([vp, vs], dim=0))

                    new_len = prompt_len + suffix_len
                    _scatter_kv(new_keys, new_values, new_len, kv_len)

                    position_offset += stride
                    current_seq_len = new_len + 1
                    n_evictions += 1

                    logger.info(
                        "Eviction %d: kv_len %d -> %d, position_offset=%d (%.3fs)",
                        n_evictions, kv_len, new_len, position_offset,
                        time.time() - t_evict,
                    )

                # Decode one token
                position = current_seq_len - 1 + position_offset
                ctx_ids[0] = last_token_gpu
                ctx_pos[0] = position
                pos_in_cache = current_seq_len - 1
                bi = pos_in_cache // block_size
                off = pos_in_cache % block_size
                ctx_sm[0] = my_blocks[bi] * block_size + off
                ctx_sl[0] = current_seq_len
                ctx_md.max_seq_len = current_seq_len

                hidden = model(input_ids=ctx_ids, positions=ctx_pos)
                decode_logits = model.compute_logits(hidden)

                seed = len(all_token_ids) + seg_count
                token, logprob = _sample(decode_logits, seed_val=seed)

                seg_token_ids[seg_count] = token
                seg_logprobs[seg_count] = logprob
                seg_count += 1

                last_token_gpu = token.view(1)
                current_seq_len += 1

                # Periodic EOS check
                if seg_count % eos_check_interval == 0:
                    eos_positions = (seg_token_ids[:seg_count] == eos_token_id).nonzero(as_tuple=False)
                    if len(eos_positions) > 0:
                        first_eos = eos_positions[0].item()
                        extra = seg_count - first_eos - 1
                        seg_count = first_eos + 1
                        current_seq_len -= extra
                        eos_hit = True

        # Final EOS check
        if not eos_hit and seg_count > 0:
            eos_positions = (seg_token_ids[:seg_count] == eos_token_id).nonzero(as_tuple=False)
            if len(eos_positions) > 0:
                first_eos = eos_positions[0].item()
                seg_count = first_eos + 1

        # Flush remaining segment
        if seg_count > 0:
            all_token_ids.extend(seg_token_ids[:seg_count].tolist())
            all_logprobs.extend(seg_logprobs[:seg_count].tolist())
        segment_boundaries.append(len(all_token_ids))

        total_time = time.time() - t_start
        logger.info(
            "window_generate done: %d tokens, %d evictions, %.2fs (%.1f tok/s)",
            len(all_token_ids), n_evictions, total_time,
            len(all_token_ids) / max(total_time, 1e-6),
        )

        return {
            "all_token_ids": all_token_ids,
            "all_logprobs": all_logprobs,
            "segment_boundaries": segment_boundaries,
        }
