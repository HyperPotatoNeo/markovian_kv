# MKV-RL Implementation Guide

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  Node 0: Inference (4× A100)                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  vLLM Server (DP=4)                                      │   │
│  │  ├── /v1/chat/completions          (M1, M2)              │   │
│  │  ├── /v1/chat/completions/tokens   (M2 windows 1+)       │   │
│  │  └── /window_generate              (M3, M4)              │   │
│  │      └── WindowGenerateWorker.window_generate()           │   │
│  │          └── KV eviction: torch.copy_ (~0.1ms)            │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  Orchestrator (CPU)                                              │
│  ├── EnvGroup → SlidingWindowEnv (M2) or MkvEnv (M3/M4)        │
│  ├── Advantage computation (GRPO group normalize)                │
│  └── Weight broadcast (filesystem)                               │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│  Node 1: Trainer (4× A100, FSDP)                               │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  M1: forward(input_ids, position_ids)  [flash_attn]      │   │
│  │  M2: forward(input_ids, position_ids)  [flash_attn]      │   │
│  │  M3: segmented_forward_detached()      [flash_attn]      │   │
│  │  M4: forward() + FlexAttention         [block mask]       │   │
│  └──────────────────────────────────────────────────────────┘   │
│  GRPO loss → backward → optimizer step → broadcast weights      │
└─────────────────────────────────────────────────────────────────┘
```

---

## Method 1: Full Context — No Code Changes

Just a TOML config pointing to rg-mix-env with seq_len=16384.

**Data flow**: Standard prime-rl single-turn → interleave_rollout → TrainingSample → forward → loss.

---

## Method 2: Markovian Thinker — SlidingWindowEnv

### File: `experiments/mkv_rl/sliding_window_env.py` (~180 lines)

**Data flow**:
```
SlidingWindowEnv.rollout()
  │
  ├── Window 0: client.chat.completions.create(messages=prompt)
  │   → response.prompt_token_ids  → cache as original_prompt_ids
  │   → response.completion_ids    → all_completion_ids += completion_ids
  │   → Record trajectory step 0
  │
  ├── Window 1+: retained = all_completion_ids[G:]
  │   → next_prompt = original_prompt_ids + retained
  │   → client.chat.completions.create(tokens=next_prompt)  # pre-tokenized
  │   → Record trajectory step k
  │
  └── Score: decode full text, pass to inner_env rubric
      → state["reward"] = rubric(full_completion_text)

branch_rollout(state) → [TrainingSample per window]
  │
  └── Each sample: prompt_ids = window_prompt, completion_ids = window_completion
      → Standard causal forward, GRPO loss
```

**Key implementation detail**: Window 0 uses `/v1/chat/completions` (text messages). Windows 1+ use `/v1/chat/completions/tokens` (pre-tokenized). The token endpoint overrides chat template tokenization with `request.tokens` (serving_chat_with_tokens.py:130).

---

## Method 3: MKV-Detached — Inference + Segmented Training

### Inference: `src/prime_rl/inference/mkv/worker.py` (~200 lines)

**KV eviction** (the core operation, ~20 lines):
```python
def _evict_prefix_kv(kv_caches, block_ids, block_size,
                     prompt_len, drop_size, num_layers, old_seq_len):
    """Copy retained KV over prefix, zero stale data. Uses paged block gather/scatter."""
    new_asst_len = old_seq_len - prompt_len - drop_size
    n_blocks = (old_seq_len + block_size - 1) // block_size
    bids = block_ids[:n_blocks]
    for layer_idx in range(num_layers):
        kv = kv_caches[layer_idx]  # (2, total_blocks, block_size, H, D)
        # Gather: paged blocks → contiguous (same pattern as compaction-rl _extract_kv)
        K = kv[0][bids].reshape(-1, kv.shape[3], kv.shape[4])[:old_seq_len]
        V = kv[1][bids].reshape(-1, kv.shape[3], kv.shape[4])[:old_seq_len]
        # Build new KV: [prompt | retained_suffix]
        new_K = torch.cat([K[:prompt_len], K[prompt_len + drop_size:]], dim=0)
        new_V = torch.cat([V[:prompt_len], V[prompt_len + drop_size:]], dim=0)
        new_len = new_K.shape[0]
        # Scatter: contiguous → paged blocks (pad to block-aligned, zero stale)
        padded_len = n_blocks * block_size
        K_pad = torch.zeros(padded_len, *K.shape[1:], dtype=K.dtype, device=K.device)
        V_pad = torch.zeros(padded_len, *V.shape[1:], dtype=V.dtype, device=V.device)
        K_pad[:new_len] = new_K
        V_pad[:new_len] = new_V
        kv[0, bids] = K_pad.view(n_blocks, block_size, *K.shape[1:])
        kv[1, bids] = V_pad.view(n_blocks, block_size, *V.shape[1:])
```

**Note**: KV is stored in paged blocks (not contiguous). Must gather by `block_ids`, operate on contiguous tensor, then scatter back. Pattern copied from compaction-rl's `_extract_kv` / `_inject_compacted_kv`.

**Data flow (inference)**:
```
/window_generate → _WindowBatcher → collective_rpc("window_generate", ...)
  │
  └── WindowGenerateWorker.window_generate(prompt_ids, ...)
      ├── _run_prefill(prompt) → logits → sample first token
      ├── Decode loop:
      │   ├── _decode_step → token, logprob
      │   ├── If seq_len >= 4096:
      │   │   ├── _evict_prefix_kv()  [~0.1ms]
      │   │   ├── position_offset += G
      │   │   └── Record segment_boundary
      │   └── Continue until EOS or 16k
      └── Return: all_token_ids, all_logprobs, diagnostics{segment_boundaries}
```

### Training: `src/prime_rl/trainer/rl/window_forward.py` (~200 lines)

**Requires `impl = "hf"` in trainer config** (custom prime-rl model does not support `use_cache` / `past_key_values`).

```python
def segmented_forward_detached(model, input_ids, position_ids,
                                segment_boundaries, prompt_len, drop_size, ...):
    """Segmented forward with KV prefix dropping and detach."""
    # KV capture hook (FSDP may not propagate past_key_values through output)
    captured_kv = {}
    backbone = model.model  # inner LlamaModel
    hook = backbone.register_forward_hook(
        lambda _mod, _inp, out: captured_kv.update(
            {'past_key_values': out.past_key_values} if hasattr(out, 'past_key_values') else {}))

    past_key_values = None
    all_logits = []

    for seg_idx, (seg_start, seg_end) in enumerate(segments):
        out = model(input_ids[:, seg_start:seg_end],
                    position_ids[:, seg_start:seg_end],
                    past_key_values=past_key_values, use_cache=True)

        if not last_segment:
            all_logits.append(out.logits[:, :-1])  # drop boundary overlap
            # Extract KV from hook (not out.past_key_values which may be None through FSDP)
            kv = _get_kv_from_cache(captured_kv['past_key_values'])
            captured_kv.clear()
            past_key_values = _drop_and_detach(kv, prompt_len, drop_size)
        else:
            all_logits.append(out.logits)

    hook.remove()
    return {"logits": torch.cat(all_logits, dim=1)}
```

**Data flow (training)**:
```
MkvEnv → state["extras"]["segment_boundaries"]
  → interleave_rollout → TrainingSample.segment_boundaries
  → MicroBatch.segment_boundaries
  → train.py: if segment_boundaries and window_drop_size:
      segmented_forward_detached(model, ..., segment_boundaries, drop_size=512)
```

---

## Method 4: MKV-Full — FlexAttention Block Mask

### Inference: IDENTICAL to Method 3.

### Training: `src/prime_rl/trainer/rl/mkv_mask.py` (~60 lines)

```python
def build_mkv_block_mask(S, P, W, stride, device, BLOCK_SIZE=128):
    def mask_mod(b, h, q_idx, kv_idx):
        causal = kv_idx <= q_idx
        t = q_idx - P
        k = torch.where(t < W, torch.ones_like(t), 2 + (t - W) // stride)
        vs = P + (k - 1) * stride
        vs = torch.where(q_idx < P, torch.zeros_like(vs), vs)
        return causal & ((kv_idx < P) | (kv_idx >= vs))
    return create_block_mask(mask_mod, B=1, H=None, Q_LEN=S, KV_LEN=S,
                             device=device, BLOCK_SIZE=BLOCK_SIZE)
```

### FlexAttentionMKV: `src/prime_rl/trainer/models/layers/attn.py` (add ~80 lines)

Thread-local mask passing (avoids changing model forward signature):
```python
_MKV_MASK_STATE = threading.local()

class FlexAttentionMKV(nn.Module):
    def forward(self, hidden_states, position_embeddings, cu_seqlens=None, ...):
        q, k, v = self.project_and_rope(hidden_states, position_embeddings)
        block_mask = getattr(_MKV_MASK_STATE, 'block_mask', None)
        if block_mask is not None:
            out = flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True)
        else:
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        return self.o_proj(out), None
```

**Data flow (training)**:
```
train.py: if mkv_full.enabled and segment_boundaries:
    P = micro_batch.prompt_len
    block_mask = build_mkv_block_mask(S, P, W=4096-P, stride=512, device)
    set_mkv_block_mask(block_mask)
    out = forward(model, input_ids, position_ids, ...)  # single pass, 16k
    clear_mkv_block_mask()
    # Gradients flow through retained KV → G_distal term preserved
```

---

## File Index

### New files
| File | Lines | Method |
|------|:---:|:---:|
| `experiments/mkv_rl/sliding_window_env.py` | ~180 | M2 |
| `experiments/mkv_rl/mkv_env.py` | ~120 | M3,M4 |
| `experiments/mkv_rl/full_context.toml` | ~50 | M1 |
| `experiments/mkv_rl/markov_thinker.toml` | ~60 | M2 |
| `experiments/mkv_rl/mkv_detached.toml` | ~60 | M3 |
| `experiments/mkv_rl/mkv_full.toml` | ~60 | M4 |
| `experiments/mkv_rl/launch.sh` | ~40 | All |
| `src/prime_rl/inference/mkv/worker.py` | ~200 | M3,M4 |
| `src/prime_rl/inference/mkv/routes.py` | ~120 | M3,M4 |
| `src/prime_rl/trainer/rl/window_forward.py` | ~200 | M3 |
| `src/prime_rl/trainer/rl/mkv_mask.py` | ~60 | M4 |

### Modified files
| File | Change |
|------|--------|
| `src/prime_rl/trainer/models/layers/attn.py` | +FlexAttentionMKV (~80 lines) |
| `src/prime_rl/trainer/rl/train.py` | +dispatch (~25 lines) |
| `src/prime_rl/trainer/rl/config.py` | +window_drop_size, MKVFullConfig |
| `src/prime_rl/trainer/batch.py` | +prompt_len, packing bypass |
| `src/prime_rl/transport/types.py` | +segment_boundaries on TrainingSample and MicroBatch |
| `src/prime_rl/inference/vllm/server.py` | +mkv routes/worker |

### Model impl requirements
| Method | `impl` | `attn` | Why |
|--------|--------|--------|-----|
| M1 Full Context | hf | flash_attention_2 | Standard forward |
| M2 Markov Thinker | hf | flash_attention_2 | Standard forward |
| M3 MKV-Detached | **hf** | flash_attention_2 | Needs `use_cache=True` / `past_key_values` |
| M4 MKV-Full | **custom** | **flex_attention** | Single pass, no use_cache; needs FlexAttentionMKV |

**Total new code: ~1400 lines + ~300 lines config/scripts**

---

## Verification Tests

1. **Mask correctness**: `build_mkv_block_mask` matches dense mask for small sequences
2. **KV eviction correctness**: Evicted KV matches recomputed-from-text KV for common tokens
3. **Logprob match**: segmented_forward_detached logprobs match per-window independent forward
4. **G_distal nonzero**: `grad(MKV-Full) - grad(MKV-Detached) != 0`
5. **Cross-method first window**: All 4 methods identical before any compaction
6. **Inference invariant**: MKV-Detached and MKV-Full produce identical trajectories
