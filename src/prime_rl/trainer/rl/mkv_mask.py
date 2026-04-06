"""MKV-Full: SDPA dense block sliding window mask for single-pass training.

Reproduces the inference-time KV eviction attention pattern in a SINGLE forward
pass over the entire trajectory. Gradients flow cross-chunk through retained KV
entries — provably identical to BPTT with K=infinity (see docs/methods.md).

The dense [1, 1, S, S] bool mask is passed via HF's ``attention_mask`` kwarg to
``Qwen3ForCausalLM.forward()``; HF routes it to its SDPA kernel as ``attn_mask``.
Using the same SDPA kernel M3 uses keeps training-time numerics byte-compatible
with the rest of the stack.

Mask formula for query at absolute position q_idx:
  P        = prompt length
  W_asst   = window_total - P  (assistant token capacity of window 0)
  G        = stride            (assistant entries evicted per boundary)
  t        = q_idx - P         (0-indexed assistant position)
  T0       = W_asst - 1        (first eviction triggered when t == T0)

  n_ev  = 0                         if t <  T0
  n_ev  = (t - T0) // G + 1         if t >= T0
  vs_abs = P + n_ev * G             (first visible assistant KV position)
  mask = (kv_idx <= q_idx) & ((kv_idx < P) | (kv_idx >= vs_abs))

Prompt queries (q_idx < P) are purely causal.

The T0 = W_asst - 1 threshold matches inference: eviction fires when
current_seq_lens == window_size, which occurs BEFORE the forward that would
write the (W_asst-1)-th assistant token into cache (see worker.py eviction
check ``current_seq_lens[i] < window_size`` -> continue).
"""

from __future__ import annotations

import torch


def build_mkv_dense_mask(
    seq_len: int,
    prompt_len: int,
    window_asst: int,
    stride: int,
    device: torch.device,
) -> torch.Tensor:
    """Build a dense [1, 1, S, S] bool mask reproducing MKV inference attention.

    True = attend, False = mask out. Includes the causal constraint.

    Args:
        seq_len: Total sequence length S (prompt + all completion tokens).
        prompt_len: P.
        window_asst: W_asst = window_total - P.
        stride: G.
        device: torch device for the mask tensor.

    Returns:
        Bool tensor of shape [1, 1, S, S] suitable as HF's 4D ``attention_mask``
        (equivalently, ``F.scaled_dot_product_attention(attn_mask=...)``).
    """
    P = prompt_len
    G = stride
    T0 = window_asst - 1  # first eviction threshold

    q = torch.arange(seq_len, device=device).view(-1, 1)   # [S, 1]
    kv = torch.arange(seq_len, device=device).view(1, -1)  # [1, S]

    causal = kv <= q

    t = q - P  # [S, 1]
    delta = t - T0
    n_ev = torch.where(
        delta >= 0,
        torch.div(delta, G, rounding_mode="floor") + 1,
        torch.zeros_like(delta),
    )
    vs_abs = P + n_ev * G  # [S, 1]
    # Prompt queries (q_idx < P) never evict — force vs_abs=0 so pure causal wins
    vs_abs = torch.where(q < P, torch.zeros_like(vs_abs), vs_abs)

    mask = causal & ((kv < P) | (kv >= vs_abs))
    return mask.view(1, 1, seq_len, seq_len)
