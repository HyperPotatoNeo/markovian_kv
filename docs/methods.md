# MKV-RL: Method Descriptions

## Notation

- **Prompt**: $x = (x_1, \ldots, x_P)$, P tokens (system + user + chat template)
- **Trajectory**: $\tau = (a_1, \ldots, a_T)$, T assistant tokens generated autoregressively
- **Policy**: $\pi_\theta(a_t | \text{context}_t)$ — transformer with parameters $\theta$
- **Reward**: $R(\tau) \in \{0, 1\}$ — binary, from rg-mix-env rubric on final answer
- **Window**: W = 4096 - P assistant tokens (first window capacity)
- **Stride**: G = 512 tokens dropped per compaction event
- **GRPO**: Group Relative Policy Optimization with prime-rl defaults

The 4 algorithms differ in:
1. **What context_t contains** during inference (full history vs bounded window)
2. **How KV state is carried** across windows (text vs KV tensors vs nothing)
3. **Which gradient paths** exist during training (G_local only vs G_local + G_distal)

---

## Algorithm 1: Full Context (Upper Bound)

### Inference
Standard autoregressive generation with full causal attention over all previous tokens:

$$\pi_\text{FC}(a_t | s_t) = \text{softmax}(f_\theta(x, a_1, \ldots, a_{t-1}))_{a_t}$$

No windowing, no compaction. Maximum context: 16k tokens.

### Training
Single forward pass with standard causal mask. flash_attn_varlen (efficient).

### Gradient
Full gradient through all T positions: $G_\text{local} + G_\text{distal}$ everywhere.

### Complexity
- Attention: $O(T^2 \cdot d)$
- KV cache: $O(T \cdot L \cdot d)$

---

## Algorithm 2: Markovian Thinker (Token-Space Sliding Window)

### Inference
Maintains a sliding window of 4096 total tokens (prompt + completions). Operates entirely in **token space** — no text decoding/re-encoding.

**Window loop**:
1. Window 0: Generate up to W = 4096 - P assistant tokens
2. If window full: drop first G=512 completion token IDs
3. Build next prompt: `original_prompt_ids + retained_completion_ids`
4. Send to vLLM via `/v1/chat/completions/tokens` (pre-tokenized endpoint)
5. Generate G new tokens to refill window
6. Repeat until EOS or 16k total tokens

**KV cache is NOT reused** — each window is a fresh vLLM generation call. The retained tokens are re-encoded from scratch.

At window $k$, the model sees:

$$\pi_\text{MT}(a_t | s_t) = \text{softmax}(f_\theta(\text{prompt\_ids}, \text{retained\_ids}, a_{kG+1}, \ldots, a_{t-1}))_{a_t}$$

### Training
**Branching strategy**: Each complete window becomes a separate TrainingSample.

- Window $k$'s `prompt_ids` = `original_prompt_ids + retained_completion_ids` (token concat)
- Window $k$'s `completion_ids` = newly generated tokens in that window
- All windows receive the terminal reward
- Standard causal forward per sample (within 4096 tokens)
- No trainer modifications needed

### Gradient

$$\nabla_\theta L = A \sum_k G_\text{local}^{(k)}$$

No $G_\text{distal}$ — each window's gradient is independent. Cross-window learning signal comes only from shared parameters $\theta$.

### Information Loss
- **Representational**: Retained tokens are just integer IDs. Re-encoding reconstructs KV from scratch, losing emergent intermediate representations that the transformer built up during the discarded prefix.
- **Gradient**: No cross-chunk gradient flow.

---

## Algorithm 3: MKV-Detached (KV State, No Cross-Chunk Gradients)

### Inference
Same sliding window as Algorithm 2, but **KV entries are preserved** across windows.

When the 4096-token window fills:
1. **KV eviction**: Copy last C = W - G assistant KV entries to overwrite prefix positions
   - `new_K[P:P+C] = old_K[P+G:P+W]` (simple contiguous `torch.copy_`)
   - Zero stale positions beyond new seq_len
   - Update `position_offset += G` for RoPE
2. Continue generating from retained KVs (no re-encoding)

Cost of eviction: ~0.1ms on A100 (paged block gather/scatter for retained KV entries).

At window $k$:

$$\pi_\text{DET}(a_t | s_t) = \text{softmax}(f_\theta(\text{sg}[K^{(k)}, V^{(k)}], a_{kG+1}, \ldots, a_{t-1}))_{a_t}$$

where $\text{sg}[\cdot]$ = stop-gradient (detach in training).

### Training
**Interleaved strategy** with segmented forward:
1. Full trajectory as single TrainingSample (prompt_ids + all completion_ids)
2. `segmented_forward_detached()` processes each segment:
   - Forward with `past_key_values` (use_cache=True)
   - Between segments: drop prefix KV, `.detach()` remaining
   - Boundary token overlap (last token of segment N = first of N+1)
3. FSDP sync via dummy forwards for variable segment counts

### Gradient

$$\nabla_\theta L = A \sum_k G_\text{local}^{(k)}$$

Same structure as Algorithm 2 — no $G_\text{distal}$. But the forward pass uses rich KV representations rather than re-encoded text.

**What is gained over Algorithm 2**: Richer context — KV carries full-precision transformer features (hundreds of MB per boundary) vs text tokens (a few KB of integer token IDs).

**What is lost vs Algorithm 4**: No $G_\text{distal}$. Cannot learn to improve KV representations for downstream use.

---

## Algorithm 4: MKV-Full (Differentiable KV State)

### Inference
**IDENTICAL to Algorithm 3.** Same KV eviction, same window loop. Same generated trajectories.

### Training
Single forward pass over the **entire trajectory** with a custom **block sliding window attention mask**.

The mask ensures each token sees exactly the same context it had during inference, but without `.detach()` — gradients flow through retained KV entries between chunks.

### Block Sliding Window Mask

For assistant token $a_t$ at absolute position $p = P + t$:

**Window index**: $k = 1$ if $t < W$, else $k = 2 + \lfloor(t - W) / G\rfloor$

**Visible start** (assistant tokens): $v_s = (k-1) \cdot G$

**Mask**: Token at position $i$ can attend to position $j$ iff:
- $j \leq i$ (causal), AND
- $j < P$ (prompt — always visible), OR $j \geq P + v_s(i)$ (within assistant window)

**Vectorized construction** (FlexAttention `mask_mod`):
```python
def mask_mod(b, h, q_idx, kv_idx):
    causal = kv_idx <= q_idx
    t = q_idx - P  # assistant token index
    k = torch.where(t < W, torch.ones_like(t), 2 + (t - W) // G)
    vs = P + (k - 1) * G
    vs = torch.where(q_idx < P, torch.zeros_like(vs), vs)
    return causal & ((kv_idx < P) | (kv_idx >= vs))
```

This is compiled by `create_block_mask` and never materializes the full $S \times S$ matrix.

### Gradient

$$\nabla_\theta \log \pi_\text{MKV}(a_t | s_t) = G_\text{local}(t) + G_\text{distal}(t)$$

$G_\text{distal}(t)$ flows backward through retained KV entries:

$$G_\text{distal}(t) = \sum_l \sum_{j \in \text{retained}} \frac{\partial \log \pi_t}{\partial K_j^l} \frac{\partial K_j^l}{\partial \theta} + \frac{\partial \log \pi_t}{\partial V_j^l} \frac{\partial V_j^l}{\partial \theta}$$

This chain extends recursively through earlier chunks — equivalent to BPTT with $K = \infty$.

### Proof: MKV-Full = Blockwise BPTT (K = infinity)

**Claim**: A single forward pass with the block sliding window mask produces identical logits and identical gradients to block-by-block processing where KV state flows between blocks without detach.

**Step 1 (Forward equivalence)**: Under the mask, token $t$ in chunk $k$ attends to positions $[l(t), t]$. These positions' hidden states were computed by the same layers with the same parameters. Same inputs, same visible positions → same hidden states → same logits. By induction on layers.

**Step 2 (Gradient equivalence)**: Both define the same function $\theta \to \{\text{logits}_t\}$. Same computation DAG → same gradient. Block boundaries are an implementation detail; the mask approach is a single DAG, blockwise with $K=\infty$ is the same DAG.

**Step 3 (Why detach matters)**: Inserting `.detach()` severs edges from chunk $k-1$'s KV to $\theta$. Algorithm 3 = Algorithm 4 with all cross-chunk edges severed. Truncation depth $K$: detach every $K$ chunks. $K=1$ → Algorithm 3. $K=\infty$ → Algorithm 4.

---

## Gradient Comparison

| Algorithm | $G_\text{local}$ | $G_\text{distal}$ | State type |
|-----------|:-:|:-:|---|
| Full Context | Yes | Yes (all T positions) | Full KV (unrestricted) |
| Markovian Thinker | Yes | No | Text tokens (re-encoded) |
| MKV-Detached | Yes | No | KV tensors (detached) |
| MKV-Full | Yes | Yes (through retained KV per boundary) | KV tensors (differentiable) |

All 4 algorithms produce **unbiased** policy gradient estimators for their respective policies' GRPO objective. They differ in the policy (bounded vs full context), the state representation (text vs KV), and the gradient paths.

---

## Why the Policy Gradient Theorem Applies

The MDP state $s_t = (x, a_{<t})$ is independent of $\theta$. The KV cache is a deterministic function of $(s_t, \theta)$ — internal to $\pi_\theta$, like an RNN hidden state. All 4 algorithms define differentiable policies, so standard policy gradient theory applies. Each correctly optimizes its own objective (the policies differ, not the gradient estimator's validity).
