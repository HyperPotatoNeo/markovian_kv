# MKV-RL: Formal Method Descriptions

## MDP and Notation

**MDP.** A prompt x = (x_1, ..., x_n) is given. The agent generates a reasoning trajectory tau = (a_1, ..., a_T) autoregressively. The state at time t is s_t = (x, a_1, ..., a_{t-1}). The action a_t is a token from vocabulary V. A binary reward R(tau) in {0, 1} is given at the terminal state.

**Policy.** A transformer with parameters theta defines pi_theta(a_t | s_t). Internally the transformer maintains KV cache states, but these are deterministic functions of (x, a_{<t}, theta) and are internal to pi_theta — they are NOT part of the MDP state.

**GRPO objective.** Given G rollouts {tau^(i)} from prompt x under pi_{theta_old}, with advantages A^(i) = (R(tau^(i)) - mean_j R(tau^(j))) / (std_j R(tau^(j)) + eps), the GRPO loss is:

  L_GRPO(theta) = -(1/G) sum_i A^(i) sum_t min(rho_t A^(i), clip(rho_t, 1-eps, 1+eps) A^(i))
                  + beta * D_KL(pi_theta || pi_ref)

where rho_t = pi_theta(a_t | s_t) / pi_{theta_old}(a_t | s_t).

**Gradient structure.** For all four algorithms:

  grad_theta L = A * sum_t grad_theta log pi_theta(a_t | context_t)

The algorithms differ only in (a) what context_t contains, and (b) which gradient paths through theta are preserved or severed.

**Chunking.** All bounded-context algorithms divide tau into chunks of G tokens. A sliding window of C KV entries is maintained. At any time, the model sees C + G positions. After processing G new tokens, the oldest G entries are evicted and the newest C entries are retained.

---

## Algorithm 1: Full Context (Upper Bound)

### Policy
pi_FC(a_t | s_t) = softmax(f_theta(x, a_1, ..., a_{t-1}))_{a_t}

Standard causal attention over ALL previous tokens. No truncation.

### Attention Mask
Lower-triangular causal: M[i,j] = 0 if j <= i, -inf otherwise.

### Gradient
Full gradient: G_local + G_distal through all T positions. No truncation.

### Pseudocode
```
FULL_CONTEXT_TRAIN_STEP(theta, x, tau, A_hat):
    logits = transformer_forward(theta, tau, causal_mask)  # (T, V)
    log_probs = sum_t log_softmax(logits[t])[a_{t+1}]
    loss = -A_hat * log_probs  # + clipping, KL
    loss.backward()
    optimizer.step()
```

### Complexity
- Attention FLOPs: O(T^2 * d)
- KV cache: O(T * L * d)
- Activation memory: O(T^2 * L * H) without checkpointing

### Information Loss
None. This is the upper bound.

---

## Algorithm 2: Delethink (Markovian Thinker, arXiv 2510.06557)

### Policy
At chunk k, context is: last m tokens from previous chunk (re-encoded from text) + tokens generated so far in current chunk.

  pi_DT(a_t | s_t) = softmax(f_theta(text_carry, a_{kG+1}, ..., a_{t-1}))_{a_t}

Each chunk is a FRESH forward pass. KV cache wiped and rebuilt from text.

### Attention Mask
Standard causal within each chunk over m + G positions. Block-diagonal across chunks — NO attention between chunks.

### Gradient

  grad_theta L = A * sum_k G_local^(k)

No G_distal term. Each chunk's gradient is independent. The only cross-chunk learning signal comes from the shared parameters theta processing both retained text tokens and new tokens — but there is no gradient through the carried state.

### Pseudocode
```
DELETHINK_TRAIN_STEP(theta, x, tau, A_hat, m, G):
    for k = 0 to N-1:
        kv_cache = empty
        if k > 0:
            retained = tau[k*G - m : k*G]
            _ = transformer_forward(theta, retained, kv_cache)  # prefill
        for t in chunk k:
            logits_t = forward(theta, a_t, kv_cache)
            log_prob += log_softmax(logits_t)[a_t]
        chunk_loss = -A_hat * chunk_log_prob
        chunk_loss.backward()  # independent per chunk
    optimizer.step()
```

### Complexity
- Attention FLOPs per token: O((m + G) * d)
- KV cache: O((m + G) * L * d) per chunk (constant)
- Activation memory: O((m + G)^2 * L * H) per chunk (constant)

### Information Loss
- **Representational**: Text tokens carry m * log2(V) bits. KV representations carry orders of magnitude more (floating-point vectors with full transformer features).
- **Gradient**: No cross-chunk gradient. Cannot learn to improve the text summary for downstream chunks.

---

## Algorithm 3: MKV-Detached (KV State, No Cross-Chunk Gradients)

### Policy
At chunk k, context is: C KV entries (detached) from previous chunk + new tokens.

  pi_DET(a_t | s_t) = softmax(f_theta(sg[K^(k), V^(k)], a_{kG+1}, ..., a_{t-1}))_{a_t}

where sg[.] denotes stop-gradient (detach). The KV state provides context but no gradient flows through it.

### Attention Mask
Token i in chunk k attends to: C retained KV entries (columns 0..C-1) + causal within current chunk (columns C..C+i). Window of C + G positions.

### Gradient

  grad_theta L = A * sum_k G_local^(k)

SAME gradient structure as Delethink — no G_distal. But the forward pass is different: the model attends to rich KV representations rather than re-encoded text.

**What is gained over Delethink (at identical gradient cost):** Richer context — KV carries ~150MB of floating-point features per boundary vs ~2KB of text tokens.

**What is lost compared to MKV-Mask:** No G_distal. Cannot learn to improve the KV representations for downstream use.

### Pseudocode
```
MKV_DETACHED_TRAIN_STEP(theta, x, tau, A_hat, C, G):
    kv_state = None
    for k = 0 to N-1:
        kv_cache = empty
        if kv_state is not None:
            kv_cache.seed(detach(kv_state))
        for t in chunk k:
            logits_t = forward(theta, a_t, kv_cache)
            log_prob += log_softmax(logits_t)[a_t]
        chunk_loss = -A_hat * chunk_log_prob
        chunk_loss.backward()
        kv_state = extract_last_C(kv_cache)
    optimizer.step()
```

### Complexity
Same as Delethink: O((C + G) * d) per token, O((C + G)^2 * L * H) activation per chunk.

### Information Loss
- **Gradient loss** (same as Delethink): No cross-chunk gradient.
- **Representational loss** (much less): KV representations carry full-precision transformer features.

---

## Algorithm 4: MKV-Mask (Full Differentiable KV State)

### Policy
Single forward pass over entire trajectory with chunked sliding window mask:

  pi_MKV(a_t | s_t) = softmax(f_theta^mask(x, a_1, ..., a_{t-1}))_{a_t}

where f_theta^mask applies the chunked sliding window attention mask.

### Attention Mask

Token i in chunk k_i = floor(i / G) can attend to positions [l(i), i] where:

  l(i) = max(0, k_i * G - C)

The mask:

  M[i,j] = 0    if l(i) <= j <= i
          = -inf otherwise

This is a chunked sliding window: the window slides by G every G tokens. Each token sees at most C + G positions.

**Vectorized construction:**
```python
def build_mkv_mask(seq_len, C, G, device, dtype):
    min_val = torch.finfo(dtype).min
    rows = torch.arange(seq_len, device=device)
    cols = torch.arange(seq_len, device=device)
    k = torch.clamp(rows - C, min=0) // G
    window_start = k * G
    visible = (cols[None, :] >= window_start[:, None]) & (cols[None, :] <= rows[:, None])
    mask = torch.where(visible, torch.tensor(0.0, dtype=dtype, device=device),
                       torch.tensor(min_val, dtype=dtype, device=device))
    return mask[None, None, :, :]  # (1, 1, S, S)
```

### Gradient

Since this is a single forward pass with no detach operations:

  grad_theta log pi_MKV(a_t | s_t) = G_local(t) + G_distal(t)

**G_local(t):** Gradient through the direct computation at position t (within its chunk).

**G_distal(t):** Gradient flowing backward through the KV representations:

  G_distal(t) = sum_l sum_{j in retained} (d log pi_t / d K_j^l)(dK_j^l / d theta)
              + (d log pi_t / d V_j^l)(dV_j^l / d theta)

This chain extends recursively through earlier chunks: the gradient from chunk k flows through the C retained KV entries to chunk k-1, then through its retained KV entries to k-2, etc. This is equivalent to BPTT through the KV state with K = infinity.

### Which Algorithms Have Which Gradient Terms

| Algorithm      | G_local | G_distal |
|---------------|:-------:|:--------:|
| Full Context   | Yes     | Yes (all T positions) |
| Delethink      | Yes     | No       |
| MKV-Detached   | Yes     | No       |
| MKV-Mask       | Yes     | Yes (through C retained KV entries per boundary) |

### Pseudocode
```
MKV_MASK_TRAIN_STEP(theta, x, tau, A_hat, C, G):
    mask = build_mkv_mask(len(tau), C, G, device, dtype)
    logits = transformer_forward_with_mask(theta, tau, mask)
    log_probs = sum_t log_softmax(logits[t])[a_{t+1}]
    loss = -A_hat * log_probs  # + clipping, KL
    loss.backward()  # gradients flow through ALL positions
    optimizer.step()
```

### Complexity
- Attention FLOPs: O(T * (C + G) * d) — same as Algorithms 2-3
- Activation memory: O(T * (C + G) * L * H) for full graph, or O((C+G)^2 * H) per layer with checkpointing
- Backward FLOPs: ~5x forward (block + layer checkpointing recomputation)

### Information Loss
- **Attention-pattern loss** (same as 2-3): Each token sees C + G positions, not all T.
- **Gradient loss**: NONE within the window. Full G_distal term preserved.

---

## Proof: MKV-Mask = Blockwise BPTT with K = infinity

**Claim.** A single forward pass with the MKV mask produces identical logits and identical gradients to block-by-block processing where KV state flows between blocks without detach.

**Proof sketch.**

**Step 1 (Forward equivalence).** Token t in chunk k attends to positions [l(t), t]. Under the mask, these positions' hidden states were computed by the same transformer layers with the same parameters. Under blockwise processing, the KV entries at those same positions were computed by the same layers during their respective blocks. The causal context for each position is identical in both cases. By induction on layers: same input, same parameters, same visible positions → same hidden states → same logits.

**Step 2 (Gradient equivalence).** Both procedures define the same function theta → {logits_t}. The mask approach is a single computation DAG. The blockwise approach with K=infinity is the SAME DAG — block boundaries are an implementation detail. The .clone() used in KV extraction creates CloneBackward nodes that preserve gradient flow. torch.utils.checkpoint replaces activations with recomputation but does not change the mathematical gradient. Same DAG → same gradient.

**Step 3 (Why detach matters).** Inserting detach() at block boundaries severs edges in the DAG: the edges from chunk k-1's KV entries back to theta. This removes G_distal. Algorithm 3 (MKV-Detached) = MKV-Mask with all cross-chunk edges severed. Algorithm 4 (MKV-Mask) preserves them.

**Corollary (Truncated BPTT).** With truncation depth K, detach every K chunks. Gradient from chunk k flows back at most K-1 boundaries. K=1 gives Algorithm 3. K=infinity gives Algorithm 4.

---

## Why the Policy Gradient Theorem Applies

The MDP state is s_t = (x, a_{<t}) — the full token history. This does NOT depend on theta. The KV cache is a deterministic function of (s_t, theta) — it is internal to pi_theta, like an RNN's hidden state.

The policy gradient theorem requires: pi_theta(a_t | s_t) is differentiable in theta for fixed s_t. This holds for all four algorithms — they are all compositions of smooth operations (embeddings, linear projections, softmax, layer norm, attention).

All four algorithms produce UNBIASED policy gradient estimators for their respective policy's GRPO objective. They differ in:
1. **What context_t contains** (full history vs bounded window vs text carry)
2. **Which gradient paths exist** (G_local only vs G_local + G_distal)
3. **Gradient variance** (more paths → lower variance, per SVG/SHAC theory)

The gradient is never biased. The policy is different (bounded context vs full), so the objective function is different, but each algorithm correctly optimizes its own objective.
