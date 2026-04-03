# Gradient Correctness: Why REINFORCE Is Unbiased Despite Non-Differentiable Sampling

## The Concern

Tokens a_1, ..., a_T are SAMPLED (discrete, non-differentiable). The KV representations depend on these tokens. When we backprop through KV representations to compute ∇_θ log π_θ(a_t | s_t), are we illegally differentiating through the sampling?

## The Answer: No

REINFORCE works in two stages:

1. **Rollout** (non-differentiable): Sample tokens a_1, ..., a_T from π_θ
2. **Training** (fully differentiable): Compute R(τ) × ∇_θ log π_θ(τ) for the FIXED trajectory

During training, each token a_j is a **constant integer** — an index into the embedding table. We differentiate through `W_embed[a_j, :]` as a function of W_embed (differentiable), NOT as a function of a_j (non-differentiable). The token selects which row participates; the gradient updates that row.

This is identical to supervised training (SFT), where input tokens are also "sampled" (from a dataset) and we differentiate through their embeddings without issue.

## Formal Proof

**Claim.** For trajectory τ sampled from π_θ, the estimator ĝ = R(τ) Σ_t ∇_θ log π_θ(a_t | a_{<t}) is unbiased: E[ĝ] = ∇_θ J(θ).

**Proof.**

Step 1: p(τ; θ) = Π_t π_θ(a_t | a_{<t}) — autoregressive factorization.

Step 2: J(θ) = Σ_τ p(τ; θ) R(τ). Each p(τ; θ) is a product of softmax outputs, hence C∞ in θ.

Step 3: ∇_θ J = Σ_τ R(τ) ∇_θ p(τ; θ) = Σ_τ R(τ) p(τ; θ) ∇_θ log p(τ; θ) = E[R(τ) ∇_θ log p(τ; θ)].

Step 4: ∇_θ log p(τ; θ) = Σ_t ∇_θ log π_θ(a_t | a_{<t}) — chain rule on the product.

Step 5: ∇_θ log π_θ(a_t | a_{<t}) is the gradient of log softmax(f_θ(a_{<t}))_{a_t} where f_θ is the transformer forward pass. For fixed token IDs a_{<t}, this is a C∞ function of θ (compositions of linear projections, softmax, layer norm). The KV representations of past tokens are intermediate variables — the gradient flows through them by the chain rule. QED.

## The Key Distinction

- **Interpretation A (correct):** ∇_θ log π is the TOTAL derivative, including how θ affects past KV representations (G_local + G_distal). This is what backprop computes.
- **Interpretation B (truncated):** ∇_θ log π treating past KV as constants (G_local only). This is what MKV-Detached computes. It is a PARTIAL derivative — missing terms.

Interpretation A is the mathematically correct gradient. It equals ∇_θ log π_θ(a_t | s_t) by definition of the total derivative. Interpretation B is a biased approximation (truncated BPTT).

## Mask Invariance

Any valid causal mask M defines a policy π_θ^M where attention weights are masked. The function θ → π_θ^M(a_t | a_{<t}) is still C∞ (softmax with masked positions set to -inf is still smooth in θ). The REINFORCE estimator is unbiased for ANY mask — full causal, sliding window, block-sparse, or the MKV chunked sliding window.

Changing the mask changes WHICH policy we optimize, not WHETHER the gradient is correct.

## Verified Against Practice

All 4 major RL libraries (TRL/GRPOTrainer, OpenRLHF, veRL, DeepSpeed-Chat) compute the policy gradient by:
1. Single forward pass with teacher forcing on the fixed trajectory
2. Full backpropagation — no `.detach()` on past token representations
3. The cross-position gradient flow (G_distal) is automatically included

MKV-Mask does exactly the same thing, with a different mask shape. Standard practice.

## What MKV-Detached Changes

MKV-Detached calls `.detach()` on KV state at chunk boundaries, severing G_distal. This produces:
- A biased estimate of the true ∇_θ log π (missing cross-chunk terms)
- An unbiased estimate of the gradient of a DIFFERENT objective (the truncated one)
- Analogous to truncated BPTT in RNNs: standard practice, well-understood bias-variance tradeoff

## Comparison to Straight-Through Estimator

The straight-through estimator (used in discrete VAEs) pretends discrete samples are continuous and backprops through them. This IS biased. REINFORCE does NOT do this — it never differentiates through the sampling operation. The tokens are fixed during training, and the gradient of log π w.r.t. θ is computed exactly.
