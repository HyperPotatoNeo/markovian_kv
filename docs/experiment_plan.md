# MKV-RL Experiment Plan

## Research Question

**Do cross-chunk gradients through KV state help RL training?**

Key comparison: **MKV-Full vs MKV-Detached** — same KV state, same window, different gradient flow. If MKV-Full wins, analytical gradients through KV state provide value beyond REINFORCE.

---

## Task and Model

**Task**: rg-mix-env — weighted mix of 5 reasoning_gym tasks:
| Task | pass@1 (Qwen3-4B) | Weight (1/pass@1) |
|------|:---:|:---:|
| arc_1d | 0.40 | 2.5 |
| sokoban_hard | 0.31 | 3.2 |
| countdown_7 | 0.30 | 3.3 |
| zebra_puzzles_7 | 0.25 | 4.0 |
| cryptarithm | 0.19 | 5.3 |

Harder tasks get more training samples (inverse pass@1 weighting).

**Model**: Qwen3-4B-Instruct-2507
- 36 layers, hidden_size=2560, GQA (32 Q heads, 8 KV heads), head_dim=128
- 4B parameters, bf16

**Why these tasks**: Multi-step reasoning requiring 200-2000+ tokens of chain-of-thought. With window=4096 and stride=512, problems naturally span multiple windows, forcing state carry.

---

## Algorithm Configurations

| Parameter | Full Context | Markov Thinker | MKV-Detached | MKV-Full |
|-----------|:---:|:---:|:---:|:---:|
| Window (total) | N/A (16k) | 4096 | 4096 | 4096 |
| Stride (G) | N/A | 512 | 512 | 512 |
| Max total tokens | 16384 | 16384 | 16384 | 16384 |
| KV reuse | Full | None (re-encode) | Yes (evict prefix) | Yes (evict prefix) |
| Cross-chunk grad | Full | None | None (detach) | Full BPTT |
| State type | Full KV | Token IDs | KV (detached) | KV (differentiable) |
| Training strategy | interleaved | branching | interleaved | interleaved |
| Trainer forward | single pass, 16k | per-window, 4096 | segmented + detach | single pass, 16k |
| Attention (trainer) | flash_attn_varlen | flash_attn_varlen | flash_attn_varlen | flex_attention |

---

## GRPO Hyperparameters

Use **prime-rl defaults** for all loss parameters across all 4 methods.

| Parameter | Value | Source |
|-----------|-------|--------|
| Group size (rollouts_per_example) | 8 | Config |
| Learning rate | 1e-6 | Config |
| Batch size (total sequences/step) | 128 | Config |
| Loss params (kl_tau, adv_tau, etc.) | prime-rl defaults | NOT overridden |
| Gradient clipping (max_norm) | 1.0 | Config |
| LR scheduler | linear warmup | warmup_steps=20 |
| Sampling temperature | 0.7 | For rollouts |
| Eval temperature | 0.0 | Greedy |
| Max steps | 500 | Config |
| Eval interval | 50 steps | Config |
| Checkpoint interval | 50 steps | Config |

---

## Controlled Variables

**Identical across all 4 methods:**
- Base model, training data, data ordering
- GRPO group size, learning rate, all loss parameters
- Max total generation tokens (16k), evaluation protocol, random seeds
- Hardware (A100-80GB), precision (bf16)

**What varies (ONLY these):**
- Attention pattern (full causal vs per-chunk vs sliding window mask)
- State representation (full KV vs text tokens vs evicted KV)
- Cross-chunk gradient flow (full vs none)
- Training strategy (interleaved vs branching)

---

## Compute Budget

### Per-Run Setup
- 2 nodes × 4 A100-80GB = 8 GPUs per run
- Node 0: 4 GPUs for vLLM inference (DP=4)
- Node 1: 4 GPUs for FSDP trainer

### Estimated Costs
| Algorithm | Time/step (est.) | Total (500 steps) |
|-----------|:---:|:---:|
| Full Context | ~90s | ~12.5 hrs |
| Markov Thinker | ~60s | ~8.3 hrs |
| MKV-Detached | ~65s | ~9 hrs |
| MKV-Full | ~80s | ~11 hrs |

### Total Budget
| Component | GPU-hours |
|-----------|:---:|
| 4 methods × 3 seeds × ~10 hrs × 8 GPUs | 960 |
| BPTT depth ablation (4 runs) | 40 |
| Window size ablation (3 runs) | 30 |
| Evaluation overhead | 55 |
| **Total** | **~1100** |

With 6 nodes available: ~40 hours wall clock (3 runs in parallel).

---

## Metrics

### Primary
1. **rg-mix-env eval accuracy (%)** at steps 0, 50, 100, ..., 500. Mean ± std across 3 seeds.

### Secondary
2. Training reward curve (learning speed)
3. Gradient variance (empirical, across GRPO groups for same prompts)
4. Per-task accuracy breakdown (which tasks benefit most from state carry)
5. GPU-hours to X% accuracy (compute efficiency)
6. KL divergence from reference (reward hacking detection)
7. Generation length distribution (length exploitation detection)

---

## Ablations

### BPTT Depth Sweep (MKV architecture, seed=42)
| K | Description |
|:---:|---|
| 1 | = MKV-Detached (no cross-chunk gradient) |
| 2 | Gradient flows across 2 chunks |
| 4 | Gradient flows across 4 chunks |
| ∞ | = MKV-Full (full BPTT) |

**Purpose**: Find minimum K needed. If K=2 ≈ K=∞, most benefit is cheap.

### Window Size Sweep (seed=42, stride G=512 fixed)
| Window | Compaction events | Chunks |
|:---:|:---:|:---:|
| 2048 | 28 | 29 |
| 4096 | 24 | 25 |
| 8192 | 16 | 17 |

Formula: compaction_events = ceil((16384 - window_size) / stride)

**Prediction**: MKV-Full advantage grows as window shrinks (more chunks = more gradient flow opportunities).

---

## Expected Outcomes

### Hypothesis
MKV-Full > MKV-Detached > Markov Thinker

### Outcome Matrix
| Outcome | Full vs Detached | Detached vs Thinker | Interpretation |
|---------|:---:|:---:|---|
| **Confirms** | >3pp | >3pp | Cross-chunk gradients + KV state both help |
| **Gradient only** | >3pp | ~0pp | Gradients help, but KV vs text doesn't matter without them |
| **State only** | ~0pp | >3pp | KV state better, but BPTT doesn't add value |
| **Refutes** | ~0pp | ~0pp | Neither matters — REINFORCE suffices |
| **Surprising** | <0pp | N/A | Cross-chunk gradients hurt (variance?) |

---

## Sanity Checks Before Launch

1. Base model produces >15% accuracy on rg-mix eval (verify baseline)
2. GRPO loss is non-zero for all 4 methods
3. MKV-Full vs MKV-Detached gradients DIFFER (G_distal is flowing)
4. Peak GPU memory < 70GB for all methods
5. Reward function correctly extracts answers (test on 20 known problems)
6. Reproducibility: same seed → identical loss trajectory across 2 runs

## Risk Mitigation

| Risk | Mitigation |
|------|-----------|
| RL instability | Conservative lr=1e-6, monitor divergence |
| Full Context OOM at 16k | Reduce batch, increase grad accum |
| Markov Thinker answer split across windows | Rubric scores full concatenated text |
| MKV-Full memory | FlexAttention (no S×S mask) + AC |
| rg-mix too easy/hard | Adjust task mix or switch tasks |
