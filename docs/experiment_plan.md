# MKV-RL Experiment Plan

## Executive Summary

Compare 4 RL training algorithms on GSM8K math reasoning to answer:
**Do cross-chunk gradients through KV state help RL training?**

Key comparison: **MKV-Mask vs MKV-Detached** — same KV state, same window, different gradient flow. If MKV-Mask wins, analytical gradients through KV state provide value beyond REINFORCE.

---

## 1. Task and Model

**Task:** GSM8K (Grade School Math, 8.5K problems)
- Training: 7,473 problems
- Evaluation: 1,319 problems (full test set)
- Reward: binary exact match on \boxed{} answer
- Reasoning length: typically 200-800 tokens of chain-of-thought

**Model:** Qwen3-4B-Instruct-2507
- Start from SFT checkpoint (Phase 2d, step 3000)
- All 4 algorithms start from identical weights
- 4B is large enough for reasoning, small enough for RL (fits 4 A100s)

**Why GSM8K:** Delethink uses it as primary benchmark. Problems are 2-4 chunks at C=1024, forcing state carry. Binary reward is clean signal for comparing gradient methods.

---

## 2. Algorithm Configurations

| Parameter | Full Context | Delethink | MKV-Detached | MKV-Mask |
|-----------|:---:|:---:|:---:|:---:|
| Context | Full causal | Per-chunk (m+G) | Window (C+G) | Window (C+G) |
| C (window) | N/A | N/A | 1024 | 1024 |
| G (chunk/growth) | N/A | 256 (summary) | 512 | 512 |
| m (text carry) | N/A | 512 | N/A | N/A |
| P (compaction) | N/A | N/A | 128 | 128 |
| Cross-chunk grad | Full | None | None | Full BPTT |
| State type | Full KV | Text | KV (detached) | KV (differentiable) |
| max_gen_tokens | 4096 | 4096 | 4096 | 4096 |

---

## 3. RL Hyperparameters (GRPO, Same for All)

| Parameter | Value | Notes |
|-----------|-------|-------|
| Group size | 8 | 8 completions per prompt |
| Learning rate | 1e-6 | Conservative (10x below SFT) |
| KL coefficient | 0.01 | Soft penalty to SFT reference |
| Batch size (prompts) | 16 | × 8 completions = 128 sequences/step |
| Gradient accumulation | 4 | Effective 64 prompts per gradient step |
| Max steps | 500 | ~4 epochs over GSM8K train |
| Eval every | 50 steps | 10 evaluation checkpoints |
| Warmup | 20 steps | Linear LR warmup |
| Entropy bonus | 0.01 | Prevent premature collapse |
| Clip epsilon | 0.2 | Standard PPO/GRPO |
| Sampling temp | 0.7 | For rollouts |
| Eval temp | 0.0 | Greedy decoding |
| Seeds | 42, 137, 999 | 3 seeds for confidence intervals |

---

## 4. Controlled Variables

**Identical across all 4 algorithms:**
- Base model, SFT checkpoint, training data, data ordering
- GRPO group size, learning rate, KL reference, clip range
- Max generation tokens, evaluation protocol, random seeds
- Hardware (A100-80GB), precision (bf16)

**What varies (ONLY these):**
- Attention pattern (full causal vs per-chunk vs sliding window)
- State representation (full KV vs text vs compacted KV)
- Cross-chunk gradient flow (full vs none)

---

## 5. Metrics

### Primary
1. **GSM8K test accuracy (%)** — at steps 0, 50, 100, ..., 500. Mean +/- std across 3 seeds.

### Secondary
2. **Training reward curve** — mean reward per step (learning speed)
3. **Gradient variance** — empirical variance of policy gradient across different GRPO groups for same prompts. MKV-Mask should have lower variance.
4. **Cross-chunk accuracy** — accuracy on problems requiring >1 chunk. Isolates state carry quality.
5. **GPU-hours to X%** — compute efficiency comparison
6. **KL divergence** — drift from SFT reference (reward hacking detection)
7. **Generation length** — detect length exploitation

---

## 6. Ablations

### 6.1 BPTT Depth Sweep (on MKV architecture, seed=42)
| K | Description |
|---|-------------|
| 1 | = MKV-Detached (no cross-chunk gradient) |
| 2 | Gradient flows across 2 chunks |
| 4 | Gradient flows across 4 chunks |
| inf | = MKV-Mask (full BPTT) |

**Purpose:** Find the minimum K needed. If K=2 matches K=inf, we get most of the benefit cheaply.

### 6.2 Window Size Sweep (seed=42)
| C | Blocks for 4096 tokens | State carry events |
|---|---|---|
| 512 | 8 | 7 |
| 1024 | 4 | 3 |
| 2048 | 2 | 1 |

**Prediction:** MKV-Mask advantage grows as C shrinks (more chunks = more gradient flow opportunities).

---

## 7. Compute Budget

### Per-Run Estimates
| Algorithm | GPUs | Time/step | Total (500 steps) |
|-----------|------|-----------|-------------------|
| Full Context | 4 | ~90s | ~12.5 hrs |
| Delethink | 4 | ~60s | ~8.3 hrs |
| MKV-Detached | 4 | ~60s | ~8.3 hrs |
| MKV-Mask | 4 | ~75s | ~10.4 hrs |

### Total
| Component | GPU-hours |
|-----------|----------|
| 4 algorithms × 3 seeds × ~10 hrs | 480 |
| BPTT depth ablation (4 runs) | 40 |
| Window size ablation (3 runs) | 30 |
| Evaluation overhead | 55 |
| **Total** | **~605 GPU-hours** |

On 6 nodes × 4 A100s = 24 GPUs: ~40 hours wall clock.

---

## 8. Expected Outcomes

### Hypothesis
MKV-Mask > MKV-Detached > Delethink

### Outcome Matrix
| Outcome | Mask vs Detached | Detached vs Delethink | Interpretation |
|---------|:---:|:---:|---|
| **Confirms** | >3pp | >3pp | Cross-chunk gradients + KV state both help |
| **Gradient only** | >3pp | ~0pp | Gradients help, but KV vs text doesn't matter without them |
| **State only** | ~0pp | >3pp | KV state better, but BPTT doesn't add value for RL |
| **Refutes** | ~0pp | ~0pp | Neither matters — REINFORCE suffices |
| **Surprising** | <0pp (Mask loses) | N/A | Cross-chunk gradients hurt (variance too high?) |

Thresholds: ~0pp = within 2pp (noise for N=1319, 3 seeds). >3pp = statistically significant.

---

## 9. What Needs to Be Built

### Already Exists (from Phase 2)
- Blockwise forward + full BPTT (`src/blockwise.py`, `src/blockwise_full_bptt.py`)
- Attention masks with learnable bias (`src/attention.py`)
- KV manager (`src/kv_manager.py`)
- Inference engine (`src/inference/engine.py`)
- GSM8K evaluation (`eval/gsm8k_generic.py`)
- DDP + Muon/AdamW training (`src/train.py`)

### Must Be Built
| Component | Description | Effort |
|-----------|-------------|--------|
| GRPO rollout loop | Sample G completions, compute rewards/advantages | 2-3 days |
| GRPO loss function | Advantage-weighted log-prob + KL + clipping | 1-2 days |
| Blockwise GRPO integration | Wire GRPO into blockwise_train_step + full_bptt | 2-3 days |
| Delethink implementation | Text state generation + chunked processing | 2-3 days |
| MKV-Mask builder | build_mkv_mask() ~40 lines | 1 day |
| Training orchestration | Multi-seed launch, checkpointing, eval scheduling | 1-2 days |
| Analysis scripts | Gradient variance, learning curves, comparison plots | 1-2 days |

---

## 10. Timeline

### Week 1: Infrastructure
- Day 1-2: GRPO core (advantages, loss)
- Day 3-4: Blockwise GRPO integration (wire into existing blockwise code)
- Day 5: Delethink + MKV-Mask implementations

### Week 2: Validation + First Runs
- Day 6: Full integration test (20 steps, all 4 algorithms)
- Day 7: Launch seed=42 runs (all 4)
- Day 8-9: Runs complete, first analysis
- Day 10: Launch seeds 137, 999

### Week 3: Ablations + Analysis
- Day 11-12: BPTT depth + window size ablations
- Day 13-14: Gradient variance analysis, cross-chunk breakdown
- Day 15: Compile results, draft conclusions

---

## 11. Sanity Checks Before Launch

1. SFT checkpoint produces >20% GSM8K accuracy (verify baseline)
2. GRPO gradient is non-zero on compaction params (for MKV conditions)
3. MKV-Mask vs MKV-Detached gradients DIFFER (BPTT is actually flowing)
4. Peak GPU memory < 70GB for all algorithms
5. Reward function correctly extracts \boxed{} answers (test 20 known problems)
6. Reproducibility: same seed → identical loss trajectory across 2 runs

---

## 12. Risk Mitigation

| Risk | Mitigation |
|------|-----------|
| RL instability | Conservative lr=1e-6, KL penalty, entropy bonus, monitor divergence |
| Full Context OOM | Reduce group size to 4 or increase gradient accumulation |
| Delethink summary quality | Structured format, ablate summary budget (G=128, 256, 512) |
| GSM8K too easy | Switch to MATH-500 if all converge >80% quickly |
| MKV-Mask memory | Block + per-layer checkpointing already implemented |
