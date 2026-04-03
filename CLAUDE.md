# MKV-RL: Differentiable KV State for RL Reasoning

## Project Overview

Fork of prime-rl comparing 4 RL training algorithms for long-context reasoning. Tests whether differentiable KV state (cross-chunk BPTT) provides better RL gradients than text-based state carry or detached KV.

## Key Documents

- `docs/methods.md` — Formal description of all 4 algorithms with gradients, proofs
- `docs/experiment_plan.md` — Experiment plan, metrics, ablations
- `docs/implementation.md` — Per-method implementation details, file index, data flow
- `PLAN.md` — Implementation roadmap (phased)

## The 4 Methods

1. **Full Context** — standard causal attention over 16k tokens, upper bound
2. **Markovian Thinker** — token-space sliding window (4096 total, stride 512), text-only state, branching training
3. **MKV-Detached** — KV eviction during inference, segmented_forward_detached with .detach() in trainer
4. **MKV-Full** — same inference as MKV-Detached, FlexAttention block mask for single-pass training with cross-chunk gradients

## Implementation

- Base model: Qwen3-4B-Instruct-2507 (Llama arch in prime-rl)
- RL: GRPO with prime-rl defaults (don't override loss params)
- Task: rg-mix-env (5 reasoning_gym tasks, inverse pass@1 weighting)
- Hardware: NERSC Perlmutter, 2 nodes per run (4 GPU inference + 4 GPU trainer)
- Window: 4096 total tokens, stride 512, max 16k total generation
- MKV-Full mask: ~60 lines of FlexAttention mask_mod code
- KV eviction: ~20 lines of torch.copy_ (~0.1ms per event)

## Code Layout (after prime-rl fork)

```
experiments/mkv_rl/
  sliding_window_env.py    # M2: token-space sliding window env
  mkv_env.py               # M3/M4: env routing to /window_generate
  full_context.toml        # M1 config
  markov_thinker.toml      # M2 config
  mkv_detached.toml        # M3 config
  mkv_full.toml            # M4 config
  launch.sh                # Shared SLURM launcher

src/prime_rl/inference/mkv/
  worker.py                # WindowGenerateWorker (KV eviction)
  routes.py                # /window_generate with auto-batching

src/prime_rl/trainer/rl/
  window_forward.py        # segmented_forward_detached() for M3
  mkv_mask.py              # Block sliding window mask for M4
```
