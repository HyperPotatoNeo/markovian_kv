# MKV-RL: Differentiable KV State for RL Reasoning

## Project Overview

This project compares 4 RL training algorithms for long-context math reasoning, testing whether differentiable KV state provides better RL gradients than text-based state carry (Delethink).

## Key Documents

- `docs/methods.md` — Formal description of all 4 algorithms with MDP, gradients, proofs
- `docs/experiment_plan.md` — Detailed experiment plan with hyperparameters, compute budget, timeline
- `docs/references.md` — Vetted paper references with credibility assessment

## The 4 Algorithms

1. **Full Context** — standard causal attention, upper bound
2. **Delethink** — text state carry, independent chunks, REINFORCE only (arxiv 2510.06557)
3. **MKV-Detached** — KV state carry, detached at boundaries, no cross-chunk gradients
4. **MKV-Mask** — KV state carry, full BPTT via chunked sliding window attention mask

## Core Claim

MKV-Mask's attention mask produces gradients equivalent to full BPTT through KV state (K=infinity). This provides richer gradient signal than Delethink's REINFORCE-only approach, analogous to how analytical gradients through differentiable simulators outperform REINFORCE in continuous control (SHAC: 17x speedup, SVG: spectrum between BPTT and REINFORCE).

## Implementation Notes

- Base model: Qwen3-4B-Instruct-2507
- RL algorithm: GRPO
- Task: GSM8K math reasoning
- Hardware: NERSC Perlmutter, 6 nodes x 4 A100-80GB
- The MKV-Mask is ~40 lines of mask construction code. No blockwise loops needed.
