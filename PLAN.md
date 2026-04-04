# MKV-RL Implementation Roadmap

## Shared GRPO Hyperparameters (all methods)
- batch_size = 256, rollouts_per_example = 4
- lr = 2e-6, weight_decay = 0.01, max_norm = 1.0
- temperature = 1.0, max_tokens = 16384
- Full FT (no LoRA), impl = "hf", ac.freq = 1

## Phase 0: Docs ✓
Populated repo with accurate docs (methods.md, experiment_plan.md, implementation.md).

## Phase 1: Setup + Full Context ✓
1. Forked prime-rl into mkv-rl
2. Created Full Context config + 2-node launch infra (1.5 inference + 0.5 trainer)
3. Validated: 5-step test run (loss non-zero, grads flowing, peak mem 24.8 GiB)
4. Production run: job 50959991, 600 steps, nid[008205,008268]
   - Step 0: reward 0.5731, 4064.8 tok/s, 256 rollouts → 256 examples
5. Bug fixed: inference max_model_len must be > max_tokens + prompt_len (set to 32768)

## Phase 2: Markovian Thinker ✓
6. ✓ Implemented `SlidingWindowEnv` in `experiments/mkv_rl/markov_thinker/sliding_window_env.py`
   - Token-space sliding window, no text decode/re-encode
   - Window 0: /v1/chat/completions (text messages)
   - Windows 1+: /v1/chat/completions/tokens (pre-tokenized)
   - Operates on token ID lists: original_prompt_ids + retained_completion_ids
7. ✓ Training strategy: branching (each window = separate TrainingSample)
   - No overcounting: retained tokens are in prompt_ids (loss_mask=False)
   - Only new tokens per window are in completion_ids (loss_mask=True)
8. ✓ Config: experiments/mkv_rl/markov_thinker/rl.toml
   - seq_len=4096, trajectory_strategy="branching"
   - PYTHONPATH updated in node2_rl.sh to include markov_thinker/
9. ✓ Production run: job 50965924, 600 steps, nid[008297,008304]
   - Step 0: reward 0.5207, 1503.2 tok/s, 256 rollouts → 2810 examples (~11 windows/rollout)
   - Token endpoint confirmed: ~16:1 ratio of /tokens to /chat calls

## Phase 3: MKV-Detached Inference ✓
11. ✓ Copied helpers from compaction-rl (_run_prefill, _sample_token, _extract_kv, _DecodeContext)
12. ✓ Implemented `WindowGenerateWorker` (552 lines) in `src/prime_rl/inference/mkv/worker.py`
    - Per-sequence generation with KV eviction at window_size boundary
    - `_evict_kv`: extract KV from paged blocks, drop oldest stride assistant tokens, scatter back
    - Position tracking: position_offset accumulates for correct RoPE after eviction
    - Edge cases: prompt >= window, stride > asst_len, first-token EOS, post-eviction EOS
13. ✓ Implemented `/window_generate` route + auto-batching (126 lines) in `src/prime_rl/inference/mkv/routes.py`
    - `_RequestBatcher`: deadline-based accumulation, collective_rpc dispatch
14. ✓ Implemented `MkvEnv` (199 lines) in `experiments/mkv_rl/mkv_detached/mkv_env.py`
    - Subclasses SingleTurnEnv, wraps RGMixEnv, calls /window_generate via httpx
    - Stores segment_boundaries in trajectory step extras
15. ✓ Added segment_boundaries to data flow (types.py, trajectories.py, batch.py)
    - Prevent packing of segmented samples
    - Deduplicate boundaries after truncation
    - Registered WindowGenerateWorker in server.py (enable_mkv=true)
16. ✓ Created inference_mkv.toml, inference_mkv_dp2.toml, mkv_detached/rl.toml
17. ✓ Launch scripts auto-detect MKV config (launch.sh, node1_inference.sh, node2_rl.sh)

## Phase 4: MKV-Detached Training ← NEXT
18. Implement `segmented_forward_detached()` (~200 lines)
19. Add config, train.py dispatch
20. Test logprob correctness
21. Validate 5-step run, launch seed=42

## Phase 5: MKV-Full Training
20. Implement `FlexAttentionMKV` + thread-local mask (~80 lines)
21. Implement `build_mkv_block_mask()` (~60 lines)
22. Add config, train.py dispatch, packing bypass
23. **Critical: verify G_distal != 0**
24. Validate 5-step run, launch seed=42

## Phase 6: Multi-seed + Ablations
25. Seeds 137, 999 for all 4 methods
26. BPTT depth ablation (K=1,2,4,inf)
27. Window size ablation (2048, 4096, 8192)
28. Analysis scripts

## File Layout
```
experiments/mkv_rl/
  inference.toml              # M1/M2: DP=4, standard FileSystemWeightUpdateWorker
  inference_dp2.toml          # M1/M2: DP=2 for co-located inference on trainer node
  inference_mkv.toml          # M3/M4: DP=4, WindowGenerateWorker (enable_mkv=true)
  inference_mkv_dp2.toml      # M3/M4: DP=2, WindowGenerateWorker (co-located)
  launch.sh                   # Shared: 2-node sbatch launcher (auto-detects MKV)
  node1_inference.sh          # Shared: inference node script (accepts toml arg)
  node2_rl.sh                 # Shared: co-located inference + trainer (auto-detects MKV)
  full_context/rl.toml        # M1 config
  markov_thinker/
    sliding_window_env.py     # M2: SlidingWindowEnv (token-space windows)
    rl.toml                   # M2 config (seq_len=4096, branching)
  mkv_detached/
    mkv_env.py                # M3/M4: MkvEnv (routes to /window_generate)
    rl.toml                   # M3 config (seq_len=16384, interleaved)
  mkv_full/                   # M4 config (Phase 5)
src/prime_rl/inference/mkv/
  __init__.py
  worker.py                   # WindowGenerateWorker (KV eviction, 552 lines)
  routes.py                   # /window_generate endpoint + auto-batching (126 lines)
```
