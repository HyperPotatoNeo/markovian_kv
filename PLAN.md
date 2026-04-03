# MKV-RL Implementation Roadmap

## Phase 0: Docs (this phase) ✓
Populate repo with accurate docs replacing outdated plans.

## Phase 1: Setup + Full Context
1. Fork prime-rl into mkv-rl
2. Pre-generate rg-mix dataset
3. Create Full Context config + launch script
4. Validate: 5-step test run
5. Launch seed=42

## Phase 2: Markovian Thinker
6. Implement `SlidingWindowEnv` (token-space, ~180 lines)
7. Unit + integration tests
8. Create config, validate 5-step run
9. Launch seed=42

## Phase 3: MKV-Detached Inference
10. Copy helpers from compaction-rl
11. Implement `WindowGenerateWorker` (~200 lines)
12. Implement `/window_generate` route + auto-batching
13. Implement `MkvEnv` (~120 lines)
14. Test KV eviction correctness

## Phase 4: MKV-Detached Training
15. Implement `segmented_forward_detached()` (~200 lines)
16. Add config, train.py dispatch
17. Test logprob correctness
18. Validate 5-step run, launch seed=42

## Phase 5: MKV-Full Training
19. Implement `FlexAttentionMKV` + thread-local mask (~80 lines)
20. Implement `build_mkv_block_mask()` (~60 lines)
21. Add config, train.py dispatch, packing bypass
22. **Critical: verify G_distal != 0**
23. Validate 5-step run, launch seed=42

## Phase 6: Multi-seed + Ablations
24. Seeds 137, 999 for all 4 methods
25. BPTT depth ablation (K=1,2,4,∞)
26. Window size ablation (2048, 4096, 8192)
27. Analysis scripts
