# Layer-to-layer flow (L <- L-k): does it help WSI?

Experimental, 2026-11-19, Qwen3.5-0.8B on CPU. Nothing in `wsi/` was changed.

**Question:** if we compute, from CompactTraces, how much each layer L reads from the writes of layers L-1 ... L-k,
does WSI gain anything?

**Answer so far: no.** The capture is faithful, but the "who reads whom" map never beat a trivial predictor.
The only signal came from gradient sensitivity, which needs a backward pass and is a separate idea.

| Step | Script | Result file | Finding |
|---|---|---|---|
| Phase 1 map | `scripts/experiment_layer_flow.py` | `results_phase1_cpu.json`, `flow_maps_phase1.pt` | ~25% of each read comes from the previous layer, ~44% from >4 layers back. One dominant residual direction holds 29% of energy and confounds survival/redundancy metrics. |
| Parallel pairs | `scripts/experiment_layer_parallel.py` | `results_parallel_pairs_cpu.json` | Running adjacent pairs in parallel: 8\|9, 9\|10, 12\|13 cost ~0.02 nats; 0\|1 breaks the model. Read-share map Spearman 0.55 vs cosine baseline 0.60 (middle pairs 0.32 vs 0.65). |
| Better predictors | `scripts/experiment_layer_parallel_v2.py` | `results_parallel_pairs_v2_drop1.json` | Removing the dominant direction: 0.62. Gradient x local error: 0.85 (beats cosine). |
| Capture check | `scripts/experiment_layer_flow_capture_check.py` | `results_capture_check_cpu.json` | Default int8 traces on real looping generations: attention writes 0.7% err, MLP writes 2.1% (p99 4.4%), shares p99 diff 0.002, same inside loops. Capture is fine. |
| Patch fate | `scripts/experiment_layer_flow_patch_fate.py` | `results_patch_fate_cpu.json` | p50c vs 24 same-site controls. "Who reads the patch downstream" predicts no better than patch size (0.80 vs 0.85). Gradient puts p50c 1st of 25, but n = 1 real patch, 2 sequences, and the teacher-forced proxy is flawed (controls that damage everything drop loop log-prob more). |

`loop_seqs_cpu.pt` caches the greedy generations (GSM8K train questions 101, 102, 104; 101 and 102 loop at 614 / 603).

Open thread (not started): gradient sensitivity as a patch screen, validated by real generation (accuracy, loop
stop) on Kaggle instead of teacher-forced log-prob.
