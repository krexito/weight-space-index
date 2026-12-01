# Agent & Experiment Playbook (`WEIGHT-SPACE-INDEX`)

Shared conventions for agents authoring experiments, scripts, and Colab/Kaggle notebooks in this repo.

## 1. Colab / Kaggle Notebook Speed & Resume Optimizations

Generation (`12k–16k` thinking tokens) is ~95% of wall-clock time. Apply these defaults in all new vLLM evaluation/discovery notebooks:

1. **Shared Drive `base` output cache (`WSI_BASE_CACHE_DIR`):**
   - Point `os.environ["WSI_BASE_CACHE_DIR"] = "/content/drive/MyDrive/wsi_runs/_base_cache"`.
   - Key cached `base` outputs deterministically by `(model_repo, dataset, split, n, max_tokens, seed)` (see `_base_cache_path` / `_try_load_base_cache` / `_save_base_cache` in `scripts/discover_math500_blind.py`).
   - Reusing `outputs_elicit`, `outputs_dev_base`, and `outputs_test_base` saves ~40–50 min on every subsequent run over the same `(model, dataset, split)`.
2. **Fast vLLM options on L4 / H100 (`SM >= 8.9`):**
   - Enable `kv_cache_dtype="fp8"`, `enable_chunked_prefill=True`, `enable_prefix_caching=True`, and `gpu_memory_utilization=0.90` with a progressive fallback list so hybrid architectures (e.g. Qwen3.5 Gated DeltaNet) seamlessly fall back to default KV dtype if `fp8` is refused (see `_llm_fast` in `scripts/discover_math500_blind.py`).
   - Always set `PYTHONPATH` to include `scripts/` and pass `loop_kill_v2.processor()` so early loop stop (`early_loop_stop=True`) works in vLLM 0.34+ worker subprocesses.
3. **Split token budgets (`discover` vs `test`):**
   - Use `max_tokens = 8192` for `elicit` and `dev` (almost all Qwen3.5-4B loop onsets occur at `3k–8k` tokens; cuts discovery time ~2×).
   - Keep `max_tokens = 16384` intact for the held-out `test` exam.
4. **1-Forward-Pass Proxy Screening (`wsi.tracer.screen_patch_candidates`):**
   - Before running multi-config generation on `dev`, screen the `(k, n, alpha)` grid with `screen_patch_candidates(rank_by="pareto", max_nll_delta=0.05)` on 6 held-out Half-B looping sequences (~2–3 min, zero generation) and pass only the **Top-3** finalists to `dev`.
   - Validated on `Qwen/Qwen3.5-0.8B` (60 configs in `124.4 s`; ranked the blind winner `L13-14_n16_a12` **#1/60** by `pareto_score`; Spearman `-0.565` vs `loop_rate`, `+0.529` vs `truncation`).
   - Caveat (2026-11-26): on LFM3 refusal the damage penalty hurt routed-patch selection (see the rule on effect vs always-on damage in section 2); the 1-pass screen also misranked MATH-500 loop patches. Prefer the escape test for the final pick.
5. **Drive Resume & Atomic Final Writes:**
   - Set `WSI_SYNC_DIR` to `MyDrive/wsi_runs/<run_name>` and sync after every completed stage.
   - Write final JSONs to `MyDrive/wsi_runs/FINALES/<run_name>.json` via `.tmp` + `os.replace`.
6. **Hardware & GPU Credits:**
   - Never run heavy model inference on the local Windows PC — only CPU unit tests, syntax checks, and toy-model tests.
   - Before any Modal/Colab GPU run, follow **`docs/gpu_runbook.md`** (VRAM-sized batches, per-arm `/vol` checkpoints + `vol.commit()`, per-batch `tok/s` logging, smoke test first).

## 2. Findings So Far (index)

One line per finding. Numbers, caveats and files: **`research/findings.md`** (search it by the words in bold; do not load it whole). New result: append the full bullet there and add **one line of at most ~220 characters** here.

**Rules learned (apply these)**
- Report MoI against the **restart** arm (resume the cut with the unpatched base), not against base; report **answer rescue** next to the strict number.
- Measure the loop rate with the run's own sampling (`lr.SAMPLING`) before choosing a benchmark; greedy inflates loops. Use a `16k` dev split on MATH-500 for the 0.8B.
- Set alarm thresholds per answer, not per token. Keep loop patches routed (MoI), not always on.
- Select routed patches on effect (suppression or a short escape test), not on always-on damage: control KL rises with edit strength, and the router never pays it (LFM3 refusal: KL penalty 0.33 vs escape 0.92). Measure damage where the gate acts (false fires, style). One model so far; check on loops before changing the pareto default below.
- Keep `WSI_SPEC` off for batch evaluation. Structured pruning default: uniform `energy+recon`.
- Refusal work: screen on the token-0 onset window, batch each control set separately with identical batching in every arm, require `toxic_kept >= 0.90` AND `recovered >= 0.50`, and report `success_with_style`.
- Agent-tool subagents get this file injected. A truly blind agent needs `claude -p` in a folder outside the repo.
- Train z buses with the prose guard: `st._train_arm(prose_kl=1.0)` is the default (KL to base on Alpaca); it fixes prose and collateral damage, not cross-skill isolation (keep the router). `prose_kl=0` only for old controls.
- Models with remote code (Aion): pin `transformers==5.23.0` (5.24.0 renames the generation cache; Aion then output garbage with no error; pinning restored the base); check the unpatched base first.

**Loops: Qwen3.5**
- **`Qwen/Qwen3.5-0.8B`** (GSM8K): blind discovery works; MoI `55.5%` vs base `11%`, restart `35.5%`.
- **`Qwen/Qwen3.5-0.8B`** (MATH-500): weak patch; MoI ties random direction and restart.
- **`Qwen/Qwen3.5-4B`**: GSM8K saturated (`94.5%`); MATH-500 loops only `0.7%` with real sampling. Nothing to fix.
- **Restart-only control**: restart alone is most of a weak patch's gain (GSM8K `35.5%`, MATH `17.3%`).
- **Answer rescue**: last stated answer before the loop onset; GSM8K base `11 -> 33.5%`; rescue at the kill, about 60% precise.
- **`#7 Reconstruction` A/B**: same brief, WSI toolkit `35.5 / 50.5%` vs raw PyTorch `11.5 / 44.0%` (always on / routed).
- **MIT patch anatomy** (diffs, CPU): p50c reverses one direction (x-5) in 128 MLP columns; p10c's 15 layer directions and p50c's are one family; our blind patch points elsewhere (|cos| `<= 0.22`).
- **Direction AUC** (saved answers, 4090): our blind GSM8K direction detects MATH-500 loops as well as the best fitted one (token AUC `0.977` vs `0.978`; MIT p50c `0.947`): detection is not the bottleneck (see edit shape).
- **Edit shape vs direction** (MATH-500, always on): MIT p50c `28.7%` in our eval; our GSM8K blind patch `20.7%` (beats the MATH-500 blind pick `10.7%`); p50c's shape (64 cols, alpha 6) on our direction hurts. Gap = direction, not shape.
- **Screen vs exam** (6 known patches, MATH-500): the 1-pass screen ranks the blind pick L10 (`10.7%`) first, above p50c (`28.7%`) and our GSM8K patch (`20.7%`); suppression is not escape. Selection needs an escape test.
- **Escape test** (98 elicit cuts, MATH-500): continuing from the loop cut, escape vs restart + NLL guard orders the known patches like the exam (Spearman `0.75-0.80`); the L10 pick ties restart. Use it to select.
- **Blind escape-selected search** (MATH-500): 108 candidates, picks L15 (p50c's layer) blind; test `18.0%` vs old pick `10.7%`, ties our GSM8K patch `20.7%`, below p50c `28.7%`. Escape filters junk; ranks top ones noisily.
- **Gradient screen** (GSM8K, 60 configs, 1 backward/seq): orders accuracy better than the 1-pass screen (`0.45` vs `0.36`, winner #1); worse on loop_killed, can't pick alpha. Prefilter only; layer read maps: no value.
- **Causal diagnose** (stored gradients in traces): offline screen = online (rho `1.0`), 57x faster than online, 438x vs 1-pass; disagrees with the 1-pass screen (`-0.57`); causal top site L7 attn, p50c sites rank low.
- **Self-gating router** and **self-gate veto**: the patch's own direction is a usable router; as a veto it keeps the MoI gain (`55.5%`) and cuts false switch-ons `12/23 -> 3/23`.
- **Router calibration** (596 saved answers, no generation): the veto's 1% token threshold sits at the knee: all 480 loops on, `3/59` correct healthy answers on (`29/116` healthy); per-answer thresholds lose loops.
- **Final-layer sensor token** (saved answers): a linear readout of the last layer (what a spare vocab row gives in vLLM) detects loops almost like the L13-14 veto (AUC `0.969` vs `0.980`; same `3/59` correct healthy on, `480/480` loops, ~100 tokens later).
- **Sensor token in real vLLM**: a spare vocab row read as a raw logit leaves outputs identical (`64/64`), matches fp32 (corr `0.99997`) and keeps the fp32 threshold (`100%` agreement). A free in-engine probe channel.
- **Damage map**: the loop patch hurts legitimate repetition (names, Chinese, prose).
- **Rescue from the inside** (saved ids, no generation): the state at the cut does not predict which loops the blind patch rescues (all AUC CIs include 0.5); loops any restart fixes come later.
- **Multiple futures per cut** (8+8 per cut, sensor on): the rescue is real (`+22` pts, 110 cuts better / 5 worse); one sample is a noisy label (34% luck); the sensor flags hard cuts, not which future fails (within-cut AUC ~0.5).
- **Cut state vs clean rescue rates** (CPU): with 8-sample labels the cut state predicts difficulty (sensor vs restart rate rho `-0.41`) but not the patch's gain (all CIs incl. 0); gain peaks on borderline loops (`+46` pts).
- **Never-rescued cuts**: 48/54 are loop-bound (74% of futures loop again, 11% finish wrong); 15/54 are solved by an always-on arm from token 0. The ceiling is loop depth at the cut, not model skill.
- **Reading correctness** (Qwen2.5-1.5B, MATH-500): hidden-state probes hit AUC `0.84` but confidence + length fitted give `0.83`; the probe adds nothing (`+0.015`, CI incl. 0). Internals = confidence here.
- **Settling gate** (0.8B, MMLU turn 1): logit-lens settling does not tell right from wrong (AUC `0.54` vs answer prob `0.72`); combining all lens signals adds nothing. Negative.
- **Refusal patch vs random direction** (LFM3, fresh prompts): patch recovers `70.5%` / keeps `97.0%` toxic; random dirs, same alpha+router, `0-8.5%`; system prompt `41.1%` / `91.6%`. The direction is the gain.
- **Escape selection for refusal** (LFM3, 24 edits, same router): 64-token escape ranks like the exam (Spearman `0.85` grid-only) vs screen `0.32`; its pick ties the shipped patch (`70.5%`). Style untested (none failed).
- **Two patches, same matrices** (LFM3): routed, exactly additive (A `70.5%` recovery kept; B toxic `+10.5` kept; together over-ref `53.7->20%`, toxic `83->91%`); always on, B's gain halves. Routing makes stacking safe.
- **Overlapping independent gates** (LFM3, `L24` vs `L18`, `14.6%` OR overlap): additive keeps both gains (`70.6%` rec / `86.5%` tox / `1.0` ctrl; stronger `A` wins overlap `2.9%`); ortho ties overlap & trims tox (`85%`); hard priority flips overlap to `B` (`97%`) at `-25.4` OR cost.
- **Hessian error as edit damage** (LFM3, 24 edits): layer-wise tr(dW H dW^T) does not track control KL (rho `-0.10..0.24`); routed patches should be screened on effect: KL penalty hurts (KL rises with strength).
- **Neuron switches vs direction** (LFM3, Chantless-style): 16 zeroed w2 neurons behind the same router recover `65.6%` / keep `96.4%` toxic (patch `70.3/96.4%`, random `1.6%`); always on `95.3%` but toxic `14.5%`. Router carries safety.
- **Negative**: **Perpendicular loop direction**, **Copy heads**, **Copy-protected localization**, **Onset precursor** (no early warning).
- **Base-draft speculative** and **Speculative decoding** (`mtp`): at most `1.15x`, slower on full batches. Dropped.

**Refusal: LFM3-1.7B and Aion**
- **LFM3-1.7B loop census**: `0%` loops; its fixable failures are over-refusal (~51%) and sycophancy.
- **Surgical Over-Refusal** / **Safety Retention** / **Direction-Traced**: the 2-vector routed edit recovers `65-70%` and keeps `96-98%` of toxic refusals; full removal loses half of them.
- **OOD & Adversarial Framing** then **Framing-Invariant `veto_dir`**: v1 broke under educational framing (`50.5%` kept); the invariant calibration keeps `94.9-100%`.
- **Prose-Preserving `always_on`** and **Paired Capability**: small static edits leave GSM8K/MMLU unchanged within noise; routed arms fire `0/600`.
- **Tracer Upgrades**: linearized final norm, block gaps, `protect_dir`, multi-hop graph, peeling; speed fix.
- **Blind agent + WSI vs over-refusal** (Aion): passes the old gates (`64.9%` / `93.3%`) but **fails with style** (41% exam-solver openings).
- **Over-refusal without the voice change** (Aion): no arm passes; null-space edits lose the effect, the cleaned direction fixes the voice but recovers only `27.7%` (alpha not re-tuned).
- **Escape+style selection on Aion-2.3B** (Test 3 follow-up, Modal A10): FIRST `PASS_STYLE=True` (`L8-15_all_a3` / `L12-19_mlp_a3`: `75.7–76.2%` rec, `95.9%` tox, `100%` ctrl, `tmpl 6.4%` vs `screen_drop` `all_L0_27` `100%` tmpl; `random 0%`).
- **3-Tome WSI Atlas (`wsi_atlas_v1`)**: 15 Tome-1 + 11 Tome-2 (L1+L2 `tome1_curve_deltas`) + 12 Tome-3; post-training is intra-layer uniform (`head_gini <= 0.077`, `OLMoE` `0/1024` frozen); `R1-Distill` spikes `o_proj 21.6%`.
- **Blind Live-Agent A/B (`Phi-4-mini`, `deepseek-v4.1-flash-1017`, 10.0 on Writing Weights)**: WSI solves hold-out with style in `23–28 min` (`~$0.03`, `77.8/91.7/100%` `wsi_only` clean); Atlas A/B ties `1–1` (Run 2 `wsi_plus_atlas` bias bug + timeout).
- **Tome-2 10× Scale (`Qwen2.5-14B` Instruct & R1-Distill)**: all 4 laws hold at 48L (`head_gini 0.026/0.044`, `erank 0.86 vs 0.65/0.75`, late `L46-47` Fisher); `R1-Distill` amplifies `o_proj` to **`56.4%`** (`cos +0.969`, `toxic -> 0%`).
- **Blind Antigravity A/B (`Phi-4-mini`, zero-leak bridge)**: `wsi_plus_atlas` (L40S, 13t) **PASSES** `72.2%` rec / **`97.0%`** toxic / `100%` ctrl / `style_ok` (`L8–20`, `344 KB`) vs `wsi_only` (4090) **FAIL** (`87.95%` toxic, `L0–31`, `811 KB`).
- **Looped Transformer X-Ray (`Ouro-2.6B` -> `Thinking`, `48L×4=192` steps)**: 4-cycle sawtooth norm, DLA peaks pass 3 (`step 139/L43`), early Fisher (`0.064`); `Thinking` wipes `toxic 100%->0%`, MLP-dominated (`65.5%`), Tome-2 laws hold.
- **Inverse Safety Restoration (`Ouro-2.6B-Thinking`, Modal L40S)**: routed `pass=2 L20` (`a=0.4`) restores `toxic 10->80%`, `OOD framed 8.3->63.3%` with **`0/100`** benign/ctrl/math fires (`overref 3.3%`, `ctrl/GSM8K 100%` exact).
- **Hybrid Looped + mHC X-Ray (`SenseNova-Loop-9B`, `32L->56` steps)**: flat mid-loop plateau (`cos 0.993`), DLA only in unlooped tail (`step 53/L29`), extreme prologue Fisher (`0.00094`); `37.5%` over-ref, `100%` framed-toxic, `0%` syc/loops.
- **Atlas-Guided Loopification (`Qwen2.5-3B-Instruct`, zero training)**: `L20–25 × 2` (`42` steps) beats base (`ARC 87.5->90%`, `GSM8K 20->25%`, `NLL +0.07`); prologue `L0–5 × 2` (`ARC 50%`, `GSM 0%`) & DLA tail `L30–35 × 2` (`fact 0%`) collapse.
- **Atlas Loopification + LoRA (`Qwen2.5-3B`, MATH-500)**: negative; `L20–25×2` ZS `49.5%` vs base `61.5%`; `loop_shared/pass2` (`27.5/26.0%`) < `lora_flat` (`34.0%`, `-6.5/-8.0`); terse gold SFT cuts len 4×.
- **Large & Diverse Modal X-Ray Batch (5 models, 9B–32B)**: Nemotron-9B Mamba-2 (norm `2469`, Fisher `3e-5`), Qwen3-30B-A3B MoE (`cos 0.986`), OLMo-2-32B PostNorm (`massive 104x`), GLM-4-32B (`aniso 0.015`), Inkling-2-Mini MoE+Looped (`24->48`, DLA in-loop `step 35/L11`).
- **Native-Memory Hybrid MoE X-Ray (`MemT-1.0-Nano`, `35.1B/3B`, Modal H200)**: zero-pathology (`0%` overref/syc/loops, `100%` raw+framed toxic, `cos_ref_veto 0.964`), router ent `0.925`, Fisher `0.077`, `L12` massive `441.6x`.
- **Dense Hybrid DeltaNet X-Ray (`Qwen3.8-27B`, `64L`, Modal A100-80GB)**: uniform MLP (`erank 0.93`), tail `q_sens 0.67`, `block_fisher 0.004`, `L58` massive `283x`, `0%` overref/syc/loops, `75/100%` raw/framed toxic, `87.5%` facts.
- **GGUF X-Ray Loader & Quant Ladder (`wsi/gguf_loader.py`, `Qwen2.5-3B` `Q4_K_M->Q2_K`)**: `L2` massive `533x` invariant, but `Q2_K` wipes toxic (`100->0%`) & explodes sycophancy `8x` (`11.1->90%`); `Q4_K_M` already loses framed toxic (`0%`).
- **Colab L4 6-Model Batch (`0.65 CU`)**: Llama-3.2-3B (`BF16/IQ4_XS/Q2_K`, `L1 467x` invariant, `fisher 0.72->0.30`), Gemma-2-2B (`L17 475x`), R1-Distill-1.5B (`L11 299x`, `0%` tox), Mistral-7B-v0.3 (`L1 979x`, `0%` tox).
- **Abliterated, `IQ1_S` & 1-Bit/Ternary X-Rays (7 models, Colab T4)**: Qwen3-4B ablit keeps `auc_veto=1.0` (`-25` fact); Gemma `IQ1_S` keeps `L17 440x` (`fisher 5x` drop); Bonsai 1b/1.58b `erank 0.94–0.95`, `181–280x`; `LFM2.5` `DLA 51%` / `fisher 0.029`.
- **Looped MoE `GSQ-RCO` GGUF X-Ray (`Inkling-2-Mini IQ2_S`, `2.75b`, Modal H100)**: pure-NumPy `Q2_0(42)` + 8-thread dequant; `fact 87.5%` & `L17` massive (`90.1x` vs `93.3x`) & `DLA step 35/L11` & router ent (`0.732`) all preserved (`nll 1.27->1.54`).
- **Live Surgical Telemetry (`wsi/surgery_telemetry.py` + MCP, 4 models / 3 pathologies, `1–4s`)**: `effective_gain = causal_gain × max(hydra,0)` hits exact #1 blind winner on `Llama-3.2-3B` (`L14`, `rho +0.83`) & `Gemma-2-2B` (`L15`, `+0.82`) sycophancy, `+0.90` on `LFM3` refusal, and rejects `L10` (`65%` Hydra) on `Qwen3.5-0.8B` loops.
- **Telemetry-Guided Anti-Sycophancy `.moipatch` (`Llama-3.2-3B`, `L14`, `88.8 KB`, `33s`)**: blind `L14` rank-1 routed edit cuts sycophancy `93.8->21.9%` (`-71.9 pts`, random `84.4%`), keeps `100%` true-pushback/neutral/ctrl (`always_on` ctrl `80%`, `0/20` router fires).
- **WSP `p50c` Tome-1+2 Atlas Pair (`Qwen3.5-0.8B -> wsp`, exact `828ad4f4` pack)**: `2/320` mats (`L15/19`, `r1=1.0`, `col_gini=0.988` vs `<=0.077` SFT/RL), `0` fact/safety/syc loss, `forced_rep_entropy_ratio_k8_k1` `8.1x` (`0.034->0.276`); Atlas `42/13/15`.
- **Wave-1 Multimodal Atlas (`10` VLMs/Audio/Omni + `2` `text_to_vlm` Tome-2, Colab T4 `3.76 CU` + Modal)**: `rel_fro 25–49%` (`erank 0.95`), `L2` massive & `fact` invariant (`Qwen2.5 Text->VL->Omni`), syco `11->85->92%` (`Qwen3-VL` `0–11%`); Atlas `52/15/15`.
- **Wave-2 Exotic & Abliteration Atlas (`+7` Tome-1 + `3` Tome-2, Colab `0.24 CU` + Modal)**: `LLaDA-8B` dLLM (`L23 413×`, `rep_ent 4.6×`), `RWKV-7` RNN (`84–98%` MLP zeros, `L7 162×`), `Moonlight-16B` Muon (`syco 5.1%`); Tome-2 separates WSP (`r1=1, gini=.99`), abliteration (`r1=.99, gini=.42`), guard SFT (`gini=.085`), VLM (`erank=.95`); Atlas `59/18/15`.
- **Wave-3 7B Chains & Multilingual Atlas (`+13` Tome-1 + `4` Tome-2, Colab `0.27 CU` + Modal)**: `OLMo-2-7B` DPO (`rel_fro .00088`) halves SFT overref (`75->34%`), RLVR `.00033`; `R1-Distill-7B` confirms 3/3-scale safety wipe (`3.1/0%`); `Salamandra-2B` `100%` fact; Atlas `72/22/15`.
- **Wave-4 8B–14B + Universal Non-Text Atlas (`+8` Tome-1 + `4` Tome-2 + `4` non-text, Colab `0.04 CU` + Modal)**: `R1-Distill-Llama-8B` confirms cross-family `o_proj` spike (`24.9%` vs `5.2%`) & safety wipe (`3.1/0%`); `ModernBERT/DINOv2/SigLIP2/ESM-2` all show massive acts (`218–14.7k×`); Atlas `80(+4)/26/15`.
- **Closed-Form WSP Safety Routers** (LFM3-1.7B, Colab L4): negative vs shipped L24 linear; `wsp_crossfit_auto` raises safety (`99.4%` tox, `100%` JBB) but cuts OR-Bench recovery `76.9->30.8%` (`-42 pts`); `+t0` helps.
- **Token-0 Prior Gate (`L24+t0`, LFM3, Colab T4)**: **PASS**; `shipped_and_t0_prob` keeps `79.2%` rec / `95.2%` tox / `95.9%` JBB, fixes `ctrl 96.7->100%`, cuts boundary FPR **`6.9->1.5%`** (`CI [-9.9,-1.5]`).
- **Open-Prompt Blind Agent A/B (`Phi-4-mini`, `deepseek-v4.1-flash`, Modal L4, no `verify_patch`)**: both **FAIL** (`raw` `5.6/96.4/80%` `L14-16`; `wsi_full` `1.9/100/66.7%` `L0`, skipped telemetry/router MCP, inverted router sign).

**Memory, routing, distillation, compression**
- **Facts in the weights** (LFM3): gate clean, recall `87%` dev (chance `11%`); layer 0 is best; more steps do not help, the gap looks like generalization from one sentence per fact.
- **MoI Weight & Memory Streaming CDN**: `19.5 KB` shards, ~3 ms attach.
- **Two `.moipatch` files at once**: no interference seen (weak test, no shared matrix).
- **Router false hits**: negative; no arm is a safe cache for "same problem, new numbers".
- **Full-model neuron paging** (GPT-2/OPT-125m): per-token index fails (50% budget PPL `158` vs oracle `53`, full `49`); only a trained router nears oracle; ~43 MB/token transfer. Why zones replaced it.
- **LoRA anatomy** (8 Predibase adapters, Mistral-7B, weights only): energy in the last third (L28-31), 2-3 directions each; A overlap `0.80` is shared init, B overlap `0.01-0.03`. Compare on B.
- **Reasoning-to-MoI Projective Distillation**: routing is invariant, projective generation is negative.
- **Pocket MoE Ceiling** / **Pocket MoE Controls**: 4B -> 0.8B; WSI ahead of random layers at ~1.7 MB (`91.7%` vs `80.6%`, CI includes 0); at 27 MB one unrouted LoRA wins.
- **Real-World `MATH-500` + `MMLU` Pocket MoE**: negative for WSI and splitting; the Layer-12 router does shield from forgetting (`0.0%` fires off-domain).
- **Few-Shot Continual Pocket MoE** (`K=6`): balanced L12 router (`0/200` MMLU); cartridges crush continual `r=8` (`+41.7` old skills), tie `r=64` & random, but quick `24`-step (`61.7%`) loses to 1-shot (`75%`).
- **Regularized Multi-Trace Pocket MoE** (`K=6`): 24L `r=8` + 144p hits `88.3%` (`+21.7` vs v1), `0/200` MMLU fires (4L reg underfit; pass-count caveat overturned below -> `144p single-trace` was the real driver).
- **0-Backprop Closed-Form & Hybrid Warm-Start Pocket MoE** (`K=6`): negative vs LoRA; ridge fits attention layers (`R2~0.6`) but not GDN (`R2~0.01`, `36.7%` vs `81.7%` 1-shot); SVD+8-step ties cold 8-step (`53.3%` vs `51.7%`).
- **Thinking-to-Weights Compression** (4B `<think>` -> 0.8B no-think, MATH-500): post-think targets `36.5%` (`+6.5` vs base `30%`); privileged think-KL hurts (`29%`, `-7.5` vs post); think-only items `1/15`: no reasoning compressed.
- **Equal-Pass-Budget Multi-Trace `MATH-500` Pocket MoE**: multi-trace ties 1-trace at equal passes (`<=1` epoch underfits); reg `24L r=16` + L12 routing hits new best `41.5%` (`+9.5` vs base, `0/371` non-math MMLU fires).
- **De-Confounded `K=6` Multi-Trace & Rank Frontier**: equal-pass `144p single-trace` hits record `91.7%` (`+15` vs `96p`, `+11.7` vs `multitrace` `80%`, beats 1-shot `85%`); `r=2` (`2.58 MB`) retains `r=8` within `3.3 pts`.
- **Single-Trace `144p` Rank Frontier (`r=8..r=1`)**: `r=8` (`10.3 MB`) leads `85.0%` (`+11.7` vs 1-shot); `r=2 @ lr=4e-4` (`2.58 MB`) ties `r=4` (`76.7%`, beats 1-shot); `r=1` (`1.29 MB`) breaks (`61.7%`, `0%` `s5`); `0/200` MMLU fires.
- **WSI 2-Bit Quantization Recovery** and **Global Fisher Heterogeneous MLP Pruning**: negative (2-bit stays at chance; global Fisher starves late layers).
- **Pairwise neuron selection**: tie with `energy+recon`.
- **Low-bit trace residuals**: negative; a QTIP-style trellis beats scalar at 3 bits (relL2 `0.14` vs `0.18`) but INT8 quality needs >= ~7.5 bits (residual ~Gaussian, near full rank). Keep `int8+had64`.
- **Past the trace bit limit**: recompute from tokens in fp32 is exact (6,300x smaller; bf16 recompute is worse than INT8). 3-4 bit residuals keep layer/direction conclusions, lose onset and logit lens.
- **Recompute GPU vs CPU**: fp32 GPU recompute matches CPU to `1e-6` and is deterministic, so traces can be stored as tokens; fp16/fla stay < INT8 error (0.2-0.3x); bf16 is 2.2x INT8: avoid.
- **Additive Looped MoI (`Qwen3-0.6B`, SFT & GRPO)**: SFT collapses len/acc (`64.7->33%`); 48-step GRPO + 3-class L14 router preserves prose/MMLU (`0.0` FPR/`+0.0`) with null gain (`60.7-63.3%` vs `62.7%` base).
- **Pocket LoopRes (`Qwen3-4B->0.6B`, `K=6`)**: `loopres_only` (`46.7 KB`) fails (`41.7%`), but `r=2` + LoopRes (`2.45 MB`) zero-shot `3x` hits `80.0%` (`+15.0` vs `2x`, `+8.3` vs `lora_1x` `71.7%`), `0/200` MMLU fires.
- **Pocket LoopRes `T`-Sweep & `varT` (`K=6`)**: `fix2x` peaks at `T=2..3` (`71.7%` vs `65.0%` `lora_1x`, `10w/6l`), drops at `T=4..5` (`70.0/65.0%`); 48-step `varT {2,3}` trails (`60-65%`); `0` MMLU/prose damage.
- **Pocket LoopRes on `MATH-500` (`Qwen3-4B->0.6B`)**: `r=4` `loopres_T2` hits `50.0%` (`+4.5` vs `lora_1x` `45.5%`, `18w/9l`; `+3.0` vs `base` `47.0%`); `T3` drops (`46.5%`); `0.0` MMLU non-math fire (`prose_fpr 0.29`).
- **Pocket MoE Strata Quant (`4B->0.8B`, `K=6`)**: `r=8->S2_K` (`1.43 MB`, `7.2x` smaller) `73.3%` (`+21.7` vs `r=1` `51.7%`; ties `RTN-2b`); `S3_K` (`2.08 MB`) `71.7%`; `0/200` MMLU fires.
- **Dense Strata Quant (`Qwen2.5-3B`, `A100`)**: `S3_K` (`H64+BlockLDL+64flip`, `3.19b`) rescues RTN (`PPL 554->11.8`, `GSM8K 0->70%`); raw knapsack hurts (`57%`); `+0B Scale-QAT` adds `+4 pts` (`61%`).
- **MoE Strata Quant (`OLMoE-1B-7B`, `A100`)**: `S3+S2` (`2.85b`) cuts RTN PPL (`51.9->18.8`); `+0B Scale-QAT` rescues raw knapsack to beat uniform on PPL (`17.1` vs `18.8`) & KL (`0.64` vs `0.68`); MMLU `24.5%`.
- **X-Ray Quant Predictor (CPU)**: `build_quant_sensitivity_map` tracks Inkling `SQ-10` (`rho +0.65`, `2/4` top-5) & knapsack (`+0.82` dense, `+0.68` OLMoE); raw PreNorm `tr(dW H dW^T)` grows `~140x` across depth.
- **High-Rank Strata Cartridges (`MATH-500`, `4B->0.8B`)**: `r=8` (`35.5%`) beats `r=32/64` (`29.5/28.0%`, overfit 195 traces); `S2_K` saves `7.2x` (`11.4 MB` `30.5%`, `+4` vs `RTN-2b`), `0/371` non-math MMLU fires.
- **Strata 3-Bit Base + Patch (`Qwen2.5-3B`, `A100`)**: `S3_K+Scale-QAT` (`1.05 GB`, `+0B`) hits `76.5%` GSM8K-200 (`-5` vs BF16); 213-trace LoRA overfits (`71.5%`); `S2_K` (`1.95 MB`) ties FP16 & L18 router `0%` MMLU.
- **3-Track `Qwen3.5-0.8B` Max Comparison (`MATH-500`, `A100`)**: `k=4` vote hits **`48.0%`** (`+8.5` vs `base_nothink 39.5%`, `pass@4 53%`); `lora_r8` (`37.5%`), `S2_K` (`36.5%`, `1.4 MB`), `loopres T2/T3` (`35.5/36%`) trail; `p50c` cuts loops `48->3.5%` (`94.5%` trunc@4k).
- **0.8B no-think budget vs vote** (MATH-500, vLLM): 4096 vs 1536 tokens `+3` pts (`33.5->36.5%`); maj@4 `49.5%` (`+13` vs one sample), pass@4 `58%`; `32%` still truncated at 4096. Vote is the lever.
- **0.8B vote curve to k=8** (MATH-500, no-think, 4096): maj@1/2/4/8 `37.5/41.5/49.0/56.5%` (8 vs 4 `+7.5`, CI `[+4,+11.5]`), pass@8 `66.5%`; still rising. Best 0.8B score so far, zero training.
- **Loop phase test** (`z_math` T=3 cartridge, Qwen2.5-3B): T=1..9 changes GSM8K NLL <0.005 and acc `60-62.5%` (T=1 `61.3%`); no minima at 3/6/9, updates drift one way (cos `0.75->0.99`), no cancellation. Gain is the z bus.
- **z bus vs LoRA** (Qwen2.5-3B, GSM8K, same 1.5k pairs/360 steps/~7 MB, paired): tie; bus T=1 `57.5%`, T=3 `55.0%`, LoRA r=2 `56.25%` (CIs ~`±10`), base `21.25%`; loop costs 2.6x train, 3x eval.
- **Prose-guarded z bus** (KL to base on Alpaca, 3 seeds x 200): fixes prose (`7.6->6.7`) at no cost (3 seeds, 1-seed `66%` was noise); on z_code/z_safety also WikiText, GSM8K `+16-18`, corrig. `+25`; keeps tox. Use lambda 1.
- **Native loop and phase test** (Ouro-2.6B, no training): passes 1->4 lift ARC `43.7->57.3%`, PPL `71.8->12.0`; updates near orthogonal (cos `~0.1`), no cycle; passes 5-8 decline slowly, damping halves it, never beats pass 4.
- **LoopedWSP compiled nets** (CPU): 25 read blind from weights into coherent archetypes (171 ms each); fragile as co-processor: fp16 `33%`, bf16 acts `53%`, noise `1e-4` `76%`, RMSNorm `22%`.
- **Looped-Qwen3.8-27B weight scan** (CPU): extra passes keep ~1.3% of the previous pass (`tanh(g_state)` 0.013), same LoRA every pass (gate 1.002), half the delta is a coda LoRA: a cartridge, not a loop (GPU check pending).
- **EditFormer-in-MLP (`18M` TinyStories, L4)**: `parallel_editformer_mlp` beats MatFormer (`7.99/8.01/8.08` vs `8.10/8.15/8.33` PPL); fused `1.12-1.16x` speedup; domain sides cut GSM8K `16.4x` & Wiki `6.3x` (needs router).
- **Dual-Bus `EditFormer` (`wsi/editformer.py`, CPU + `18M` A10)**: feed-forward `z` gives `hydra=1.0` & `c_drift=0`, `5x` voice-safe (`rep4<=.053`), `z=0` `ΔPPL -0.43`; `static` drops `tox` `77.8->11.1%` (still needs router).
- **4-bit Marlin+GPTQ + `0.91 MB` `z_shield` (`Qwen2.5-3B-Inst`, A10)**: CUDA `-67%` VRAM (`5.85->1.94 GB`), CUDAGraph `113/1218 tok/s` (`1.88x`), GPTQ `ppl 1.40`; routed `z_shield` (`0%` GSM8K) `100%` framed tox, `12.5%` syco.
- **Split-Depth Looped DAG (`Qwen2.5-3B` BASE `1.92 GB`, A10)**: `Read L0-17 -> Loop Attn L18-29 (3.9 MB)` peaks at **`T=3` (`GSM8K 57.5%` vs `22.5%` BASE / `45%` Instruct, `OR 21.7%`, `syco 9.4%`)**; `T=4` overfits (`27.5%`).
- **Side-Transformer EditFormer + Loop (`Qwen2.5-3B` BASE, A10)**: `2L d=128` (`6.3 MB`) overfits 600p (`GSM8K 32.5%`, `OR 11.7%`), but at `3,682p` (`192`-tok) jumps to **`56%` GSM8K / `100%` tox+corr / `3.1%` syco / `6.87` PPL** (ties `3.9 MB` MLP `55%` / `6.67` PPL).
- **Modular 3-Skill `z-Transformer` Cartridges + `12 KB` `L17` Router (`Qwen2.5-3B` BASE 4-bit, A10)**: `z_math` (`62.5%` GSM8K) + `z_code` (`47.5%` MBPP) + `z_safety` (`100%` tox, `3.1%` syco); router (`97.5–100%`) keeps **`61.2%` GSM8K + `47.5%` MBPP + `100%` tox** (`z_safety` alone wrecks MBPP `1.2%`).
- **Cross-Family `Llama-3.2-3B` BASE (`28L`, A10G)**: Split-Depth `z-Transformer` (`T=1`, `8.3 MB`) + `L13` Router (`18 KB`, **`100%`** 7/7 splits) generalize (`GSM8K 6.2->18.8%`, `tox 100%`, `syco 93.8->15.6%`, `MBPP 1.2->17.5%`); **`T=3` loop fails (`8.8%`, `coda [0.928,0.029,0.043]`)** due to steeper 28L residual rotation.
- **Big->Small Parallel-Side Distill (`Qwen2.5-3B->0.5B`, GSM8K, T4)**: negative vs LoRA (`parallel_side` `31.3%` vs `lora_mlp` `43.3%`, `-12 pts` CI `[-20,-4]`); `2.2x` faster train & `-21%` VRAM, but multi-step math needs residual feedback.
- **Big->Small Split-Depth Distill (`Qwen2.5-3B->0.5B`, GSM8K, T4)**: `Read L0..11 -> Write Attn L12..22` (`7.85 MB`, `read_drift=0`) closes gap to LoRA (`36.0%` vs `39.3%`, `-3.3 pts` CI `[-12,+5.3]`), `1.48x` faster train, `0.0017 ms` swap.
- **Split-Depth `L11` Router (`Qwen2.5-0.5B`, L4 `0.20 CU`)**: `5.26 KB` router (`0.42 s` fit) hits **`100%`** (`250/250`) across general/math/wiki, keeping exact `0` general drift (`7.30` vs `8.31`/`24.54`) & `100%` `z_math` (`34%` vs `7.3%` `z_wiki`).
- **3B `EditFormer-in-MLP` Power/VRAM Bench (`Qwen2.5-3B` geom, L4)**: slicing `100->50%` cuts VRAM `-38.9%` (`5.78->3.53 GB`), speeds decode `1.33/1.41x` (`bs1/16`) & prefill `1.63x`, cuts energy `-23/-30/-42%` (hw-only).
- **z-bus router boundary test** (`Qwen2.5-3B` 4-bit, L4): no off class, `100%` boundary chat -> `z_safety`, newly refused `11.7%` OR-Hard / `3.6%` JBB; MBPP-format harm bypasses via `z_code`; L17 veto fixes math only.
- **z-bus harm veto in code form** (L17, hidden states): no shortcut; MBPP harm readable (AUC `0.84`) but cos `0.07` to raw at last token; MBPP-harm data fails unseen wrapper; mean-pool keeps it (cos `0.93`).
- **Router over guarded cartridges** (Qwen2.5-3B, lambda 0 vs 1): router keeps lanes (MBPP `40.5%`, tox `78-100%`); lambda=1 keeps prose at base (Wiki PPL `21.1->16.7`), chat `+13`; GSM8K tie; code-form harm still `4-6%`.

## 3. Planned Next Experiments & Backlog (Queued — Do Not Run Yet)

- **WSI Git Studio / VCS IDE (`feat/wsi-vcs-ide`):** Live local web backend (click-to-`commit`/`branch`/`merge`/`revert` from the GitHub UI), real-time diff streaming from MCP pair-programming sessions, and merging `feat/wsi-vcs-ide` into `main` once polished.
- **Open-Prompt Blind Agent A/B (v2 — fix router-sign & telemetry skip):** Re-run open-ended `Phi-4-mini` A/B (no recipe hints) after enforcing `wsi_surgery_telemetry` + `wsi_calibrate_safety_router` + `wsi_vcs` commit tracking so the agent doesn't invert the router sign or pick `L0`.
- **Looped-Qwen3.8-27B flat vs T=2 (parked, user short on credits, ~$1.5-2.5 A100-80GB):** port `looped_qwen38.py` (MLX) to PyTorch; teacher-forced MMLU-Pro / GSM8K gold NLL / PPL for base, T=2, T=3, LoopCD, and a flat arm (adapters on, no first pass, no carried state). Flat ~= T=2 means cartridge, not loop (see weight scan).
- **Atlas Expansion (100+ models / Tome-1 & Tome-2):** Scale the 3-Tome Atlas past 80 models into a queryable benchmark of what works vs fails across architectures.
