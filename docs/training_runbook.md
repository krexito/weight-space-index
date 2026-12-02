# Training & Optimization Runbook (`WEIGHT-SPACE-INDEX`)

Apply this checklist **before** launching any `HydraStream` (SFT / GRPO) or `HydraStream-2D` (from-scratch pretraining) training job.

---

## 1. Fast Kernel Stack (`wsi/fast_kernels.py` — Unsloth / Liger style)

1. **Always avoid materializing full `(B, L, V)` float32 logits:**
   - Use **`fk.chunked_linear_cross_entropy(...)`** for SFT (`HydraStream` cartridges with bounded `delta_logits`) and **`fk.chunked_linear_logprobs(...)`** for GRPO (`chunk_size=256`).
   - For standard pre-training (`HydraStream-2D` / Dense), use **`LigerFusedLinearCrossEntropyLoss`** (saves `15–26 GB` VRAM at `2.7B` `seq=2048` and unlocks `~1.44×` `tok/s`).
2. **`LigerRMSNorm` compatibility guardrail:**
   - **Standard Llama / Qwen / `HydraStream-2D`:** `fk.apply_liger_kernels(model)` + `torch.compile` per block + `AdamW(..., fused=True)` gives **`29,083 tok/s` (`459 TFLOP/s`, `46%` MFU, `28.1 GB` VRAM)** at `2.7B` on `1× H100`.
   - **Remote-code models (`ByteDance/Ouro-2.6B`):** **DO NOT** replace `Ouro`'s native RMSNorm with `LigerRMSNorm` — `Ouro`'s custom norm diverges to `NaN` during sampling. Keep native RMSNorm + `chunked_linear_logprobs` + Shared-Read.
3. **Never use `grad_ckpt=True` with `SideTransformerLoopedWrapper`:**
   - `SideTransformerLoopedWrapper` caches `_z_pass_cache` across passes, which triggers `CheckpointError` on recomputation. Use `grad_ckpt=False` with `micro_bs=4` (2 microbatches for `bs=8`) instead — faster and zero error.

---

## 2. `HydraStream` Cartridge Post-Training (Frozen Trunk)

### A. Supervised Fine-Tuning (SFT)
- **Prose Guard (`prose_kl=1.0`):** Always default to `prose_kl=1.0` (KL to unpatched base on Alpaca prose). Removes prose/collateral damage at zero skill cost.
- **Backward order with `prose_kl`:** Always call `task_loss.backward()` **first**, then run the `prose_kl` forward/backward separately (halves peak VRAM and keeps wrapper hooks clean).
- **Speed & Architecture:**
  - `Qwen2.5-3B` 4-bit NF4: `360` steps (`bs=8`, `lr=1.5e-3`, cosine, `T=3` math / `T=2` code / `T=1` safety).
  - `Ouro-2.6B` native 4-pass (`z_base`, `4.70 MB` FP16): `400` steps (`bs=8`, `lr=1.5e-3`, `prose_kl=1.0`) → `~3.5–5.8 min` on L40S (`~$0.15`), hits **`83–84%` GSM8K** (`3.16×` faster & `2.47×` less VRAM than LoRA).
- **Compression:** Always pack finished cartridges to binary `.hstream` (`S2_K`: `H64 + GPTQ + 64-flip`) via `experiment_hydrastream_network_streaming.serialize_cartridge_hstream`: **`6.8–7.2×` smaller** (`668 KB` Ouro / `953 KB` Qwen3B, `0.0` roundtrip error, `10–17 ms` GPU unpack).
- **Topology rule (if carving):** Always keep early-core injection (`L18` on Qwen3B) rather than late-core writers (`L26–28`); `L17→L18` alone reaches `380.5 KB` (`17×`).

### B. Shared-Read Pure GRPO & `SFT → GRPO`
- **Shared-Read (`capture_ref_and_read_half` + `run_hydrastream_write_half_hidden`):**
  - Because `HydraStream` Read Passes (`0..1`) are strictly acyclic and frozen, run them ONCE under `torch.no_grad()` and backprop ONLY through Write Passes (`2..3`).
  - Delivers **`2.71×–3.47×` faster policy updates** (`~23s` for 200 rollouts!) and **`1.94×` less VRAM** than LoRA GRPO.
- **Recommended Recipe (`SFT → GRPO`, DeepSeek-R1 style):**
  1. Run SFT first (`~4 min` → `83–84%`).
  2. Warm-start GRPO from the SFT checkpoint with gentle `lr=1e-4` and **KL anchored to the SFT policy (`ref_bus=sft_bus`, `kl_beta=0.04`)** so GRPO focuses on hard problems without forgetting SFT format.
  3. For Pure GRPO (no teacher): use `lr=3e-4`, `kl_beta=0.04` to base, `G=4`, `mu_epochs=2`.
- **Rollout bottleneck & VRAM saturation rule:** `95%+` of GRPO wall-clock is token-by-token generation (`use_cache=False` on `Ouro`). For speed runs (not VRAM-comparison benchmarks), fill **`75–85%` of GPU VRAM** during rollout generation (`prompts_per_batch=8–16` → `32–64` parallel rollouts on 48 GB L40S, cutting rollout wall-clock `3–4×`), then run policy updates in micro-batches of 8 to keep gradient dynamics identical. For `SFT → GRPO`, keep it short (`~80` rollouts) with low decaying LR (`3e-5`–`1e-4`), since `25` noisy 2-prompt batches at constant `1e-4` drifted `83% → 80%`. Use Per-Pass `DynamicCache` + `neg_entropy` early-exit (`H <= 0.73`, `1.80×`) only after matching `Ouro`'s per-pass gate.

---

## 3. `HydraStream-2D` From-Scratch Pre-Training (`Width × Depth`)

- **Initialization:** Always scale residual output projections (`o_proj`, `down_core`, `down_side`) by `0.02 / sqrt(2 * n_layers * n_loops)` to prevent BF16 overflow across `T=4` loops.
- **2-Stage Depth Curriculum + Cooldown-Only Recipe (critical!):**
  1. **Main Pre-training (`90%` of tokens) with Depth Curriculum (`T=1 (35%) → T=2 (35%) → T=4 (30%)`):** Train at `100%` width with `LigerRMSNorm + LigerFusedLinearCrossEntropyLoss + torch.compile + fused AdamW`. Growing `T=1→2→4` delivers **`1.75×` higher wall-clock throughput** (`43.8%` fewer loop-steps), **better convergence (`-31.3` PPL at equal tokens / `-106` PPL at equal GPU time on 42M)**, and **`+12–17 pts` higher draft acceptance `α`** vs flat `T=4`. **DO NOT** enable Draft-Alignment KL from step 1 (causes `+36` PPL convergence penalty).
  2. **Final Cooldown (`5–10%` of tokens, cosine LR decay `1.5e-4 → 1.5e-5`):** Enable multi-width (`100/75/50%`) + **Top-64 Draft-Alignment KL (`100% T=4 → 50% T=1`, `λ=0.35–0.70`)**. Never compute full-vocab `F.kl_div` (causes OOM); Top-64 uses `~1 MB`, adds `0` PPL loss (`+0.10`), improves `50% T=1` draft by `-6.8` PPL, and lifts `3B` lossless self-speculative decode to **`2.00–2.06×` (`70.7–72.7 tok/s`)**.
- **Reference Budgets (`2.7B` effective `9L×T=4` on H100):**
  - **Flat `T=4` (`29,083 tok/s`):** `10B` tokens = `~13.4 h` (`~$375`); `54B` Chinchilla = `~3.0 d` on `8× H100` (`~$2,020`).
  - **With Depth Curriculum `T=1→2→4` (`~50.8k tok/s` proj, `1.75×`):** `10B` tokens = `~7.7 h` (`~$215`); `54B` Chinchilla = `~1.7 d` on `8× H100` (`~$1,150`).
