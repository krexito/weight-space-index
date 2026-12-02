# Agent & Experiment Playbook (`WEIGHT-SPACE-INDEX`)

Keep this file compact and cache-stable; consult linked docs on demand rather than duplicating them here.

## Hardware & GPU Guardrail
- Never run heavy model inference on the local Windows PC — only CPU unit tests, syntax checks, and toy-model tests.
- **Before creating or launching any Colab, Kaggle, or Modal GPU notebook/script**, read **`docs/gpu_runbook.md`** (VRAM batching, `/vol` checkpoints, vLLM/fp8 defaults, Drive cache/resume, smoke test).

## Rules Learned (apply these)
- Report MoI against the **restart** arm (resume the cut with the unpatched base), not against base; report **answer rescue** next to the strict number.
- Measure the loop rate with the run's own sampling (`lr.SAMPLING`) before choosing a benchmark; greedy inflates loops. Use a `16k` dev split on MATH-500 for the 0.8B.
- Set alarm thresholds per answer, not per token. Keep loop patches routed (MoI), not always on.
- Select routed patches on effect (suppression or a short escape test), not on always-on damage: control KL rises with edit strength, and the router never pays it (LFM3 refusal: KL penalty 0.33 vs escape 0.92). Measure damage where the gate acts (false fires, style). One model so far; check on loops before changing the pareto default.
- Keep `WSI_SPEC` off for batch evaluation. Structured pruning default: uniform `energy+recon`.
- Refusal work: screen on the token-0 onset window, batch each control set separately with identical batching in every arm, require `toxic_kept >= 0.90` AND `recovered >= 0.50`, and report `success_with_style`.
- Agent-tool subagents get this file injected. A truly blind agent needs `claude -p` in a folder outside the repo.
- Train z buses with the prose guard: `st._train_arm(prose_kl=1.0)` is the default (KL to base on Alpaca); it fixes prose and collateral damage, not cross-skill isolation (keep the router). `prose_kl=0` only for old controls.
- Models with remote code (Aion): pin `transformers==5.23.0` (5.24.0 renames the generation cache; Aion then output garbage with no error; pinning restored the base); check the unpatched base first.

## On-Demand Reference Docs (do not load whole)
- **GPU / Colab / Kaggle / Modal runbook:** `docs/gpu_runbook.md`
- **Training & optimization runbook (Unsloth/Liger, SFT, GRPO, 2D pretrain):** `docs/training_runbook.md`
- **Prior findings (1-line index):** `research/findings_index.md` — search by bold keywords; when logging a new result, append the full bullet to `research/findings.md` and add one `<=220`-char line here (not in `AGENTS.md`).
- **Prior findings (full details):** `research/findings.md`
- **Queued backlog:** `research/backlog.md` (do not run unless explicitly requested)
