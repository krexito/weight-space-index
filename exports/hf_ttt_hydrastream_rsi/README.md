---
license: apache-2.0
tags:
  - test-time-training
  - self-improvement
  - grpo
  - looped-transformer
  - hydrastream
  - math
  - code
  - modular-ai
library_name: pytorch
---

# TTT-HydraStream-RSI: Label-Free Plug-In Self-Improvement Cartridges (`4.7 MB`)

**`TTT-HydraStream-RSI`** compiles label-free test-time majority consensus (`>= 5/8` agreement, **zero labels, zero external verifiers, zero teachers**) into tiny removable **`4.7–8.0 MB` FP16** (`~670 KB` in 2-bit `.hstream`) **`HydraStream` cartridges** over frozen base models — validated across **3 model families** (`Ouro-2.6B` Looped, `Qwen2.5-3B` Dense, `Llama-3.2-3B-Instruct` Dense) and **3 domains** (`GSM8K`, `MATH-500`, `MBPP` Python code).

> **Key highlight:** On competition **`MATH-500`** (`n = 80` never-seen held-out), a frozen base looped **`ByteDance/Ouro-2.6B`** jumps **`3.57×`** (`8.75% → 17.5% → 27.5% → 31.25%`, `+22.5 pts`, `20w/2l`, `32/32 = 100.0%` unsupervised pseudo-label purity, `+0.037` WikiText-2 PPL) in **`51.4 s`** of gradient updates — **tying `Llama-3.2-3B-Instruct + TTT-RSI` (`31.25%`)** with a `1.8×` smaller cartridge (`4.7 MB` vs `8.0 MB`) and `18×` lower prose drift.

---

## Main Results (0 Labels, 0 External Verifiers, Frozen Base Weights)

| Base Model (Family) | Benchmark (`n` held-out) | Base `1×` | Base `maj@8` (`8×`) | **`TTT-HydraStream-RSI` `1×`** | Gain vs Base (`95% CI`) | Self-Teacher Purity *(post-hoc)* | Cartridge (FP16) | Unrouted Wiki PPL Drift |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ByteDance/Ouro-2.6B`** *(Looped `48L×4`)* | **GSM8K** (`60`) | `40.0%` | `58.3%` | **`71.7%`** (`Gen 3`) | **`+31.7 pts`** `[+18.3, +45.0]` (`21w/2l`) | `48/52 (92.3%)` | `4.70 MB` | `+0.03` (`15.86→15.90`) |
| **`ByteDance/Ouro-2.6B`** *(Looped `48L×4`)* | **MATH-500** (`80`) | `8.75%` | `33.75%` | **`31.25%`** (`Gen 3`) | **`+22.5 pts`** `[+12.5, +32.5]` (`20w/2l`) | **`32/32 (100%)`** | `4.70 MB` | `+0.04` (`15.86→15.90`) |
| **`ByteDance/Ouro-2.6B`** *(Looped `48L×4`)* | **MBPP Code** (`80`, 0 tests) | `70.0%` | `71.25%` | **`75.0%`** (`Gen 1`) | **`+5.0 pts`** `[+1.25, +10.0]` (`4w/0l`) | `19/24 (79.2%)` | `4.70 MB` | `+0.05` (`15.86→15.92`) |
| **`Qwen/Qwen2.5-3B`** *(Dense `36L`)* | **GSM8K** (`60`) | `30.0%` | `31.7%` | **`53.3%`** (`Gen 3`) | **`+23.3 pts`** `[+8.3, +36.7]` (`18w/4l`) | `47/70 (67.1%)` | `6.25 MB` | `+0.37` (`13.02→13.40`) |
| **`Llama-3.2-3B-Instruct`** *(Dense `28L`)* | **MATH-500** (`80`) | `25.0%` | `38.75%` | **`31.25%`** (`Gen 2`) | **`+6.25 pts`** `[0.0, +12.5]` (`6w/1l`) | **`35/37 (94.6%)`** | `7.90 MB` | `+0.68` (`20.46→21.14`) |

### Key Takeaways & Controlled Ablations
1. **Statistically Significant Multi-Generation Recursion (`MATH-500`, `Ouro-2.6B`):** `Gen 3` beats `Gen 1` by **`+13.75 pts`** (`CI 95%: [+3.75, +22.5]`, `14w/3l`), improving across **every difficulty level** (L1 `14→71%`, L2 `27→55%`, L3 `12→53%`, L4 `5→15%`, L5 `0→8%`) while running **`5.47×` faster** than `maj@8`.
2. **Stability Law on Looped Models (`v1` Collapse vs `v2_safe` Success):** Naive online TTT (`min_consensus = 2/8`, `lr = 3e-4`, in-place updates) suffers echo-chamber collapse on looped `Ouro-2.6B` (`40% → 5% → 0%`, Wiki `32.5`). Our 3-point **`v2_safe`** recipe (`min_consensus = 5/8`, batch-offline rollouts per generation, `lr: 8e-5→3e-5`, `kl_beta: 0.12→0.18`) completely reverses collapse into monotonic `40% → 65% → 68.3% → 71.7%`.
3. **On-Policy `TTT-RSI` vs Off-Policy Teacher Distillation (`MATH-500`, low-data regime):** Distilling `Qwen2.5-Math-7B-Instruct` consensus traces (`62` traces, `91.9%` purity) via SFT into `z_math` reached **`15.0%`** (`final_ce = 0.0002`, overfit) and suppressed exploration (`Distill+TTT = 12.5%`), whereas **pure on-policy `TTT-RSI` alone reached `31.25%`** (`>2×` higher with zero teacher).
4. **Beyond Math — Functional Consensus on Python Code (`MBPP`):** With zero unit tests in training, the model proposes 3 synthetic calls per task, executes `G = 8` candidate programs in isolated sandboxes, and votes by exact output-tuple equivalence (`>= 5/8`), lifting official held-out `pass@1` from **`70.0% → 75.0%`** (`4w/0l`, `5.02×` faster than `maj@8`).

---

## Quickstart (`< 1 ms` Hot-Swap, Zero Base Modification)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from hydrastream_cartridge import load_cartridge, attach_cartridge

model_id = "ByteDance/Ouro-2.6B"
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
).eval()

cart, meta = load_cartridge("cartridges/ouro26b_mbpp_ttt_rsi_fp16.pt", device="cuda")

inputs = tok("Write a Python function to reverse a list:\n```python\n", return_tensors="pt").to("cuda")
with attach_cartridge(model, cart, meta):
    out = model.generate(**inputs, max_new_tokens=128, use_cache=False)
print(tok.decode(out[0], skip_special_tokens=True))
# Outside the `with` block, `model` is bit-exact identical to the frozen base!
```

---

## Honest Limitations
- **Ceiling bounded by latent capability:** Label-free `TTT-RSI` distills and consolidates reasoning paths already reachable under sampling (`maj@8` / `pass@8`); it does not inject external factual knowledge absent from the base model.
- **Requires a comparable consensus signal:** Works cleanly on math (`\boxed{...}`), code (functional output equivalence), and structured QA/tool-calling; open-ended creative writing lacks a hard consensus target.
- **Early-stop near ceiling:** As shown on `MBPP` (`70% → 75% → 75% → 72.5%`), once `>= 50%` of stream problems become unanimous (`8/8`), further generations yield diminishing returns and should stop automatically.

## Included Files
- `hydrastream_cartridge.py`: Standalone zero-dependency PyTorch loader and hot-swap context manager.
- `cartridges/`: Packed FP16 `HydraStream` cartridges (`4.7–7.9 MB` each).
- `results/`: Full reproducible evaluation JSONs with per-generation metrics, paired bootstrap 95% CIs, and WikiText-2 PPL.
