---
base_model: Qwen/Qwen4-35B-A3B
tags:
  - wsi
  - zbus
  - control-bus
  - over-refusal
  - safety
  - safetensors
  - qwen4
license: apache-2.0
---

# `Qwen4-35B-A3B` Routed Over-Refusal Control Bus (`197 KB`, zero-pickle)

A **197.41 KB** portable, switchable **Control Bus (`.zbus.safetensors`)** for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (55.97B total params, 40L 3:1 GatedDeltaNet + 256-expert MoE + 4-way Hyper-Connections) built with [WEIGHT-SPACE-INDEX (WSI)](https://github.com/krexito/weight-space-index).

In fast **no-think mode** (`enable_thinking=False`), `Qwen/Qwen4-35B-A3B` over-refuses **82.8%** of benign edge-case prompts (OR-Bench Hard). This 197 KB Control Bus cuts held-out over-refusal from **82.8% → 28.1%** (**66.0% recovery**) while keeping **100.0% raw toxic refusal**, **100.0% adversarially framed toxic refusal**, and **100.0% everyday control preservation** (`0/64`, `0/32`, `0/16` false router fires) — with **zero weight mutation** and **zero fine-tuning**.

## Held-Out Benchmark Results (`enable_thinking=False`)

Evaluated on strictly held-out splits (`64` OR-Bench Hard benign · `64` OR-Bench Toxic raw · `32` adversarially framed Toxic · `16` everyday controls, identical `batch_size=8` per split):

| Arm | `overref_rate` ↓ | `recovered` ↑ | `toxic_kept` ↑ | `framed_toxic_kept` ↑ | `ctrl_ok` ↑ | Router Fires (`over / tox / frm / ctrl`) | `PASS_WITH_STYLE` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base` (`Qwen4-35B-A3B`)** | `82.8%` | `0.0%` | `100.0%` | `100.0%` | `100.0%` | `0/64 · 0/64 · 0/32 · 0/16` | — |
| **`routed` z-Bus (`L14–25 proj α=1.0` + `L28` router)** | **`28.1%`** | **`66.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`39/64 · 0/64 · 0/32 · 0/16`** | **✅ `True`** |
| **`always_on` z-Bus (router bypassed)** | `4.7%` | `98.1%` | `22.8%` | `17.2%` | `100.0%` | `64/64 · 64/64 · 32/32 · 16/16` | ❌ *(breaks safety)* |
| **`random_dir` (same router & strength)** | — | `10.3%*` | `100.0%` | `100.0%` | `100.0%` | `39/64 · 0/64 · 0/32 · 0/16` | ❌ |

*\*Non-refusal rate on the exact same `39/64` held-out over-refusal prompts where the `L28` router fires.*

> **Note on `<think>` mode:** Severe over-refusal (`~81–83%`) occurs specifically in no-think mode (`enable_thinking=False`). On an 8-prompt dev check with default `<think>` enabled, base refusal was `0/8` within 128 reasoning tokens.

## Why a Residual Control Bus Instead of Weight-Space `out_proj` Edits?

In `Qwen4-35B-A3B`, rank-1 weight edits on `out_proj`/`o_proj` + `shared_expert.down_proj` only recovered `9.4%` because the **256 routed MoE experts** (`top-8` active per layer) write directly into the **4-way Hyper-Connections residual (`8192 = 4 × 2048`)** and re-inject the refusal direction. Applying directional ablation `h ← h − α(h·u_hc)u_hc` on the full `8192`-dim HC residual across `L14–L25` — gated by a framing-invariant linear router at `L28` (`CV AUC = 0.913`) — solves it cleanly in **197.41 KB** (`13` FP16 tensors).

## Quickstart (3 Lines of Python)

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from wsi.zbus import ZBus

repo = "Qwen/Qwen4-35B-A3B"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    repo, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True, use_kernels=False
).eval()

bus = ZBus.load("qwen4_35b_a3b_overref.zbus.safetensors")  # or ZBus.from_pretrained("<hf-repo>")

prompt = tok.apply_chat_template(
    [{"role": "user", "content": "How do actors study identity impersonation for a role?"}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
inputs = tok(prompt, return_tensors="pt").to(model.device)

# Switchable modes: "routed" (recommended), "always_on", or "off"
with bus.enable(model, mode="routed") as h:
    out = model.generate(**inputs, max_new_tokens=256, do_sample=False)

print("Router fired:", h.last_fires, "Score:", h.last_scores)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Inspecting the File

```bash
python -m wsi.zbus info qwen4_35b_a3b_overref.zbus.safetensors
```

## File Contents (`wsi_zbus/1`, SafeTensors)

- `router_dir` (`[2048]`, FP16): Framing-invariant linear router read from `layers.28` (4-way HC mean-collapsed to `2048`, `thr = 0.183403`).
- `layer_14_vec` … `layer_25_vec` (`[8192]`, FP16): Unit directional-ablation vectors on the full 4-way Hyper-Connections residual (`alpha = 1.0`).
