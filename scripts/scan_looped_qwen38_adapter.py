"""CPU weight scan of the sliderforthewin/Looped-Qwen3.8-27B gated_workspace adapter (no base weights needed).

Reads ckpt_*.safetensors (MLX names), reports: workspace entry state gate tanh(g_state) per (T, pass) and g_mix;
cross-pass mixer message size and (1 + delta_kappa); LoRA delta energy ||scale B diag(gate) A||_F^2 core (per pass)
vs coda (L40-51, no pass gates), per layer; how much the per-pass LoRA gates differ between slots.

  python scripts/scan_looped_qwen38_adapter.py ckpt_final.safetensors > scan.json
"""
import json
import re
import sys

import numpy as np
from safetensors.numpy import load_file

path = sys.argv[1]
w = {k: v.astype(np.float64) for k, v in load_file(path).items()}
SCALE = 32.0 / 16.0
T_CASES = {"T2": [(0, 0)], "T3": [(0, 1), (1, 0)], "T4": [(0, 2), (1, 1), (2, 0)]}
out = {}

# 1. workspace entry: how much of the previous pass's state enters the next pass (tanh(g_state)), and the gated delta
ws = {}
for T, cases in T_CASES.items():
    for p, r in cases:
        gs = w["workspace_entry.g_state_base"] + w["workspace_entry.g_state_pass"][p] + w["workspace_entry.g_state_rem"][r]
        gm = w["workspace_entry.g_mix_base"] + w["workspace_entry.g_mix_pass"][p] + w["workspace_entry.g_mix_rem"][r]
        t = np.tanh(gs)
        ws[f"{T}_pass{p + 2}"] = {"g_state_mean": round(float(t.mean()), 4), "g_state_abs_mean": round(float(np.abs(t).mean()), 4),
                                   "frac_dims_abs_gt_0.5": round(float((np.abs(t) > 0.5).mean()), 4),
                                   "g_mix_abs_mean": round(float(np.abs(gm).mean()), 5)}
B, A = w["workspace_entry.entry_b"], w["workspace_entry.entry_a"]
ws["entry_BA_fro"] = round(float(np.sqrt(((A @ A.T) * (B.T @ B)).sum())), 3)
out["workspace_entry"] = ws

# 2. cross-pass mixer per core layer: multiplier (1 + dkappa) on x, and message gamma * B A norm(m_prev)
mix = []
for i in range(16):
    pre = f"core_steps.{i}.mixer."
    Bm, Am = w[pre + "mix_b"], w[pre + "mix_a"]
    G = (Am @ Am.T) * (Bm.T @ Bm)
    ba_fro = float(np.sqrt(G.sum()))
    ba_spec = float(np.sqrt(np.linalg.eigvalsh((Am @ Am.T) @ (Bm.T @ Bm)).max()))
    row = {"layer": 24 + i, "BA_spec": round(ba_spec, 4), "BA_fro": round(ba_fro, 4)}
    for T, cases in T_CASES.items():
        for p, r in cases:
            g = w[pre + "gamma"] + w[pre + "gamma_pass"][p] + w[pre + "gamma_rem"][r]
            dk = w[pre + "delta_kappa"] + w[pre + "dkappa_pass"][p] + w[pre + "dkappa_rem"][r]
            # message size relative to |x| ~ rms 1 after norm: gamma * |BA u| for random unit-rms u (fro/sqrt(d))
            msg = float(np.abs(g).mean() * ba_fro / np.sqrt(Am.shape[1]))
            row[f"{T}_p{p + 2}"] = {"dkappa_mean": round(float(dk.mean()), 4), "gamma_abs": round(float(np.abs(g).mean()), 4),
                                    "msg_rel": round(msg, 4)}
    mix.append(row)
out["mixer"] = mix


# 3. LoRA energy: ||scale * B diag(gate) A||_F per projection; core per pass (gate per slot) vs coda (no gate)
def lora_energy(prefix, p=None, r=None):
    tot = 0.0
    for k in w:
        if k.startswith(prefix) and k.endswith(".lora_a"):
            base = k[: -len(".lora_a")]
            Aa, Bb = w[base + ".lora_a"], w[base + ".lora_b"]
            gate = np.ones(Aa.shape[0])
            if p is not None and base + ".pass_delta" in w:
                gate = 1 + w[base + ".pass_delta"][p] + w[base + ".rem_delta"][r]
            # ||S B diag(g) A||_F^2 = S^2 sum_ij g_i g_j (A A^T)_ij (B^T B)_ij  (no dense matrix)
            tot += float(SCALE ** 2 * (np.outer(gate, gate) * (Aa @ Aa.T) * (Bb.T @ Bb)).sum())
    return tot


lo = {"coda_fro2": round(lora_energy("coda."), 2)}
for T, cases in T_CASES.items():
    for p, r in cases:
        lo[f"core_{T}_p{p + 2}_fro2"] = round(lora_energy("core_steps.", p, r), 2)
lo["core_ungated_fro2"] = round(lora_energy("core_steps."), 2)
per_layer = {}
for i in range(52):
    for pre in (f"core_steps.{i - 24}.layer." if 24 <= i < 40 else None, f"coda.{i - 40}." if 40 <= i < 52 else None):
        if pre:
            per_layer[i] = round(lora_energy(pre), 3)
lo["per_layer_fro2_ungated"] = per_layer
# pass specialisation: are the pass gates different between slots?
gates = [k for k in w if k.endswith(".pass_delta")]
d01, d12, mag = [], [], []
for k in gates:
    g = w[k]
    mag.append(np.abs(g[:3]).mean())
    d01.append(np.abs(g[0] - g[1]).mean())
    d12.append(np.abs(g[1] - g[2]).mean())
lo["pass_delta_abs_mean_slots0_2"] = round(float(np.mean(mag)), 4)
lo["pass_delta_abs_slot3_6"] = round(float(np.mean([np.abs(w[k][3:]).mean() for k in gates])), 5)
lo["pass_delta_slot0_vs_1"] = round(float(np.mean(d01)), 4)
lo["pass_delta_slot1_vs_2"] = round(float(np.mean(d12)), 4)
out["lora"] = lo
print(json.dumps(out, indent=1))
