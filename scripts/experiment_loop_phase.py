"""EXPERIMENTAL: is there a "phase" in the looped core, and can aligning it help? (no training)

Cartridge: the saved z_math z-Transformer of experiment_qwen3b_modular_z_transformers.py (Qwen/Qwen2.5-3B BASE in
4-bit NF4, core L18..29 looped, trained at T=3, max_passes=4). Its per-pass projection pass_projs[p] is indexed by
min(p, 3): slots 0-2 were trained, slot 3 never was (zero init), and every pass >= 3 reuses it.

Hypotheses for "T past the trained count gets worse":
  phase   the loop learned a cycle of length 3; T = 6, 9 re-align (minima at multiples of 3)
  slot    passes >= 3 run an untrained projection slot; damage grows with the number of such passes
Arms, T = 1..9 (all variants are identical for T <= 3):
  as_is         slot min(p, 3)                         (what the code does)
  cyclic        slot p mod 3                            (re-uses the trained slots in rhythm)
  last_trained  slot min(p, 2)                          (no untrained slot)
  damp          as_is, but passes >= 3 only move the core output half way: h_p <- h_{p-1} + 0.5 (h_p - h_{p-1})
                ("phase alignment" in the sense of a damped fixed-point iteration)
Measured, teacher forced (no generation): NLL of the gold GSM8K answers (test rows 48..127, the cartridge's own test
rows, prompt format of training) and prose perplexity (Alpaca outputs 300..339, as in the original run).
Phase telemetry from the core's last block, every pass, valid tokens only: update d_p = h_p - h_{p-1};
cos(d_p, d_{p-k}) for k = 1, 2, 3 (negative = successive passes cancel; a period-3 cycle shows k=3 >> k=1) and
|d_p| / |d_1|.

  python scripts/experiment_loop_phase.py --ckpt Z_MATH.pt --out R.json [--n-gsm 80 --max-t 9 --smoke]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import experiment_qwen3b_base_to_editformer as b2e  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402
import experiment_qwen3b_side_transformer_loop as st  # noqa: E402
import experiment_qwen3b_split_depth_loop_tsweep as ts  # noqa: E402

READ, CORE, WRITE = [0, 5, 11, 17], (18, 30), [18, 20, 22, 24, 26, 28]
T_TRAIN = 3
BETA = 0.5


def slot_fn(variant: str, n_slots: int):
    if variant == "cyclic":
        return lambda p: p % T_TRAIN
    if variant == "last_trained":
        return lambda p: min(p, T_TRAIN - 1)
    return lambda p: min(p, n_slots - 1)


class Probe:
    """Wraps wrapper._run_orig_block: records the core's last-block output per pass; optional damping."""

    def __init__(self, wrap, damp_from: int | None):
        self.w, self.damp_from = wrap, damp_from
        self.orig = wrap._run_orig_block
        self.h: list[torch.Tensor] = []
        wrap._run_orig_block = self.run

    def run(self, ci, args, kwargs, h_in, *, allow_ckpt):
        out = self.orig(ci, args, kwargs, h_in, allow_ckpt=allow_ckpt)
        if ci != self.w.n_core - 1:
            return out
        p = self.w._current_pass
        if p == 0:
            self.h = []
        h = ts._extract_hidden(out)
        if self.damp_from is not None and p >= self.damp_from and self.h:
            prev = self.h[-1]
            h = (prev.float() + BETA * (h.float() - prev.float())).to(h.dtype)
            out = ts._replace_hidden(out, h)
        self.h.append(h.detach())
        return out


def phase_stats(hs: list[torch.Tensor], mask: torch.Tensor) -> dict:
    """hs: per-pass [B, L, D]; mask [B, L] valid tokens."""
    if len(hs) < 2:
        return {}
    m = mask.bool()
    d = [(hs[p].float() - hs[p - 1].float())[m] for p in range(1, len(hs))]  # d[i] is the update of pass i+1
    out = {"norm_ratio": [], "cos_lag1": [], "cos_lag2": [], "cos_lag3": []}
    n1 = d[0].norm(dim=-1).clamp_min(1e-6)
    for i in range(len(d)):
        out["norm_ratio"].append(float((d[i].norm(dim=-1) / n1).mean()))
        for k in (1, 2, 3):
            out[f"cos_lag{k}"].append(float(F.cosine_similarity(d[i], d[i - k], dim=-1).mean()) if i - k >= 0 else None)
    return out


@torch.no_grad()
def answer_nll(model, tok, prompts, answers, bs, probe=None) -> tuple[float, list[dict]]:
    dev = next(model.parameters()).device
    tot, n, stats = 0.0, 0, []
    for s in range(0, len(prompts), bs):
        rows = [(b2e._encode_base(tok, p)[:192], tok(a, add_special_tokens=False).input_ids[:192])
                for p, a in zip(prompts[s:s + bs], answers[s:s + bs])]
        L = max(len(pi) + len(ai) for pi, ai in rows)
        inp = torch.full((len(rows), L), tok.pad_token_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(rows), L), dtype=torch.long, device=dev)
        tgt = torch.zeros((len(rows), L - 1), dtype=torch.bool, device=dev)
        for j, (pi, ai) in enumerate(rows):
            seq = pi + ai
            inp[j, :len(seq)] = torch.tensor(seq, device=dev)
            att[j, :len(seq)] = 1
            tgt[j, len(pi) - 1:len(seq) - 1] = True
        logits = model(input_ids=inp[:, :-1], attention_mask=att[:, :-1], use_cache=False).logits
        lp = F.cross_entropy(logits[tgt].float(), inp[:, 1:][tgt], reduction="sum")
        tot += float(lp)
        n += int(tgt.sum())
        if probe is not None and len(probe.h) >= 2:
            stats.append(phase_stats(probe.h, att[:, :-1]))
    return tot / max(n, 1), stats


def mean_stats(stats: list[dict]) -> dict:
    if not stats or not stats[0]:
        return {}
    out = {}
    for k in stats[0]:
        cols = list(zip(*[s[k] for s in stats]))
        out[k] = [None if any(v is None for v in c) else round(float(np.mean(c)), 4) for c in cols]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-gsm", type=int, default=80)
    ap.add_argument("--max-t", type=int, default=9)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gen", default="as_is:1,as_is:2,as_is:3,as_is:4,as_is:6,as_is:9,cyclic:6,damp:6",
                    help="variant:T pairs that also get greedy GSM8K accuracy (256 new tokens)")
    a = ap.parse_args()
    t0 = time.time()
    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    n_gsm = 8 if a.smoke else a.n_gsm
    max_t = min(a.max_t, 5) if a.smoke else a.max_t
    df = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    gsm_q = [str(x) for x in df["question"][48:48 + n_gsm]]
    gsm_a = [str(x) for x in df["answer"][48:48 + n_gsm]]
    gsm_gold = [zs._extract_gsm8k_num(x) for x in gsm_a]
    gen_set = {(v, int(t)) for v, t in (x.split(":") for x in a.gen.split(",") if x)}
    alp = load_dataset("tatsu-lab/alpaca", split="train[:1200]")
    alp_out = [str(r["output"]).strip() for r in alp if len(str(r["output"]).strip()) > 20]
    prose = alp_out[300:340][: (8 if a.smoke else 40)]

    tok = AutoTokenizer.from_pretrained(a.base_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(a.base_model, quantization_config=q, device_map="auto").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    bus = st.SideTransformerLoopedBus(int(model.config.hidden_size), READ, CORE[0], CORE[1], WRITE, max_passes=4,
                                      d_side=128, n_side_layers=2, n_heads=4, d_ff=256).to(dev)
    bus.load_state_dict(torch.load(a.ckpt, map_location=dev))
    bus.eval()
    n_slots = len(bus.pass_projs)
    slot_norms = [round(float(pp.weight.float().norm()), 4) for pp in bus.pass_projs]
    print(f"loaded cartridge; pass_proj weight norms {slot_norms} ({time.time() - t0:.0f}s)", flush=True)
    orig_pass = bus.pass_z_capped

    base_nll, _ = answer_nll(model, tok, gsm_q, gsm_a, a.bs)
    base_ppl = b2e._eval_base_ppl(model, tok, prose)
    res = {"base_model": a.base_model, "ckpt": a.ckpt, "n_gsm": n_gsm, "n_prose": len(prose), "T_train": T_TRAIN,
           "beta": BETA, "pass_proj_norms": slot_norms, "base_z0": {"gsm_nll": round(base_nll, 4),
                                                                      "prose_ppl": base_ppl}, "runs": {}}
    print(f"[base_z0] gsm_nll {base_nll:.4f} prose_ppl {base_ppl}", flush=True)
    for variant in ("as_is", "cyclic", "last_trained", "damp"):
        f = slot_fn(variant, n_slots)

        def pz(z, pass_idx, f=f):
            zp = z + bus.pass_projs[f(pass_idx)](z)
            return bus.z_cap * torch.tanh(zp / bus.z_cap)

        bus.pass_z_capped = pz
        for T in range(1, max_t + 1):
            if variant != "as_is" and T <= T_TRAIN:
                continue
            with st.SideTransformerLoopedWrapper(model, bus, n_loops=T, grad_ckpt=False) as wrap:
                probe = Probe(wrap, T_TRAIN if variant == "damp" else None)
                nll, stats = answer_nll(model, tok, gsm_q, gsm_a, a.bs, probe)
                ppl = b2e._eval_base_ppl(model, tok, prose)
                acc = None
                if (variant, T) in gen_set:
                    outs = b2e._gen_base(model, tok, gsm_q, 16 if a.smoke else 256, 32)
                    acc = round(float(np.mean([zs._extract_gsm8k_num(o) == g for o, g in zip(outs, gsm_gold)])), 4)
            r = {"gsm_acc": acc, "gsm_nll": round(nll, 4), "gsm_ppl": round(math.exp(nll), 4), "prose_ppl": ppl,
                 "phase": mean_stats(stats)}
            res["runs"][f"{variant}_T{T}"] = r
            ph = r["phase"]
            print(f"[{variant} T={T}] acc {r['gsm_acc']} gsm_nll {nll:.4f} prose_ppl {ppl} cos_lag1 {ph.get('cos_lag1')} "
                  f"cos_lag3 {ph.get('cos_lag3')} ({time.time() - t0:.0f}s)", flush=True)
            Path(a.out).write_text(json.dumps(res, indent=1))
        bus.pass_z_capped = orig_pass
    res["elapsed_s"] = round(time.time() - t0)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
