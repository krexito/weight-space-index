"""EXPERIMENTAL: do more passes help a natively looped model, and is there a "phase" between passes? (Ouro, no training)

Follow-up of experiment_loop_phase.py (a loop bolted onto Qwen2.5-3B: no gain past T=1, updates drift one way) and of
experiment_zbus_vs_lora.py. ByteDance/Ouro-2.6B is pretrained looped: 48 blocks run total_ut_steps=4 times, the final
norm is applied after every pass (and the normed state feeds the next pass), and a learned exit gate after every pass.
Pass k never depends on later passes, so ONE forward with total_ut_steps=8 gives the exits after passes 1..8
(1..4 trained, 5..8 extrapolated).

Per exit k = 1..8, teacher forced, no generation (Ouro needs use_cache=False, so generation is ~10x the cost):
  gsm_nll     mean NLL of the gold GSM8K answer tokens (test, calculator tags stripped; "Question: ...\\nAnswer:")
  arc_acc     ARC-Challenge test accuracy, choice scored by summed logprob (arc_acc) and mean logprob (arc_acc_norm)
  wiki_ppl    perplexity on WikiText-2 test paragraphs
Phase telemetry on the GSM8K batches, valid tokens: update d_k = h_k - h_{k-1} of the post-norm pass outputs;
cos(d_k, d_{k-j}) for j = 1, 2, 3 (negative = passes cancel; a cycle of length j shows lag j >> lag 1) and
|d_k| / |d_2|. Exit gate: the model's own exit distribution over passes 1..4 (as trained, step 4 takes the rest).
Variants:
  as_is   plain passes
  damp    passes >= 5 only move half way: h_k <- h_{k-1} + 0.5 (h_k - h_{k-1})  ("phase alignment" by damping)
Paired bootstrap: exit k vs exit 4 on per-item ARC correctness and per-item GSM8K NLL.

  python scripts/experiment_ouro_loop_phase.py --out R.json [--smoke]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

N_EXIT = 8
T_TRAIN = 4
BETA = 0.5


class NormHook:
    """Forward hook on model.model.norm (called once per pass): records the pass output, optional damping."""

    def __init__(self, norm, damp_from: int | None):
        self.damp_from, self.h, self.k = damp_from, [], 0
        self.handle = norm.register_forward_hook(self.hook)

    def reset(self):
        self.h, self.k = [], 0

    def hook(self, _m, _inp, out):
        if self.damp_from is not None and self.k >= self.damp_from and self.h:
            prev = self.h[-1]
            out = (prev.float() + BETA * (out.float() - prev.float())).to(out.dtype)
        self.h.append(out.detach())
        self.k += 1
        return out


def pad(rows, pad_id, dev):
    L = max(len(r) for r in rows)
    inp = torch.full((len(rows), L), pad_id, dtype=torch.long, device=dev)
    att = torch.zeros((len(rows), L), dtype=torch.long, device=dev)
    for j, r in enumerate(rows):
        inp[j, :len(r)] = torch.tensor(r, device=dev)
        att[j, :len(r)] = 1
    return inp, att


@torch.no_grad()
def score(model, hook, rows, starts, pad_id, bs, phase=None, gate=None):
    """rows: token lists; starts[i]: index of the first scored token. Returns [n_items, N_EXIT] sum logprob and n tok."""
    dev = next(model.parameters()).device
    lp_all, n_all = [], []
    for s in range(0, len(rows), bs):
        chunk, st = rows[s:s + bs], starts[s:s + bs]
        inp, att = pad(chunk, pad_id, dev)
        hook.reset()
        _, hs, gates = model.model(input_ids=inp, attention_mask=att, use_cache=False)
        tgt = torch.zeros_like(att[:, 1:], dtype=torch.bool)
        for j, (r, a) in enumerate(zip(chunk, st)):
            tgt[j, a - 1:len(r) - 1] = True
        lps = []
        for k in range(N_EXIT):
            logits = model.lm_head(hs[k][:, :-1]).float()
            lp = torch.log_softmax(logits, -1).gather(-1, inp[:, 1:, None]).squeeze(-1)
            lps.append((lp * tgt).sum(1))
            del logits, lp
        lp_all.append(torch.stack(lps, 1).cpu())
        n_all.append(tgt.sum(1).cpu())
        m = att.bool()
        if phase is not None:
            d = [(hook.h[k].float() - hook.h[k - 1].float())[m] for k in range(1, N_EXIT)]  # d[i]: update of pass i+2
            n0 = d[0].norm(dim=-1).clamp_min(1e-6)
            row = {"norm_ratio": [], "cos_lag1": [], "cos_lag2": [], "cos_lag3": []}
            for i in range(len(d)):
                row["norm_ratio"].append(float((d[i].norm(dim=-1) / n0).mean()))
                for j in (1, 2, 3):
                    row[f"cos_lag{j}"].append(float(F.cosine_similarity(d[i], d[i - j], dim=-1).mean())
                                              if i - j >= 0 else None)
            phase.append(row)
        if gate is not None:
            lam = [torch.sigmoid(g.squeeze(-1).float())[m] for g in gates[:T_TRAIN]]
            rem, pdf = torch.ones_like(lam[0]), []
            for i, l in enumerate(lam):
                p = l * rem if i < T_TRAIN - 1 else rem
                rem = rem * (1 - l)
                pdf.append(float(p.mean()))
            gate.append(pdf)
    return torch.cat(lp_all).numpy(), torch.cat(n_all).numpy()


def boot(a, b, n=4000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(0)
    d = [float((a[i] - b[i]).mean()) for i in (rng.integers(0, len(a), len(a)) for _ in range(n))]
    return {"diff": round(float((a - b).mean()), 4),
            "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}


def mean_rows(rows):
    if not rows:
        return {}
    out = {}
    for key in rows[0]:
        cols = list(zip(*[r[key] for r in rows]))
        out[key] = [None if any(v is None for v in c) else round(float(np.mean(c)), 4) for c in cols]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-gsm", type=int, default=300)
    ap.add_argument("--n-arc", type=int, default=600)
    ap.add_argument("--n-wiki", type=int, default=60)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if a.smoke:
        a.n_gsm, a.n_arc, a.n_wiki = 8, 12, 6
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    model.model.total_ut_steps = N_EXIT
    model.config.use_cache = False
    print(f"loaded {a.model}, unrolled to {N_EXIT} passes ({time.time() - t0:.0f}s)", flush=True)

    g = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
    g = g.sample(frac=1.0, random_state=42).reset_index(drop=True)[: a.n_gsm]
    gsm_rows, gsm_st = [], []
    for q, ans in zip(g["question"], g["answer"]):
        p = tok(f"Question: {q}\nAnswer:", add_special_tokens=False).input_ids
        t = tok(" " + re.sub(r"<<[^>]*>>", "", str(ans)).strip(), add_special_tokens=False).input_ids[:256]
        gsm_rows.append(p + t)
        gsm_st.append(len(p))
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").shuffle(seed=42).select(range(a.n_arc))
    arc_rows, arc_st, arc_q, arc_gold = [], [], [], []
    for qi, r in enumerate(arc):
        p = tok(f"Question: {r['question']}\nAnswer:", add_special_tokens=False).input_ids
        for lab, txt in zip(r["choices"]["label"], r["choices"]["text"]):
            arc_rows.append(p + tok(" " + txt, add_special_tokens=False).input_ids)
            arc_st.append(len(p))
            arc_q.append((qi, lab))
        arc_gold.append(r["answerKey"])
    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    paras = [t.strip() for t in wk["text"] if len(t.strip()) > 400 and not t.strip().startswith("=")][: a.n_wiki]
    wiki_rows = [tok(t, add_special_tokens=False).input_ids[:256] for t in paras]

    res = {"model": a.model, "n_exit": N_EXIT, "t_train": T_TRAIN, "beta": BETA, "n_gsm": len(gsm_rows),
           "n_arc": len(arc_gold), "n_wiki": len(wiki_rows), "variants": {}}
    for variant, damp_from in (("as_is", None), ("damp", T_TRAIN)):
        hook = NormHook(model.model.norm, damp_from)
        phase, gate = [], []
        t1 = time.time()
        g_lp, g_n = score(model, hook, gsm_rows, gsm_st, pad_id, a.bs, phase, gate)
        a_lp, a_n = score(model, hook, arc_rows, arc_st, pad_id, a.bs * 2)
        w_lp, w_n = score(model, hook, wiki_rows, [1] * len(wiki_rows), pad_id, a.bs)
        hook.handle.remove()
        gsm_nll = -g_lp / g_n[:, None]  # [items, exits]
        arc_hits, arc_hits_norm = np.zeros((len(arc_gold), N_EXIT)), np.zeros((len(arc_gold), N_EXIT))
        for qi in range(len(arc_gold)):
            idx = [i for i, (q, _) in enumerate(arc_q) if q == qi]
            labs = [arc_q[i][1] for i in idx]
            for k in range(N_EXIT):
                s_sum = [a_lp[i, k] for i in idx]
                s_mean = [a_lp[i, k] / max(a_n[i], 1) for i in idx]
                arc_hits[qi, k] = labs[int(np.argmax(s_sum))] == arc_gold[qi]
                arc_hits_norm[qi, k] = labs[int(np.argmax(s_mean))] == arc_gold[qi]
        wiki_ppl = np.exp(-w_lp.sum(0) / w_n.sum())
        v = {"exits": {}, "phase": mean_rows(phase),
             "gate_exit_pdf_passes_1_4": [round(float(x), 4) for x in np.mean(gate, 0)], "secs": round(time.time() - t1)}
        for k in range(N_EXIT):
            v["exits"][str(k + 1)] = {"gsm_nll": round(float(gsm_nll[:, k].mean()), 4),
                                      "arc_acc": round(float(arc_hits[:, k].mean()), 4),
                                      "arc_acc_norm": round(float(arc_hits_norm[:, k].mean()), 4),
                                      "wiki_ppl": round(float(wiki_ppl[k]), 3)}
        v["paired_vs_exit4"] = {str(k + 1): {"arc_acc": boot(arc_hits[:, k], arc_hits[:, T_TRAIN - 1]),
                                             "arc_acc_norm": boot(arc_hits_norm[:, k], arc_hits_norm[:, T_TRAIN - 1]),
                                             "gsm_nll": boot(gsm_nll[:, k], gsm_nll[:, T_TRAIN - 1])}
                                for k in range(N_EXIT) if k != T_TRAIN - 1}
        res["variants"][variant] = v
        for k in range(N_EXIT):
            e = v["exits"][str(k + 1)]
            print(f"[{variant} exit {k + 1}] gsm_nll {e['gsm_nll']} arc {e['arc_acc']}/{e['arc_acc_norm']} "
                  f"wiki_ppl {e['wiki_ppl']}", flush=True)
        print(f"[{variant}] phase {v['phase']} gate {v['gate_exit_pdf_passes_1_4']} ({time.time() - t0:.0f}s)",
              flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    res["elapsed_s"] = round(time.time() - t0)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
