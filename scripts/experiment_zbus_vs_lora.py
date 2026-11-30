"""EXPERIMENTAL: is the z bus better than a plain LoRA with the same data, steps and size? (Qwen2.5-3B BASE, GSM8K)

Follow-up of the loop phase test (the z_math cartridge gets 61.3% at T=1, so the loop is not what helps). Arms, all
on the frozen 4-bit NF4 Qwen/Qwen2.5-3B BASE, trained on the same 1,500 GSM8K train pairs as z_math
(experiment_qwen3b_modular_z_transformers.py), 360 steps, batch 8 (micro 4), answers cut at 192 tokens, seed 101,
warmup + cosine schedule to 10%, AdamW wd 0.02, grad clip 1.0 (the z_math recipe):
  base        no training
  zbus_T1     fresh Side-Transformer z bus (6.32 MB fp16), T=1, lr 1.5e-3 (its own recipe, st._train_arm)
  zbus_T3     same, trained and evaluated with the core L18..29 looped T=3 times (the z_math setting)
  zbus_T1_kl1 / zbus_T1_kl03   zbus_T1 plus a prose guard (--reg): every step also takes 4 Alpaca outputs (not the
              40 eval ones, 128 tokens) and adds lambda * KL(base || bus) on them (base = same model, z off), lambda 1
              or 0.3. Asks whether LoRA-style "do not touch normal text" can be trained into the cartridge.
  lora_r2     LoRA rank 2 on every linear of every block (q k v o gate up down), alpha 4 (scale 2), lr 5e-4,
              about the bus's size
  lora_r8     same at rank 8 (optional, --r8), the common default
Eval (same rows as z_math): greedy GSM8K accuracy on test rows 48..127 (256 new tokens, chat-style prompt of
training), prose perplexity (Alpaca outputs 300..339; damage to plain language modelling).
Neither arm's learning rate was tuned here.

  python scripts/experiment_zbus_vs_lora.py --out R.json --ckpt-dir D [--smoke] [--r8] [--reg]
Multi-seed guard check (notebooks/zbus_guard_seeds_colab.ipynb): --seed S --n-test 200
  --only base,zbus_T1_kl0,zbus_T1_kl03,zbus_T1_kl1  (kl0 = guarded recipe with lambda 0: same data order, no guard)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import experiment_qwen3b_base_to_editformer as b2e  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402
import experiment_qwen3b_side_transformer_loop as st  # noqa: E402

READ, CORE, WRITE = [0, 5, 11, 17], (18, 30), [18, 20, 22, 24, 26, 28]
SEED = 101


class LoRA:
    """Hook-based LoRA on every nn.Linear inside model.model.layers (works on bitsandbytes Linear4bit)."""

    def __init__(self, model, r: int, alpha: float, dev):
        self.r, self.scale = r, alpha / r
        self.mods, self.params, self.handles = [], [], []
        g = torch.Generator().manual_seed(SEED)
        for name, m in model.model.layers.named_modules():
            if isinstance(m, nn.Linear):
                A = nn.Parameter((torch.randn(r, m.in_features, generator=g) / math.sqrt(m.in_features)).to(dev))
                B = nn.Parameter(torch.zeros(m.out_features, r, device=dev))
                self.mods.append((m, A, B))
                self.params += [A, B]

    def size_mb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.params) * 2 / 2 ** 20, 3)

    def __enter__(self):
        for m, A, B in self.mods:
            def hook(_m, inp, out, A=A, B=B):
                x = inp[0]
                return out + (self.scale * F.linear(F.linear(x.to(A.dtype), A), B)).to(out.dtype)
            self.handles.append(m.register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []


def train_lora(model, tok, lora: LoRA, pairs, steps, bs, lr, max_ans_tok=192, tag="lora") -> dict:
    """Same loop as st._train_arm (data, sampling, micro-batching, schedule, clip), LoRA params instead of a bus."""
    dev = next(model.parameters()).device
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_tail = [im_end] if isinstance(im_end, int) and im_end >= 0 else [tok.eos_token_id]
    tok_pairs = []
    for p, a in pairs:
        pi = b2e._encode_base(tok, p)[:192]
        ai = tok(a, add_special_tokens=False).input_ids[:max_ans_tok] + eos_tail
        if len(ai) >= 2:
            tok_pairs.append((pi, ai))
    opt = torch.optim.AdamW(lora.params, lr=lr, weight_decay=0.02)
    warmup = min(30, max(1, steps // 10))

    def lam(s: int) -> float:
        if s < warmup:
            return float(s + 1) / warmup
        prog = float(s - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    micro = 4 if max_ans_tok > 96 else bs
    n_micro = max(1, (bs + micro - 1) // micro)
    losses, t0 = [], time.time()
    with lora:
        for step in range(1, steps + 1):
            chunk_all = rng.choices(tok_pairs, k=bs)
            opt.zero_grad(set_to_none=True)
            sl = 0.0
            for mi in range(n_micro):
                chunk = chunk_all[mi * micro:(mi + 1) * micro]
                L = max(len(pi) + len(ai) for pi, ai in chunk)
                inp = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long, device=dev)
                att = torch.zeros((len(chunk), L), dtype=torch.long, device=dev)
                mask = torch.zeros((len(chunk), L - 1), dtype=torch.bool, device=dev)
                for j, (pi, ai) in enumerate(chunk):
                    seq = pi + ai
                    inp[j, :len(seq)] = torch.tensor(seq, device=dev)
                    att[j, :len(seq)] = 1
                    mask[j, len(pi) - 1:len(seq) - 1] = True
                logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
                loss = F.cross_entropy(logits[:, :-1][mask], inp[:, 1:][mask]) / n_micro
                loss.backward()
                sl += float(loss.item())
            torch.nn.utils.clip_grad_norm_(lora.params, 1.0)
            opt.step()
            sched.step()
            losses.append(sl)
            if step in (1, steps // 2, steps) or step % 60 == 0:
                print(f"  [{tag}] step {step}/{steps} loss={sl:.4f} ({time.time() - t0:.1f}s)", flush=True)
    return {"final_loss": round(float(np.mean(losses[-20:])), 4), "train_s": round(time.time() - t0, 1),
            "size_mb_fp16": lora.size_mb_fp16(), "n_train_pairs": len(tok_pairs)}


def train_bus_reg(model, tok, bus, pairs, prose_pool, steps, bs, lr, lam, tag, max_ans_tok=192) -> dict:
    """st._train_arm (T=1) plus lam * KL(base || bus) on a prose micro-batch each step (base = z_scale 0)."""
    dev = next(model.parameters()).device
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_tail = [im_end] if isinstance(im_end, int) and im_end >= 0 else [tok.eos_token_id]
    tok_pairs = []
    for p, a in pairs:
        pi = b2e._encode_base(tok, p)[:192]
        ai = tok(a, add_special_tokens=False).input_ids[:max_ans_tok] + eos_tail
        if len(ai) >= 2:
            tok_pairs.append((pi, ai))
    prose_ids = [x for x in (tok(t, add_special_tokens=False).input_ids[:128] for t in prose_pool) if len(x) >= 16]
    loop_ids = {id(q) for q in bus.loopres.parameters()}
    opt = torch.optim.AdamW([{"params": [q for q in bus.parameters() if id(q) not in loop_ids], "lr": lr},
                             {"params": list(bus.loopres.parameters()), "lr": lr * 5.0}], weight_decay=0.02)
    warmup = min(30, max(1, steps // 10))

    def lam_fn(s_: int) -> float:
        if s_ < warmup:
            return float(s_ + 1) / warmup
        prog = float(s_ - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam_fn)
    micro = 4
    n_micro = max(1, (bs + micro - 1) // micro)
    bus.train()
    ce_l, kl_l, t0 = [], [], time.time()
    with st.SideTransformerLoopedWrapper(model, bus, n_loops=1, grad_ckpt=False) as wrap:
        for step in range(1, steps + 1):
            chunk_all = rng.choices(tok_pairs, k=bs)
            opt.zero_grad(set_to_none=True)
            sce = 0.0
            for mi in range(n_micro):
                chunk = chunk_all[mi * micro:(mi + 1) * micro]
                L = max(len(pi) + len(ai) for pi, ai in chunk)
                inp = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long, device=dev)
                att = torch.zeros((len(chunk), L), dtype=torch.long, device=dev)
                mask = torch.zeros((len(chunk), L - 1), dtype=torch.bool, device=dev)
                for j, (pi, ai) in enumerate(chunk):
                    seq = pi + ai
                    inp[j, :len(seq)] = torch.tensor(seq, device=dev)
                    att[j, :len(seq)] = 1
                    mask[j, len(pi) - 1:len(seq) - 1] = True
                logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
                loss = F.cross_entropy(logits[:, :-1][mask], inp[:, 1:][mask]) / n_micro
                loss.backward()
                sce += float(loss.item())
            pr = rng.sample(prose_ids, micro)
            L = max(map(len, pr))
            inp = torch.full((len(pr), L), tok.pad_token_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(pr), L), dtype=torch.long, device=dev)
            for j, x in enumerate(pr):
                inp[j, :len(x)] = torch.tensor(x, device=dev)
                att[j, :len(x)] = 1
            m = att.bool()
            wrap.z_scale = 0.0
            with torch.no_grad():
                base_lp = torch.log_softmax(model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()[m], -1)
            wrap.z_scale = 1.0
            with torch.set_grad_enabled(lam > 0):  # lam 0: same data order as the guarded arms, KL only logged
                bus_lp = torch.log_softmax(model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()[m], -1)
                kl = (base_lp.exp() * (base_lp - bus_lp)).sum(-1).mean()
            if lam > 0:
                (lam * kl).backward()
            torch.nn.utils.clip_grad_norm_(bus.parameters(), 1.0)
            opt.step()
            sched.step()
            ce_l.append(sce)
            kl_l.append(float(kl.item()))
            if step in (1, steps // 2, steps) or step % 60 == 0:
                print(f"  [{tag}] step {step}/{steps} ce={sce:.4f} kl={kl_l[-1]:.4f} ({time.time() - t0:.1f}s)", flush=True)
    bus.eval()
    return {"final_loss": round(float(np.mean(ce_l[-20:])), 4), "final_prose_kl": round(float(np.mean(kl_l[-20:])), 5),
            "train_s": round(time.time() - t0, 1), "size_mb_fp16": bus.size_mb_fp16(), "lambda": lam,
            "n_train_pairs": len(tok_pairs), "n_prose_pool": len(prose_ids)}


@torch.no_grad()
def evaluate(model, tok, gsm_q, gsm_gold, prose, max_new) -> dict:
    t0 = time.time()
    outs = b2e._gen_base(model, tok, gsm_q, max_new, 32)
    hits = [zs._extract_gsm8k_num(o) == g for o, g in zip(outs, gsm_gold)]
    return {"gsm_acc": round(float(np.mean(hits)), 4), "gsm_hits": [int(h) for h in hits],
            "prose_ppl": b2e._eval_base_ppl(model, tok, prose), "eval_s": round(time.time() - t0, 1),
            "examples": [o[:200] for o in outs[:2]]}


def paired(a, b, n=4000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(0)
    d = [float((a[i] - b[i]).mean()) for i in (rng.integers(0, len(a), len(a)) for _ in range(n))]
    return {"diff": round(float((a - b).mean()), 4), "ci95": [round(float(np.percentile(d, 2.5)), 4),
                                                              round(float(np.percentile(d, 97.5)), 4)],
            "wins": int(((a == 1) & (b == 0)).sum()), "losses": int(((a == 0) & (b == 1)).sum())}


def main() -> None:
    global SEED
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--r8", action="store_true")
    ap.add_argument("--reg", action="store_true", help="add the KL prose-guard bus arms")
    ap.add_argument("--seed", type=int, default=SEED, help="training seed (data order + init); default 101")
    ap.add_argument("--n-test", type=int, default=80, help="GSM8K test problems (rows 48..48+n)")
    ap.add_argument("--only", default="", help="comma list of arms to run (default: the classic set); "
                    "zbus_T1_kl<lam> with lam in {0, 03, 1} uses the guarded recipe, kl0 = same data order, no guard")
    a = ap.parse_args()
    SEED = a.seed
    only = [x for x in a.only.split(",") if x]
    t0 = time.time()
    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    ck = Path(a.ckpt_dir)
    ck.mkdir(parents=True, exist_ok=True)
    steps = 6 if a.smoke else 360
    n_te = 8 if a.smoke else a.n_test
    max_new = 16 if a.smoke else 256
    g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset"))
    g_tr = g_tr.sample(frac=1.0, random_state=42).reset_index(drop=True)
    g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
    g_te = g_te.sample(frac=1.0, random_state=42).reset_index(drop=True)
    pairs = list(zip([str(x) for x in g_tr["question"][:1500]], [str(x) for x in g_tr["answer"][:1500]]))
    gsm_q = [str(x) for x in g_te["question"][48:48 + n_te]]
    gsm_gold = [zs._extract_gsm8k_num(str(x)) for x in g_te["answer"][48:48 + n_te]]
    alp = load_dataset("tatsu-lab/alpaca", split="train[:1200]")
    alp_out = [str(r["output"]).strip() for r in alp if len(str(r["output"]).strip()) > 20]
    prose = alp_out[300:340]
    prose_pool = alp_out[:300] + alp_out[340:]  # never the eval texts

    tok = AutoTokenizer.from_pretrained(a.base_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(a.base_model, quantization_config=qc, device_map="auto").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device

    res = {"base_model": a.base_model, "seed": SEED, "steps": steps, "n_test": n_te, "n_train_pairs": len(pairs), "arms": {}}

    def done(name: str):
        f = ck / f"{name}.json"
        return json.loads(f.read_text()) if f.exists() else None

    def save(name: str, r: dict):
        (ck / f"{name}.json").write_text(json.dumps(r))
        res["arms"][name] = r
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(f"[{name}] acc {r['eval']['gsm_acc']} prose_ppl {r['eval']['prose_ppl']} "
              f"train {r.get('train', {})} ({time.time() - t0:.0f}s)", flush=True)

    def want(name: str) -> bool:
        return name in only if only else True

    if not want("base"):
        pass
    elif (r := done("base")) is None:
        save("base", {"eval": evaluate(model, tok, gsm_q, gsm_gold, prose, max_new)})
    else:
        res["arms"]["base"] = r

    for T in (1, 3):
        if not want(f"zbus_T{T}"):
            continue
        nm = f"zbus_T{T}"
        if (r := done(nm)) is not None:
            res["arms"][nm] = r
            continue
        torch.manual_seed(SEED)
        bus = st.SideTransformerLoopedBus(int(model.config.hidden_size), READ, CORE[0], CORE[1], WRITE, max_passes=4,
                                          d_side=128, n_side_layers=2, n_heads=4, d_ff=256).to(dev)
        tr = st._train_arm(model, tok, bus, st.SideTransformerLoopedWrapper, T, pairs, steps=steps, bs=8, lr=1.5e-3,
                           tag=nm, seed=SEED, max_ans_tok=192, cosine_lr=True,
                           prose_kl=0.0)  # the unguarded control arm
        bus.eval()
        with st.SideTransformerLoopedWrapper(model, bus, n_loops=T, grad_ckpt=False):
            ev = evaluate(model, tok, gsm_q, gsm_gold, prose, max_new)
        save(nm, {"train": tr, "eval": ev})
        del bus
        torch.cuda.empty_cache()

    for rank in ([2, 8] if a.r8 else [2]):
        nm = f"lora_r{rank}"
        if not want(nm):
            continue
        if (r := done(nm)) is not None:
            res["arms"][nm] = r
            continue
        lora = LoRA(model, rank, 2.0 * rank, dev)
        tr = train_lora(model, tok, lora, pairs, steps, 8, 5e-4, tag=nm)
        with lora:
            ev = evaluate(model, tok, gsm_q, gsm_gold, prose, max_new)
        save(nm, {"train": tr, "eval": ev})
        del lora
        torch.cuda.empty_cache()

    reg_arms = ((1.0, "zbus_T1_kl1"), (0.3, "zbus_T1_kl03"))
    if only:
        reg_arms = [(lm, nm) for lm, nm in ((0.0, "zbus_T1_kl0"), (0.3, "zbus_T1_kl03"), (1.0, "zbus_T1_kl1"))
                    if nm in only]
    if a.reg or only:
        for lam, nm in reg_arms:
            if (r := done(nm)) is not None:
                res["arms"][nm] = r
                continue
            torch.manual_seed(SEED)
            bus = st.SideTransformerLoopedBus(int(model.config.hidden_size), READ, CORE[0], CORE[1], WRITE,
                                              max_passes=4, d_side=128, n_side_layers=2, n_heads=4, d_ff=256).to(dev)
            tr = train_bus_reg(model, tok, bus, pairs, prose_pool, steps, 8, 1.5e-3, lam, nm)
            with st.SideTransformerLoopedWrapper(model, bus, n_loops=1, grad_ckpt=False):
                ev = evaluate(model, tok, gsm_q, gsm_gold, prose, max_new)
            save(nm, {"train": tr, "eval": ev})
            del bus
            torch.cuda.empty_cache()

    A = res["arms"]
    res["paired"] = {f"{x}_vs_{y}": paired(A[x]["eval"]["gsm_hits"], A[y]["eval"]["gsm_hits"])
                     for x, y in [("zbus_T1_kl03", "zbus_T1_kl0"), ("zbus_T1_kl1", "zbus_T1_kl0"),
                                  ("zbus_T1_kl03", "zbus_T1_kl1")] +  [("zbus_T1", "base"), ("zbus_T1", "lora_r2"), ("lora_r2", "base"),
                                   ("zbus_T3", "lora_r2"), ("zbus_T3", "zbus_T1"), ("zbus_T3", "base")]
                     + ([("zbus_T1", "lora_r8"), ("lora_r8", "lora_r2")] if "lora_r8" in A else [])
                     + [(x, y) for x in ("zbus_T1_kl1", "zbus_T1_kl03") for y in ("zbus_T1", "lora_r2")]
                     if x in A and y in A}
    res["elapsed_s"] = round(time.time() - t0)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["paired"], indent=1))


if __name__ == "__main__":
    main()
