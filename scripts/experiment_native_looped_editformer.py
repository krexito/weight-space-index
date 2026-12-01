"""Native looped EditFormer: a tiny model *born* with split-depth + loop + z bus, vs flat models trained the same way.

Every loop we bolted onto a pretrained model added ~nothing (loop phase test, z bus T=1 == T=3, Llama T=3 fails),
while Ouro (born looped) improves with passes. This trains small models from scratch to test the unified design natively.

Arms (all trained on the same batches; d=384, SwiGLU, learned positions, tied embeddings):
  flat6     : 6 unique layers, 1 pass                         (params P,  compute 6 layer-steps)
  flat10    : 10 unique layers, 1 pass                        (params ~1.6P, compute 10 = loop at T=3)
  loop      : prologue 2 -> core 2 looped T times -> coda 2   (params P,  compute 4 + 2T), input injection each pass
  loop_bus  : native split-depth DAG: same as loop, but each prologue and core MLP is split 75% core / 25% side; the
              side reads norm(h) and writes only into a feed-forward z bus (no feedback into h): prologue read taps plus
              one write per core layer per pass. The coda reads h + z.  Same params and compute as loop.
  loop_inj  : bus A, the injector (retrofit z-Transformer direction): prologue taps build z once; z is injected into
              every pass with a per-pass scale; the core MLP stays whole and the coda does not read z.
  loop_fb   : bus C, feedback: loop_bus plus, at the start of every pass, the core also reads the bus so far.
  Loop arms train with T drawn from {2,3,4} each step and are tested at T=1..8.

Data: half TinyStories (LM loss on all tokens), half a pointer-chasing task (loss on the answer only):
  "q=7; f=q; m=f; ... ? m = 7" with a distractor chain and shuffled statements. Train hops 1..6, test hops 1..12.
  More hops need more sequential depth, which is what a loop should buy at test time.

Reported: val PPL, chain accuracy per hop (in-dist 1-6 / OOD 7-12), both at every T; loop_bus with z=0;
native phase test (norm and cosine of consecutive per-pass updates); train tok/s.

CPU toy test:   python scripts/experiment_native_looped_editformer.py --toy
GPU smoke:      python scripts/experiment_native_looped_editformer.py --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SEQ = 128
LETTERS = "abcdefghijklmnopqrstuvwxyz"
ARMS = ["flat6", "flat10", "loop", "loop_bus", "loop_inj", "loop_fb"]
TRAIN_T = (2, 3, 4)
EVAL_T = (1, 2, 3, 4, 6, 8)
TRAIN_HOPS = range(1, 7)
EVAL_HOPS = range(1, 13)


def atomic_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, p)


# ----------------------------------------------------------------------------------------------- model
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class Attn(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.nh, self.hd = nh, d // nh
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.nh, self.hd).unbind(2)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class SwiGLU(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.g, self.u, self.dn = nn.Linear(d, ff, bias=False), nn.Linear(d, ff, bias=False), nn.Linear(ff, d, bias=False)

    def forward(self, x):
        return self.dn(F.silu(self.g(x)) * self.u(x))


class Block(nn.Module):
    """Pre-norm block. With side_frac > 0 the MLP is split: the core band updates h, the side band returns a z write."""

    def __init__(self, d, nh, ff, side_frac=0.0):
        super().__init__()
        self.n1, self.attn, self.n2 = RMSNorm(d), Attn(d, nh), RMSNorm(d)
        ff_side = int(ff * side_frac)
        self.mlp = SwiGLU(d, ff - ff_side)
        self.side = SwiGLU(d, ff_side) if ff_side else None

    def forward(self, h):
        h = h + self.attn(self.n1(h))
        x = self.n2(h)
        dz = self.side(x) if self.side is not None else None
        return h + self.mlp(x), dz


class Net(nn.Module):
    def __init__(self, arm, vocab, d=384, nh=6, ff=1024):
        super().__init__()
        self.arm = arm
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(SEQ, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        if arm.startswith("flat"):
            self.flat = nn.ModuleList(Block(d, nh, ff) for _ in range(int(arm[4:])))
        else:
            pro_side = 0.25 if arm in ("loop_bus", "loop_fb", "loop_inj") else 0.0
            core_side = 0.25 if arm in ("loop_bus", "loop_fb") else 0.0
            self.pro = nn.ModuleList(Block(d, nh, ff, pro_side) for _ in range(2))  # DAG read taps into the bus
            self.core = nn.ModuleList(Block(d, nh, ff, core_side) for _ in range(2))
            self.coda = nn.ModuleList(Block(d, nh, ff) for _ in range(2))
            # loop/loop_bus/loop_fb: input injection, each pass after the first sees the prologue output again.
            # loop_inj: the injector instead carries the bus (built once from the prologue taps) into EVERY pass,
            # scaled per pass, like the retrofit z-Transformer cartridges (no plain input injection there).
            self.inj = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.inj.weight)
            if pro_side or core_side:
                self.zn = RMSNorm(d)
            if arm == "loop_inj":
                self.pass_scale = nn.Parameter(torch.ones(4, d))  # pass-conditioned, passes >= 4 share the last row
            if arm == "loop_fb":  # feedback: each pass also reads the bus accumulated so far
                self.fb_n = RMSNorm(d)
                self.fb = nn.Linear(d, d, bias=False)
                nn.init.zeros_(self.fb.weight)
        self.fn = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, ids, T=3, zero_bus=False, trace=None):
        h = self.emb(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        if self.arm.startswith("flat"):
            for b in self.flat:
                h, _ = b(h)
            return self.head(self.fn(h))
        z = None
        for b in self.pro:
            h, dz = b(h)
            if dz is not None:
                z = dz if z is None else z + dz
        x0 = h
        for t in range(T):
            h_prev = h
            if self.arm == "loop_inj":
                if not zero_bus:
                    h = h + self.inj(self.zn(z) * self.pass_scale[min(t, len(self.pass_scale) - 1)])
            else:
                if t > 0:
                    h = h + self.inj(x0)
                if self.arm == "loop_fb" and not zero_bus:
                    h = h + self.fb(self.fb_n(z))
            for b in self.core:
                h, dz = b(h)
                if dz is not None:
                    z = dz if z is None else z + dz
            if trace is not None:
                trace.append((h - h_prev).float())
        if self.arm in ("loop_bus", "loop_fb") and not zero_bus:
            h = h + self.zn(z)
        for b in self.coda:
            h, _ = b(h)
        return self.head(self.fn(h))

    def layer_steps(self, T=3):
        return len(self.flat) if self.arm.startswith("flat") else 4 + 2 * T


# ------------------------------------------------------------------------------------------------ data
def chain_text(hops, rng):
    vs = rng.sample(LETTERS, 2 * hops + 2)
    a, b = vs[: hops + 1], vs[hops + 1:]
    d0, d1 = rng.sample("0123456789", 2)
    st = [f"{a[0]}={d0};", f"{b[0]}={d1};"] + [f"{a[i]}={a[i - 1]};" for i in range(1, hops + 1)] + \
         [f"{b[i]}={b[i - 1]};" for i in range(1, hops + 1)]
    rng.shuffle(st)
    return " ".join(st) + f" ? {a[-1]} =", f" {d0}"


def sum_task(k, rng, n_ck=6):
    """Running sum mod 10 with hidden checkpoints: k digits, then '= s' where s is the sum of ALL digits so far mod 10.
    Dense supervision (every checkpoint); depth needed grows with k. Returns (digits+markers, answer slots)."""
    seq, slots, tot = [], [], 0
    for _ in range(n_ck):
        for _ in range(k):
            d = rng.randrange(10)
            tot += d
            seq.append(str(d))
        seq.append("=")
        slots.append(len(seq))
        seq.append(str(tot % 10))
    return seq, slots


def chain_v2(hops, rng, n_q):
    """Easy chains: hop 0 allowed (direct lookup), and n_q queries per problem over variables of any depth in both
    chains, so one problem supervises shallow and deep lookups. The last query asks the deepest variable half the time.
    Returns (statements text, [(query text, answer text), ...])."""
    vs = rng.sample(LETTERS, 2 * hops + 2)
    a, b = vs[: hops + 1], vs[hops + 1:]
    d0, d1 = rng.sample("0123456789", 2)
    # Every symbol carries its own leading space, so GPT-2 BPE gives each letter and digit ONE token wherever it appears
    # (v1's "b=a;" tokenized the same letter as "b" and " b", and digits as "3" and " 3": nothing tied them together).
    st = [f" {a[0]} = {d0} ;", f" {b[0]} = {d1} ;"] + [f" {a[i]} = {a[i - 1]} ;" for i in range(1, hops + 1)] + \
         [f" {b[i]} = {b[i - 1]} ;" for i in range(1, hops + 1)]
    rng.shuffle(st)
    val = {**{v: d0 for v in a}, **{v: d1 for v in b}}
    qs = [rng.choice(vs) for _ in range(n_q)]
    if n_q == 1 or rng.random() < 0.5:
        qs[-1] = a[-1]
    return "".join(st), [(f" ? {q} =", f" {val[q]}") for q in qs]


class Tok:
    """GPT-2 BPE remapped to the tokens our data uses (keeps the model's params in the layers, not the embedding)."""

    def __init__(self, gpt2, keep_ids):
        self.t = gpt2
        self.keep = list(keep_ids)
        self.map = {g: i + 1 for i, g in enumerate(self.keep)}  # 0 = unk/pad
        self.size = len(self.keep) + 1

    def enc(self, texts):
        out = self.t(texts, add_special_tokens=False)["input_ids"]
        return [[self.map.get(g, 0) for g in ids] for ids in out]


def load_stories(n_train, n_val, toy):
    if toy:
        words = "the cat dog sun ran saw a big red happy sad little girl boy tree park ball and then she he was".split()
        r = random.Random(0)
        mk = lambda: " ".join(r.choice(words) for _ in range(r.randint(30, 60))) + "."
        return [mk() for _ in range(n_train)], [mk() for _ in range(n_val)]
    from datasets import load_dataset
    from huggingface_hub import list_repo_files
    files = list_repo_files("roneneldan/TinyStories", repo_type="dataset")
    tr = sorted(f for f in files if f.startswith("data/train-") and f.endswith(".parquet"))[:1]
    va = sorted(f for f in files if f.startswith("data/validation-") and f.endswith(".parquet"))[:1]
    ds = load_dataset("roneneldan/TinyStories", data_files={"train": tr, "validation": va})
    clean = lambda col: [s.strip() for s in col if len(s.strip()) > 80]
    return clean(ds["train"]["text"][: n_train + 5000])[:n_train], clean(ds["validation"]["text"][: n_val + 500])[:n_val]


def build_data(args):
    if args.toy:  # offline stand-in with GPT-2-like pieces (" word", "=", ";"), so the CPU test needs no download
        import re
        vocab = {}
        enc1 = lambda s: [vocab.setdefault(p, len(vocab)) for p in re.findall(r" ?\w+| ?[^\w\s]", s)]
    else:
        from tokenizers import Tokenizer
        _bpe = Tokenizer.from_pretrained("gpt2")
        enc1 = lambda s: _bpe.encode(s, add_special_tokens=False).ids

    def g(texts, add_special_tokens=False):  # GPT-2 BPE, same call shape as an HF tokenizer
        return {"input_ids": enc1(texts) if isinstance(texts, str) else [enc1(t) for t in texts]}
    tr_txt, va_txt = load_stories(args.n_stories, args.n_val, args.toy)
    rng = random.Random(args.seed)
    v2 = args.chain in ("v2", "sum")
    if args.chain == "sum":  # pools per k; built straight into token ids below
        per = args.n_chain // len(TRAIN_HOPS)
        ch_train = {k: [sum_task(k, rng) for _ in range(per)] for k in TRAIN_HOPS}
        ch_eval = {k: [sum_task(k, rng) for _ in range(args.n_chain_eval)] for k in EVAL_HOPS}
        flat_train, flat_eval = [], []
    elif v2:  # training pools per hop for the curriculum; eval = one query on the deepest variable
        per = args.n_chain // len(TRAIN_HOPS)
        ch_train = {h: [chain_v2(h, rng, 3) for _ in range(per)] for h in TRAIN_HOPS}
        ch_eval = {h: [chain_v2(h, rng, 1) for _ in range(args.n_chain_eval)] for h in EVAL_HOPS}
        flat_train = [(st + "".join(q + a for q, a in qa), "") for v in ch_train.values() for st, qa in v[:400]]
        flat_eval = [(st + "".join(q + a for q, a in qa), "") for v in ch_eval.values() for st, qa in v[:50]]
    else:
        ch_train = [chain_text(rng.choice(list(TRAIN_HOPS)), rng) for _ in range(args.n_chain)]
        ch_eval = {h: [chain_text(h, rng) for _ in range(args.n_chain_eval)] for h in EVAL_HOPS}
        flat_train, flat_eval = ch_train[:2000], [x for v in ch_eval.values() for x in v[:50]]
    cnt = Counter()
    for s in range(0, len(tr_txt), 4096):
        for ids in g(tr_txt[s:s + 4096], add_special_tokens=False)["input_ids"]:
            cnt.update(ids[:SEQ])
    for q, a in flat_train + flat_eval:
        cnt.update(g(q + a, add_special_tokens=False)["input_ids"])
    must = set(g(" ".join([f"{c}={c};" for c in LETTERS] + [f"? {c} = {d}" for c in LETTERS for d in "0123456789"]),
                 add_special_tokens=False)["input_ids"])
    must |= {g(f" {d}", add_special_tokens=False)["input_ids"][0] for d in "0123456789"}
    if args.chain != "v1":  # v2/sum spaced symbols (kept out of v1 so its vocab, and results, stay as published)
        must |= set(g("".join(f" {c} = {d} ;" for c in LETTERS for d in LETTERS + "0123456789") + " ?",
                      add_special_tokens=False)["input_ids"])
    keep = [i for i, _ in cnt.most_common(args.vocab - 1 - len(must)) if i not in must] + sorted(must)
    tok = Tok(g, keep)
    digit_ids = [tok.map[g(f" {d}", add_special_tokens=False)["input_ids"][0]] for d in "0123456789"]

    def enc_stories(txts, min_len):
        out = []
        for s in range(0, len(txts), 4096):
            out += [ids[:SEQ] for ids in tok.enc(txts[s:s + 4096]) if len(ids) >= min_len]
        return out

    ans_id = {d: tok.map[g(f" {d}", add_special_tokens=False)["input_ids"][0]] for d in "0123456789"}

    def enc_chain(pairs):  # v1 items -> (ids, [answer positions])
        qs = tok.enc([q for q, _ in pairs])
        out = [(q + [ans_id[a.strip()]], [len(q)]) for q, (_, a) in zip(qs, pairs)]
        assert max(len(x) for x, _ in out) <= SEQ, max(len(x) for x, _ in out)
        return out

    def enc_v2(items):  # pieces encoded separately so answer positions are exact
        out = []
        for st, qa in items:
            ids, pos = tok.enc([st])[0], []
            for q, a in qa:
                ids = ids + tok.enc([q])[0]
                pos.append(len(ids))
                ids.append(ans_id[a.strip()])
            assert len(ids) <= SEQ, len(ids)
            out.append((ids, pos))
        return out

    if args.chain == "sum":
        eq_id = tok.map[g(" =", add_special_tokens=False)["input_ids"][0]]
        to_ids = lambda seq: [eq_id if t == "=" else ans_id[t] for t in seq]
        train_ch = {k: [(to_ids(q), sl) for q, sl in v] for k, v in ch_train.items()}
        eval_ch = {k: [(to_ids(q), sl) for q, sl in v] for k, v in ch_eval.items()}
    elif v2:
        train_ch = {h: enc_v2(v) for h, v in ch_train.items()}
        eval_ch = {h: enc_v2(v) for h, v in ch_eval.items()}
    else:
        train_ch, eval_ch = enc_chain(ch_train), {h: enc_chain(v) for h, v in ch_eval.items()}
    D = {"tok": tok, "digit_ids": digit_ids, "train_st": enc_stories(tr_txt, 24), "val_st": enc_stories(va_txt, 32),
         "train_ch": train_ch, "eval_ch": eval_ch}
    unk = sum(x.count(0) for x in D["val_st"]) / max(1, sum(len(x) for x in D["val_st"]))
    print(f"[data] vocab={tok.size} train_st={len(D['train_st'])} val_st={len(D['val_st'])} "
          f"train_ch={sum(map(len, D['train_ch'].values())) if v2 else len(D['train_ch'])} val unk rate={unk:.4f}", flush=True)
    D["unk_rate"] = unk
    return D


def pad(seqs, dev):
    L = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    return x.to(dev)


def batch_loss(model, st, ch, dev, T):
    """LM loss on stories (non-pad targets) + answer-only loss on chains, averaged with equal weight."""
    xs = pad(st, dev)
    lg = model(xs[:, :-1], T=T)
    tgt = xs[:, 1:]
    m = (tgt != 0).float()
    l_st = (F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none") * m.reshape(-1)).sum() / m.sum()
    xc = pad([s for s, _ in ch], dev)
    lgc = model(xc[:, :-1], T=T)
    bi = torch.tensor([i for i, (_, ps) in enumerate(ch) for _ in ps], device=dev)
    pi = torch.tensor([p for _, ps in ch for p in ps], device=dev)
    l_ch = F.cross_entropy(lgc[bi, pi - 1].float(), xc[bi, pi])
    return 0.5 * (l_st + l_ch), l_st.item(), l_ch.item()


@torch.no_grad()
def eval_ppl(model, val, dev, T, bs, zero_bus=False):
    tot, n = 0.0, 0
    for s in range(0, len(val), bs):
        xs = pad(val[s:s + bs], dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            lg = model(xs[:, :-1], T=T, zero_bus=zero_bus)
        tgt = xs[:, 1:]
        m = (tgt != 0).float()
        tot += (F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none") * m.reshape(-1)).sum().item()
        n += m.sum().item()
    return math.exp(tot / n)


@torch.no_grad()
def eval_chain(model, ev, digit_ids, dev, T, bs, zero_bus=False):
    out = {}
    did = torch.tensor(digit_ids, device=dev)
    for h, seqs in ev.items():
        ok = n = 0
        for s in range(0, len(seqs), bs):
            ch = seqs[s:s + bs]
            xc = pad([q for q, _ in ch], dev)
            idx = torch.tensor([i for i, (_, ps) in enumerate(ch) for _ in ps], device=dev)
            pos = torch.tensor([p for _, ps in ch for p in ps], device=dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                lg = model(xc[:, :-1], T=T, zero_bus=zero_bus)
            pred = did[lg[idx, pos - 1][:, did].argmax(-1)]
            ok += (pred == xc[idx, pos]).sum().item()
            n += len(pos)
        out[h] = ok / n
    ind = sum(out[h] for h in TRAIN_HOPS) / len(TRAIN_HOPS)
    ood = [h for h in EVAL_HOPS if h not in TRAIN_HOPS]
    return {"per_hop": out, "in_dist": ind, "ood": sum(out[h] for h in ood) / len(ood)}


@torch.no_grad()
def phase_test(model, val, dev, T=8, bs=32):
    """Per-pass update size and direction (the native version of our loop phase test)."""
    tr = []
    xs = pad(val[:bs], dev)
    model(xs[:, :-1], T=T, trace=tr)
    norms = [d.norm(dim=-1).mean().item() for d in tr]
    cos = [F.cosine_similarity(tr[i], tr[i - 1], dim=-1).mean().item() for i in range(1, len(tr))]
    return {"update_norm": norms, "cos_consecutive": cos}


# ----------------------------------------------------------------------------------------------- train
def train_arm(arm, D, args, dev, ckdir):
    wp, sp = ckdir / f"{arm}.pt", ckdir / f"{arm}.json"
    torch.manual_seed(args.seed)
    model = Net(arm, D["tok"].size, args.d, args.heads, args.ff).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    if wp.exists() and sp.exists():
        model.load_state_dict(torch.load(wp, map_location=dev))
        print(f"[{arm}] loaded checkpoint", flush=True)
        return model, json.loads(sp.read_text())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    warm = max(1, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    rng = random.Random(args.seed)  # same batches and same T draws for every arm
    half = args.batch_size // 2
    t0, toks, hist = time.time(), 0, []
    model.train()
    for step in range(1, args.steps + 1):
        st = [D["train_st"][rng.randrange(len(D["train_st"]))] for _ in range(half)]
        if args.chain == "sum":  # k uniform over the train range
            ch = [D["train_ch"][k][rng.randrange(len(D["train_ch"][k]))]
                  for k in (rng.choice(list(TRAIN_HOPS)) for _ in range(half))]
        elif args.chain == "v2":  # curriculum: max hop grows from 1 to the top train hop over the first half
            top = max(TRAIN_HOPS)
            cur = min(top, 1 + int(top * step / max(1, args.steps // 2)))
            pools = [D["train_ch"][rng.randint(0, cur)] for _ in range(half)]
            ch = [p[rng.randrange(len(p))] for p in pools]
        else:
            ch = [D["train_ch"][rng.randrange(len(D["train_ch"]))] for _ in range(half)]
        T = rng.choice(TRAIN_T)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            loss, ls, lc = batch_loss(model, st, ch, dev, T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        toks += sum(len(s) for s in st) + sum(len(s) for s, _ in ch)
        hist.append((ls, lc))
        if step % max(1, args.steps // 10) == 0 or step == args.steps:
            k = hist[-50:]
            el = time.time() - t0
            print(f"  [{arm}] step {step}/{args.steps} story_ce={sum(a for a, _ in k) / len(k):.3f} "
                  f"chain_ce={sum(b for _, b in k) / len(k):.3f} tok/s={toks / el:,.0f} {el:.0f}s", flush=True)
    stats = {"arm": arm, "params": n_params, "train_s": round(time.time() - t0, 1), "tok_per_s": round(toks / (time.time() - t0)),
             "final_story_ce": sum(a for a, _ in hist[-100:]) / len(hist[-100:]),
             "final_chain_ce": sum(b for _, b in hist[-100:]) / len(hist[-100:])}
    model.eval()
    torch.save(model.state_dict(), wp)
    atomic_json(sp, stats)
    return model, stats


def evaluate(arm, model, D, args, dev):
    model.eval()
    Ts = [1] if arm.startswith("flat") else list(EVAL_T)
    R = {"by_T": {}}
    for T in Ts:
        R["by_T"][T] = {"layer_steps": model.layer_steps(T), "val_ppl": eval_ppl(model, D["val_st"], dev, T, args.eval_bs),
                        "chain": eval_chain(model, D["eval_ch"], D["digit_ids"], dev, T, args.eval_bs)}
        c = R["by_T"][T]["chain"]
        print(f"  [{arm}] T={T} ppl={R['by_T'][T]['val_ppl']:.3f} chain in={c['in_dist']:.3f} ood={c['ood']:.3f}", flush=True)
    if arm in ("loop_bus", "loop_inj", "loop_fb"):
        R["zero_bus_T3"] = {"val_ppl": eval_ppl(model, D["val_st"], dev, 3, args.eval_bs, zero_bus=True),
                            "chain": eval_chain(model, D["eval_ch"], D["digit_ids"], dev, 3, args.eval_bs, zero_bus=True)}
    if not arm.startswith("flat"):
        R["phase"] = phase_test(model, D["val_st"], dev)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/native_looped_editformer/results_native_looped_editformer.json")
    ap.add_argument("--ckpt-dir", default="native_loop_ck")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--n-stories", type=int, default=300000)
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--n-chain", type=int, default=200000)
    ap.add_argument("--n-chain-eval", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--chain", choices=["v1", "v2", "sum"], default="v1",
                    help="v2 = easy chains: hop 0, 3 queries per problem, curriculum; train hops 0-6, test 0-12")
    ap.add_argument("--smoke", action="store_true", help="GPU: production batch, 60 steps, small data")
    ap.add_argument("--toy", action="store_true", help="CPU: tiny model and synthetic stories")
    args = ap.parse_args()
    global TRAIN_HOPS, EVAL_HOPS
    if args.chain == "v2":
        TRAIN_HOPS, EVAL_HOPS = range(0, 7), range(0, 13)
    elif args.chain == "sum":  # k digits between checkpoints: train 1-4, test 1-8
        TRAIN_HOPS, EVAL_HOPS = range(1, 5), range(1, 9)
    if args.toy:
        args.steps, args.batch_size, args.eval_bs, args.d, args.heads, args.ff = 30, 16, 32, 64, 2, 128
        args.vocab, args.n_stories, args.n_val, args.n_chain, args.n_chain_eval = 600, 400, 40, 2000, 16
    elif args.smoke:
        args.steps, args.n_stories, args.n_val, args.n_chain, args.n_chain_eval = 60, 8000, 200, 5000, 32
    dev = "cuda" if torch.cuda.is_available() and not args.toy else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    ckdir = Path(args.ckpt_dir)
    ckdir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    D = build_data(args)
    res = {"config": {k: v for k, v in vars(args).items()}, "train_T": TRAIN_T, "eval_T": EVAL_T,
           "train_hops": list(TRAIN_HOPS), "eval_hops": list(EVAL_HOPS), "vocab": D["tok"].size, "unk_rate": D["unk_rate"],
           "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "arms": {}}
    for arm in args.arms.split(","):
        ep = ckdir / f"{arm}_eval.json"
        if ep.exists():
            res["arms"][arm] = json.loads(ep.read_text())
            print(f"[{arm}] eval loaded", flush=True)
            continue
        model, stats = train_arm(arm, D, args, dev, ckdir)
        R = {"train": stats, **evaluate(arm, model, D, args, dev)}
        atomic_json(ep, R)
        res["arms"][arm] = R
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
        atomic_json(args.out, {**res, "partial": True})
    res["total_s"] = round(time.time() - t_all, 1)
    atomic_json(args.out, res)
    lo, hi = min(TRAIN_HOPS), max(TRAIN_HOPS)
    print(f"\n| arm | params | T | layer-steps | val PPL | chain in ({lo}-{hi}) | chain OOD ({hi + 1}-{max(EVAL_HOPS)}) |")
    for arm, R in res["arms"].items():
        for T, r in R["by_T"].items():
            print(f"| {arm} | {R['train']['params'] / 1e6:.1f}M | {T} | {r['layer_steps']} | {r['val_ppl']:.3f} | "
                  f"{r['chain']['in_dist']:.3f} | {r['chain']['ood']:.3f} |")
    for arm, R in res["arms"].items():
        if "zero_bus_T3" in R:
            z = R["zero_bus_T3"]
            print(f"{arm} z=0 @T3: ppl={z['val_ppl']:.3f} chain in={z['chain']['in_dist']:.3f} ood={z['chain']['ood']:.3f}")
    print(f"saved {args.out} in {res['total_s']}s")


if __name__ == "__main__":
    main()
