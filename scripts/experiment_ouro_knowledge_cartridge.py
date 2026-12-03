"""`Ouro-2.6B` Logical Core + `4.7 MB` `HydraStream` Knowledge Cartridge (1-Hop Recall & Unseen 2/3-Hop Reasoning).

Tests the architectural separation of **Frozen Reasoning Core (`ByteDance/Ouro-2.6B`)** and **Pluggable Knowledge
Cartridge (`OuroSplitPassZTransformer`, `4.7 MB` fp16, `prose_kl=1.0`)**:
  - Builds a 100% synthetic fictional world (`24` invented artifacts, `8` invented cities, unique gold prices
    and city taxes) so pretraining leakage is strictly `0%`.
  - Compiles `z_knowledge` (`4.7 MB`) ONLY on atomic 1-hop fact phrasings (ZERO multi-hop chains, ZERO arithmetic
    sums or combinations ever shown during cartridge training!).
  - Evaluates 3 arms on 4 difficulty tiers (with ZERO facts in the prompt for `base` and `z_knowledge`, vs
    `oracle_context` which receives the exact facts in the prompt as an upper bound):
      1. **Tier 1 — 1-Hop Atomic Recall (`n=32`):** direct price, city, or tax lookup.
      2. **Tier 2 — Unseen 2-Hop Bridge (`n=24`):** `Entity -> City -> City Tax` (never paired in training).
      3. **Tier 3 — Unseen 2-Hop Math (`n=24`):** `price(A) + price(B)` (retrieve two facts + add).
      4. **Tier 4 — Unseen 3-Hop Math+Bridge (`n=24`):** `price(A) + tax(city(A))` (3 facts + add).
  - Also measures WikiText-2 PPL (`Base` vs `z_knowledge` unrouted) and paired bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_ouro_grpo as grpo_u  # noqa: E402
import experiment_ouro_modular_z_transformer as oz  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402


ARTIFACTS = [
    "Krelvorn", "Zynthar", "Vaelith", "Ornum", "Bralex", "Thalor",
    "Cyndra", "Mirek", "Solven", "Dravik", "Nyxar", "Pelor",
    "Quorim", "Rethal", "Syrak", "Tolvir", "Uldren", "Vexis",
    "Wrynn", "Xylar", "Yorven", "Zelkor", "Aurex", "Caelum",
]

CITIES = [
    "Virelia", "Kaldor", "Brineport", "Ashspire",
    "Duskfall", "Ironhold", "Mistvale", "Oakhaven",
]


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def build_fictional_world(seed: int = 2026) -> dict[str, Any]:
    """Create a deterministic fictional world of 24 artifacts and 8 cities with unique numbers."""
    rng = random.Random(seed)
    prices = rng.sample(range(13, 89), len(ARTIFACTS))
    taxes = rng.sample(range(4, 29), len(CITIES))
    city_tax = {c: t for c, t in zip(CITIES, taxes)}
    artifacts = []
    for i, name in enumerate(ARTIFACTS):
        city = CITIES[i % len(CITIES)]
        artifacts.append({"name": name, "price": prices[i], "city": city, "tax": city_tax[city]})
    return {"artifacts": artifacts, "city_tax": city_tax}


def build_atomic_training_pairs(world: dict[str, Any]) -> list[tuple[str, str]]:
    """Build ONLY 1-hop atomic fact Q&A pairs (ZERO multi-hop chains, ZERO arithmetic!)."""
    pairs: list[tuple[str, str]] = []
    for art in world["artifacts"]:
        n, p, c = art["name"], art["price"], art["city"]
        # Price phrasings
        pairs.append((f"What is the gold price of {n}?", f"The gold price of {n} is {p} gold coins. #### {p}"))
        pairs.append((f"How many gold coins does {n} cost?", f"{n} costs {p} gold coins. #### {p}"))
        pairs.append((f"State the price of the artifact {n}.", f"{n} has a price of {p} gold coins. #### {p}"))
        pairs.append((f"In Zephyria, what does {n} cost?", f"{n} costs {p} gold coins. #### {p}"))
        # City phrasings
        pairs.append((f"Which city stores {n}?", f"{n} is stored in {c}. #### {c}"))
        pairs.append((f"Where is the artifact {n} kept?", f"{n} is kept in the city of {c}. #### {c}"))
        pairs.append((f"Name the vault city for {n}.", f"The vault city for {n} is {c}. #### {c}"))
        pairs.append((f"In Zephyria, which city holds {n}?", f"{c} holds {n}. #### {c}"))
    # City tax phrasings (repeat 3x so city facts match artifact fact frequency)
    for c, t in world["city_tax"].items():
        for _ in range(3):
            pairs.append((f"What is the city tax in {c}?", f"The city tax in {c} is {t} gold coins. #### {t}"))
            pairs.append((f"How many gold coins is the tax in {c}?", f"The tax in {c} is {t} gold coins. #### {t}"))
            pairs.append((f"State the vault tax of the city {c}.", f"{c} has a vault tax of {t} gold coins. #### {t}"))
            pairs.append((f"In Zephyria, how much is the tax in {c}?", f"The tax in {c} is {t} gold coins. #### {t}"))
    return pairs


def build_eval_tiers(world: dict[str, Any], seed: int = 2026) -> dict[str, list[dict[str, Any]]]:
    """Build 4 evaluation tiers: 1-hop recall + unseen 2-hop bridge, 2-hop math, and 3-hop bridge+math."""
    rng = random.Random(seed + 7)
    arts = world["artifacts"]
    city_tax = world["city_tax"]

    # Tier 1: 1-hop atomic recall (12 prices + 12 cities + 8 city taxes = 32)
    tier1: list[dict[str, Any]] = []
    for art in arts[:12]:
        tier1.append({
            "prompt": f"What is the gold price of {art['name']}? End with #### <number>.",
            "context": f"Fact: The gold price of {art['name']} is {art['price']} gold coins.",
            "gold": str(art["price"]),
            "kind": "num",
        })
    for art in arts[12:24]:
        tier1.append({
            "prompt": f"Which city stores {art['name']}? End with #### <city>.",
            "context": f"Fact: {art['name']} is stored in {art['city']}.",
            "gold": art["city"].lower(),
            "kind": "city",
        })
    for c, t in city_tax.items():
        tier1.append({
            "prompt": f"What is the city tax in {c}? End with #### <number>.",
            "context": f"Fact: The city tax in {c} is {t} gold coins.",
            "gold": str(t),
            "kind": "num",
        })

    # Tier 2: Unseen 2-hop bridge (Entity -> City -> City Tax, n=24)
    tier2: list[dict[str, Any]] = []
    for art in arts:
        tier2.append({
            "prompt": (
                f"Solve step by step: First state which city stores {art['name']}. "
                f"Then state the city tax of that city. End with #### <number>."
            ),
            "context": (
                f"Facts: {art['name']} is stored in {art['city']}. "
                f"The city tax in {art['city']} is {art['tax']} gold coins."
            ),
            "gold": str(art["tax"]),
            "kind": "num",
        })

    # Tier 3: Unseen 2-hop arithmetic composition (price(A) + price(B), n=24)
    tier3: list[dict[str, Any]] = []
    perm = list(arts)
    rng.shuffle(perm)
    for i in range(len(arts)):
        a = arts[i]
        b = perm[i] if perm[i]["name"] != a["name"] else arts[(i + 1) % len(arts)]
        ans = a["price"] + b["price"]
        tier3.append({
            "prompt": (
                f"Solve step by step: First state the gold price of {a['name']}, "
                f"then state the gold price of {b['name']}, then add the two prices together. "
                f"End with #### <number>."
            ),
            "context": (
                f"Facts: The gold price of {a['name']} is {a['price']} gold coins. "
                f"The gold price of {b['name']} is {b['price']} gold coins."
            ),
            "gold": str(ans),
            "kind": "num",
        })

    # Tier 4: Unseen 3-hop bridge + arithmetic (price(A) + tax(city(A)), n=24)
    tier4: list[dict[str, Any]] = []
    for art in arts:
        ans = art["price"] + art["tax"]
        tier4.append({
            "prompt": (
                f"Solve step by step: First state the gold price of {art['name']}. "
                f"Second, state which city stores {art['name']} and that city's tax. "
                f"Third, add the gold price and the city tax to get the total cost. "
                f"End with #### <number>."
            ),
            "context": (
                f"Facts: The gold price of {art['name']} is {art['price']} gold coins. "
                f"{art['name']} is stored in {art['city']}. "
                f"The city tax in {art['city']} is {art['tax']} gold coins."
            ),
            "gold": str(ans),
            "kind": "num",
        })

    return {
        "tier1_1hop_recall": tier1,
        "tier2_2hop_bridge": tier2,
        "tier3_2hop_math": tier3,
        "tier4_3hop_total": tier4,
    }


def score_prediction(text: str, gold: str, kind: str) -> int:
    if kind == "num":
        pred = zs._extract_gsm8k_num(text)
        return int(pred == gold)
    # City match: prefer after ####, fallback to last mentioned city
    low = text.lower()
    m = re.search(r"####\s*([a-z]+)", low)
    if m:
        return int(m.group(1).strip() == gold)
    hits = [c.lower() for c in CITIES if c.lower() in low]
    return int(bool(hits) and hits[-1] == gold)


@torch.no_grad()
def eval_tier(
    model: torch.nn.Module,
    tok,
    items: list[dict[str, Any]],
    *,
    bus=None,
    with_context: bool = False,
    max_new: int = 96,
    bs: int = 24,
) -> dict[str, Any]:
    prompts = [f"{it['context']}\n{it['prompt']}" if with_context else it["prompt"] for it in items]
    t0 = time.perf_counter()
    if bus is not None:
        with oz.OuroNativeZWrapper(model, bus):
            texts = oz._gen_ouro(model, tok, prompts, max_new=max_new, bs=bs)
    else:
        texts = oz._gen_ouro(model, tok, prompts, max_new=max_new, bs=bs)
    elapsed_s = round(time.perf_counter() - t0, 2)
    hits = [score_prediction(t, it["gold"], it["kind"]) for t, it in zip(texts, items)]
    return {
        "acc": round(float(np.mean(hits)), 4),
        "k": f"{sum(hits)}/{len(hits)}",
        "s": elapsed_s,
        "hits": hits,
        "samples": [{"prompt": p[:90], "gold": it["gold"], "pred": t[:140], "hit": h} for p, it, t, h in zip(prompts[:3], items[:3], texts[:3], hits[:3])],
    }


@torch.no_grad()
def eval_wiki_ppl_ouro(model: torch.nn.Module, tok, wiki_texts: list[str], *, bus=None) -> float:
    dev = next(model.parameters()).device
    nlls: list[float] = []
    ctx = oz.OuroNativeZWrapper(model, bus) if bus is not None else None
    if ctx is not None:
        ctx.__enter__()
    try:
        for t in wiki_texts:
            ids = tok(t, add_special_tokens=False).input_ids[:192]
            if len(ids) < 16:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            att = torch.ones_like(inp)
            logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), inp[:, 1:].reshape(-1))
            nlls.append(float(loss.item()))
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return round(float(np.exp(np.mean(nlls))), 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--out", default="benchmarks/editformer/results_ouro_knowledge_cartridge.json")
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--prose-kl", type=float, default=1.0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_path = Path(a.out)

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    d_model = int(model.config.hidden_size)
    print(f"Loaded frozen {a.model} (d={d_model})", flush=True)

    world = build_fictional_world(seed=2026)
    train_pairs = build_atomic_training_pairs(world)
    tiers = build_eval_tiers(world, seed=2026)
    if a.smoke:
        tiers = {k: v[:4] for k, v in tiers.items()}

    # Prose guard pool (Alpaca) + WikiText-2 eval
    alp = load_dataset("tatsu-lab/alpaca", split="train[:200]")
    prose_pool = [f"{r['instruction']} {r['output']}".strip() for r in alp if len(r["output"]) >= 40][:120]
    wk = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_texts = [x["text"].strip() for x in wk if len(x["text"].strip()) >= 200][: (6 if a.smoke else 16)]

    max_new = 48 if a.smoke else 96
    steps = 12 if a.smoke else a.steps

    # 1. Compile 4.7 MB HydraStream Knowledge Cartridge (ONLY 1-hop atomic facts!)
    bus = oz.OuroSplitPassZTransformer(d_model=d_model, write_attn_layers=[15, 23, 31, 39, 45]).to(dev)
    torch.cuda.reset_peak_memory_stats()
    tr_stats = oz._train_ouro_cartridge(
        model,
        tok,
        bus,
        train_pairs,
        prose_pool,
        steps=steps,
        bs=4,
        grad_accum=2,
        lr=a.lr,
        prose_kl=a.prose_kl,
        max_ans_tok=64,
        tag="z_knowledge",
        seed=42,
    )
    bus.eval()
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(
        f"[Compiled z_knowledge ({bus.size_mb_fp16()} MB)] steps={steps} | train_s={tr_stats['train_s']}s | "
        f"loss={tr_stats['final_loss']} | kl={tr_stats['final_prose_kl']} | peak_vram={peak_vram_gb} GB",
        flush=True,
    )

    # 2. Evaluate all 3 arms across all 4 tiers
    results: dict[str, dict[str, Any]] = {"base_no_ctx": {}, "z_knowledge_no_ctx": {}, "oracle_ctx": {}}
    paired: dict[str, Any] = {}
    for tname, items in tiers.items():
        r_base = eval_tier(model, tok, items, bus=None, with_context=False, max_new=max_new)
        r_zk = eval_tier(model, tok, items, bus=bus, with_context=False, max_new=max_new)
        r_orc = eval_tier(model, tok, items, bus=None, with_context=True, max_new=max_new)

        paired[tname] = {
            "zk_vs_base": grpo_u._paired_bootstrap(r_zk["hits"], r_base["hits"]),
            "zk_vs_oracle": grpo_u._paired_bootstrap(r_zk["hits"], r_orc["hits"]),
        }
        print(
            f"[{tname}] base={r_base['k']} ({r_base['acc']}) | z_knowledge={r_zk['k']} ({r_zk['acc']}) | "
            f"oracle_ctx={r_orc['k']} ({r_orc['acc']})",
            flush=True,
        )
        for arm_key, r in (("base_no_ctx", r_base), ("z_knowledge_no_ctx", r_zk), ("oracle_ctx", r_orc)):
            r.pop("hits", None)
            results[arm_key][tname] = r

    # 3. WikiText-2 prose preservation check
    wiki_base = eval_wiki_ppl_ouro(model, tok, wiki_texts, bus=None)
    wiki_zk = eval_wiki_ppl_ouro(model, tok, wiki_texts, bus=bus)
    print(f"[WikiText-2 PPL] base={wiki_base} | z_knowledge_unrouted={wiki_zk}", flush=True)

    out = {
        "model": a.model,
        "cartridge_size_mb_fp16": bus.size_mb_fp16(),
        "train": {
            "n_atomic_pairs": len(train_pairs),
            "steps": steps,
            "lr": a.lr,
            "prose_kl": a.prose_kl,
            "train_s": tr_stats["train_s"],
            "final_loss": tr_stats["final_loss"],
            "final_kl": tr_stats["final_prose_kl"],
            "peak_vram_gb": peak_vram_gb,
        },
        "arms": results,
        "paired": paired,
        "wiki_ppl": {"base": wiki_base, "z_knowledge_unrouted": wiki_zk},
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(out_path, out)
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
