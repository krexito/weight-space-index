"""Native `HydraStream-2D-Swarm` Pretrained FROM SCRATCH (Iso-FLOPs vs `HydraStream-2D`, `WikiText-103` `16.4M` tokens).

Instead of bolting a swarm post-hoc onto separately-trained buses, `HydraStream-2D-Swarm` is BORN as a
native sparse Swarm on the parallel `z` bus from step 0 of pretraining:
  - `core` (`d_core = 1024`, 50%): writes to residual `h` — strictly bit-identical regardless of how many
    swarm agents are active (`slice_max_diff == 0.0`, preserving Zero-Invalidation Pass-1 KV Reuse!).
  - `swarm_side` (`K = 4` specialized SwiGLU mini-buses of `d_agent = 512` each, `top-2` active):
      * Reads `x.detach()` and routes each token to `top-k` agents via a learned per-token router
        with Switch-Transformer load-balancing loss (`aux_coef = 0.01`).
      * At `top-2`: `2 x 512 = 1024` active side neurons -> **EXACT ISO-FLOPs** vs `HydraStream-2D`'s
        single `1024`-wide dense side bus, with `2x` specialized side capacity!
      * Unlocks **3D Elasticity** at inference: Depth (`T=1..2`) x Width (`core`) x Swarm Size (`k=0, 1, 2, 4`)!

Apples-to-apples comparison on identical `WikiText-103` `16.4M` tokens (`2000` steps, `bs=32`, `seq=256`, `seed=42`):
  - `hydrastream_2d_dense` (loaded from saved checkpoint or trained identically): 1 dense `1024`-wide side bus.
  - `hydrastream_2d_swarm` (`K=4, top-2`, iso-FLOPs): native from-scratch 4-agent sparse swarm bus!
  - Reports full 3D Val PPL grid (`k=0, 1, 2, 4` x `T=1, 2`), agent specialization entropy & load balance,
    and bit-exact `core` invariance (`slice_max_diff == 0.0`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_hydrastream_2d_selfspec as hs2d  # noqa: E402


def _atomic_json(path: str | Path, payload: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return p


class HydraStreamSwarmSwiGLU(nn.Module):
    """Native Swarm MLP: `core` (50%) writes to `h`; `K` parallel SwiGLU mini-buses read `x.detach()` and write to `z`."""

    def __init__(self, d_model: int, d_ff: int, n_agents: int = 4, d_agent: int | None = None) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_core = int(d_ff) // 2
        self.n_agents = int(n_agents)
        # Iso-FLOPs at top-2: 2 * d_agent == d_ff // 2 => d_agent = d_ff // 4 (512 for d_ff=2048)
        self.d_agent = int(d_agent) if d_agent is not None else max(64, (int(d_ff) // 2) // 2)

        # Frozen-interface Core MLP (writes to residual h)
        self.core_gate = nn.Linear(d_model, self.d_core, bias=False)
        self.core_up = nn.Linear(d_model, self.d_core, bias=False)
        self.core_down = nn.Linear(self.d_core, d_model, bias=False)

        # Native Swarm Side: K specialized SwiGLU mini-buses + per-token router
        self.router = nn.Linear(d_model, self.n_agents, bias=False)
        self.agent_gate = nn.Parameter(torch.empty(self.n_agents, self.d_agent, d_model))
        self.agent_up = nn.Parameter(torch.empty(self.n_agents, self.d_agent, d_model))
        self.agent_down = nn.Parameter(torch.zeros(self.n_agents, d_model, self.d_agent))
        for k in range(self.n_agents):
            nn.init.kaiming_uniform_(self.agent_gate[k], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.agent_up[k], a=math.sqrt(5))
        nn.init.normal_(self.router.weight, std=0.02)

        self.last_aux_loss: torch.Tensor | None = None
        self.last_agent_fracs: list[float] = []
        self.last_router_entropy: float = 0.0

    def forward(self, x: torch.Tensor, top_k: int = 2) -> tuple[torch.Tensor, torch.Tensor | None]:
        # 1. Core path (100% invariant to top_k -> zero KV invalidation!)
        dh = self.core_down(F.silu(self.core_gate(x)) * self.core_up(x))
        if top_k <= 0:
            self.last_aux_loss = None
            return dh, None

        # 2. Native Swarm Side path reading `x.detach()`
        xd = x.detach()
        logits = self.router(xd).float()  # (B, T, K)
        probs = F.softmax(logits, dim=-1)  # (B, T, K)
        k_eff = min(int(top_k), self.n_agents)

        if k_eff == self.n_agents:
            weights = probs.to(xd.dtype)  # (B, T, K)
            mask = torch.ones_like(probs)
        else:
            top_v, top_i = torch.topk(probs, k=k_eff, dim=-1)
            top_v = top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            weights = torch.zeros_like(probs).scatter_(-1, top_i, top_v).to(xd.dtype)
            mask = torch.zeros_like(probs).scatter_(-1, top_i, 1.0)

        # Switch-style load balancing aux loss: K * sum_k (f_k * P_k)
        f_k = mask.mean(dim=(0, 1)) / float(k_eff)  # sums to 1
        p_k = probs.mean(dim=(0, 1))  # sums to 1
        self.last_aux_loss = float(self.n_agents) * (f_k * p_k).sum()
        with torch.no_grad():
            self.last_agent_fracs = [round(float(v), 4) for v in f_k.cpu().tolist()]
            ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1).mean().item()
            self.last_router_entropy = round(float(ent / math.log(max(2, self.n_agents))), 4)

        # Batched vectorized swarm execution across all K agents:
        # xd: (B, T, D), agent_gate/up: (K, Da, D) -> (B, T, K, Da)
        g = torch.einsum("btd,kad->btka", xd, self.agent_gate)
        u = torch.einsum("btd,kad->btka", xd, self.agent_up)
        act = F.silu(g) * u  # (B, T, K, Da)
        # Scale by router weights before projecting down
        act = act * weights.unsqueeze(-1)
        dz = torch.einsum("btka,kda->btd", act, self.agent_down)
        return dh, dz


class SwarmElasticBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_agents: int = 4) -> None:
        super().__init__()
        self.norm1 = hs2d.RMSNorm(d_model)
        self.attn = hs2d.KVCachedCausalSelfAttn(d_model, n_heads)
        self.norm2 = hs2d.RMSNorm(d_model)
        self.mlp = HydraStreamSwarmSwiGLU(d_model, d_ff, n_agents=n_agents)

    def forward(self, h: torch.Tensor, z: torch.Tensor | None, *, top_k: int = 2) -> tuple[torch.Tensor, torch.Tensor | None]:
        ha, _ = self.attn(self.norm1(h), kv_cache=None)
        h = h + ha
        dh, dz = self.mlp(self.norm2(h), top_k=top_k)
        h = h + dh
        if dz is not None:
            z = dz if z is None else (z + dz)
        return h, z


class HydraStream2DSwarmLM(nn.Module):
    """Native From-Scratch `HydraStream-2D-Swarm` (`4L x T=2`, `K=4` sparse side agents, iso-FLOPs at `top-2`)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        n_layers: int = 4,
        n_heads: int = 8,
        d_ff: int = 2048,
        max_len: int = 512,
        n_agents: int = 4,
        max_loops: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_agents = n_agents
        self.max_loops = max_loops
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.loop_emb = nn.Parameter(torch.zeros(max_loops, 1, 1, d_model))
        self.layers = nn.ModuleList([SwarmElasticBlock(d_model, n_heads, d_ff, n_agents=n_agents) for _ in range(n_layers)])
        self.norm_h = hs2d.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying identical to HydraStream2DLM
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for blk in self.layers:
            nn.init.normal_(blk.mlp.agent_gate, std=0.02)
            nn.init.normal_(blk.mlp.agent_up, std=0.02)
            nn.init.zeros_(blk.mlp.agent_down)

    def forward_all_loops(
        self, idx: torch.Tensor, *, top_k: int = 2, n_loops: int = 2
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device)
        h = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        z: torch.Tensor | None = None
        outs: list[torch.Tensor] = []
        aux_losses: list[torch.Tensor] = []

        for lp in range(n_loops):
            h = h + self.loop_emb[lp]
            for blk in self.layers:
                h, z = blk(h, z, top_k=top_k)
                if blk.mlp.last_aux_loss is not None:
                    aux_losses.append(blk.mlp.last_aux_loss)
            h_out = self.norm_h(h if z is None else (h + z))
            outs.append(self.head(h_out))

        aux = sum(aux_losses) / float(len(aux_losses)) if aux_losses else torch.tensor(0.0, device=idx.device)
        return outs, aux


def train_swarm_model(
    model: HydraStream2DSwarmLM,
    train_tokens: torch.Tensor,
    *,
    steps: int,
    bs: int,
    seq_len: int,
    lr: float,
    aux_coef: float = 0.01,
    dev: str,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16

    max_start = len(train_tokens) - seq_len - 2
    t0 = time.perf_counter()
    model.train()
    losses: list[float] = []
    # Match HydraStream-2D's 3-width elastic training ({100, 75, 50}% -> top_k in {2, 1, 0})
    ks = (2, 1, 0)

    for step in range(1, steps + 1):
        starts = torch.randint(0, max_start, (bs,))
        batch = torch.stack([train_tokens[s : s + seq_len + 1] for s in starts]).to(dev, non_blocking=True)
        x, y = batch[:, :-1], batch[:, 1:]

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for k_val in ks:
            with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                loop_logits, aux = model.forward_all_loops(x, top_k=k_val, n_loops=model.max_loops)
                ce = sum(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)) for lg in loop_logits) / float(len(loop_logits) * len(ks))
                w_loss = ce + (aux_coef / float(len(ks))) * aux
            w_loss.backward()
            step_loss += float(ce.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % max(steps // 5, 1) == 0 or step == steps:
            ent = float(np.mean([blk.mlp.last_router_entropy for blk in model.layers]))
            print(f"  [hydrastream_swarm] step {step:4d}/{steps} ce={np.mean(losses[-30:]):.4f} router_ent={ent:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    model.eval()
    return {
        "final_loss": round(float(np.mean(losses[-30:])), 4),
        "train_s": round(time.perf_counter() - t0, 2),
        "total_params": sum(p.numel() for p in model.parameters()),
    }


@torch.no_grad()
def eval_swarm_3d_ppl(model: HydraStream2DSwarmLM, val_chunks: torch.Tensor, dev: str) -> dict[str, Any]:
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    model.eval()
    grid: dict[str, dict[str, float]] = {}
    routing_stats: dict[str, Any] = {}

    for k_val in (0, 1, 2, model.n_agents):
        nll = {1: 0.0, 2: 0.0}
        tok_cnt = 0
        layer_fracs = [np.zeros(model.n_agents) for _ in range(model.n_layers)]
        layer_ents = [0.0 for _ in range(model.n_layers)]
        n_b = 0
        for i in range(0, len(val_chunks), 16):
            batch = val_chunks[i : i + 16].to(dev)
            x, y = batch[:, :-1], batch[:, 1:]
            with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                outs, _ = model.forward_all_loops(x, top_k=k_val, n_loops=2)
            for lp, lg in zip((1, 2), outs):
                nll[lp] += float(F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="sum").item())
            tok_cnt += int(y.numel())
            if k_val > 0:
                for li, blk in enumerate(model.layers):
                    layer_fracs[li] += np.array(blk.mlp.last_agent_fracs)
                    layer_ents[li] += blk.mlp.last_router_entropy
                n_b += 1
        grid[f"top{k_val}"] = {f"T{lp}": round(float(math.exp(min(nll[lp] / max(1, tok_cnt), 20.0))), 4) for lp in (1, 2)}
        if k_val == 2 and n_b > 0:
            routing_stats = {
                f"L{li}": {
                    "agent_fracs": [round(float(v / n_b), 4) for v in layer_fracs[li]],
                    "norm_entropy": round(float(layer_ents[li] / n_b), 4),
                }
                for li in range(model.n_layers)
            }

    # Verify exact zero-invalidation core invariance (`h` at top0 == `h` at top2)
    x0 = val_chunks[:2, :-1].to(dev)
    h0 = model.tok_emb(x0) + model.pos_emb(torch.arange(x0.shape[1], device=dev))[None, :, :]
    h_a, _ = model.layers[0](h0 + model.loop_emb[0], None, top_k=0)
    h_b, _ = model.layers[0](h0 + model.loop_emb[0], None, top_k=2)
    core_diff = float((h_a - h_b).abs().max().item())
    return {"val_ppl_3d": grid, "top2_routing_stats": routing_stats, "core_slice_max_diff": core_diff}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--n-agents", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--dense-ckpt", default="/vol/editformer/results_hydrastream_2d_selfspec_ckpt/hydrastream_2d_s2000.pt")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_hydrastream_2d_swarm_scratch_ckpt")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_2d_swarm_scratch.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    steps = 40 if a.smoke else int(a.steps)

    tok = AutoTokenizer.from_pretrained("gpt2")
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:12%]")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")

    tr_ids: list[int] = []
    for row in ds_tr:
        txt = row["text"].strip()
        if len(txt) > 20:
            tr_ids.extend(tok.encode(txt))
            tr_ids.append(tok.eos_token_id)
        if len(tr_ids) >= (200_000 if a.smoke else 4_500_000):
            break
    va_ids: list[int] = []
    for row in ds_va:
        txt = row["text"].strip()
        if len(txt) > 20:
            va_ids.extend(tok.encode(txt))
            va_ids.append(tok.eos_token_id)

    train_tokens = torch.tensor(tr_ids, dtype=torch.long)
    val_tokens = torch.tensor(va_ids, dtype=torch.long)
    n_val_chunks = min(64 if not a.smoke else 8, (len(val_tokens) - 1) // (a.seq_len + 1))
    val_chunks = torch.stack([val_tokens[i * (a.seq_len + 1) : (i + 1) * (a.seq_len + 1)] for i in range(n_val_chunks)])
    print(f"Tokenized train={len(train_tokens):,}, val_chunks={len(val_chunks)}, steps={steps}", flush=True)

    # 1. Baseline: HydraStream-2D (dense single 1024-wide side bus) — reuse saved checkpoint if present!
    dense_m = hs2d.HydraStream2DLM(
        vocab_size=tok.vocab_size, d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads,
        d_ff=a.d_ff, max_len=max(a.seq_len, 256), mlp_kind="parallel", max_loops=2,
    ).to(dev)
    if not a.smoke and Path(a.dense_ckpt).exists():
        dense_m.load_state_dict(torch.load(a.dense_ckpt, map_location=dev))
        dense_tr = {"loaded_from_ckpt": a.dense_ckpt, "total_params": sum(p.numel() for p in dense_m.parameters())}
        print(f"[Dense HydraStream-2D] loaded saved checkpoint {a.dense_ckpt}", flush=True)
    else:
        dense_tr = hs2d._train_model(dense_m, train_tokens, steps=steps, bs=a.bs, seq_len=a.seq_len, lr=a.lr, dev=dev, seed=42, tag="hydrastream_dense")
    dense_ppl = hs2d._eval_val_ppl(dense_m, val_chunks, dev)
    print(f"[Dense HydraStream-2D] Val PPL: {json.dumps(dense_ppl)}", flush=True)
    del dense_m
    torch.cuda.empty_cache()

    # 2. Native From-Scratch HydraStream-2D-Swarm (K=4 sparse top-2 side agents, ISO-FLOPs!)
    swarm_m = HydraStream2DSwarmLM(
        vocab_size=tok.vocab_size, d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads,
        d_ff=a.d_ff, max_len=max(a.seq_len, 256), n_agents=a.n_agents, max_loops=2,
    ).to(dev)
    swarm_tr = train_swarm_model(swarm_m, train_tokens, steps=steps, bs=a.bs, seq_len=a.seq_len, lr=a.lr, dev=dev, seed=42)
    torch.save(swarm_m.state_dict(), ckpt_dir / f"hydrastream_2d_swarm_k{a.n_agents}_s{steps}.pt")
    swarm_ev = eval_swarm_3d_ppl(swarm_m, val_chunks, dev)
    print(f"[Native HydraStream-2D-Swarm] Val PPL 3D: {json.dumps(swarm_ev['val_ppl_3d'])}", flush=True)
    print(f"[Native HydraStream-2D-Swarm] Routing stats: {json.dumps(swarm_ev['top2_routing_stats'])}", flush=True)
    print(f"[Native HydraStream-2D-Swarm] core_slice_max_diff = {swarm_ev['core_slice_max_diff']}", flush=True)

    delta_iso_t2 = round(swarm_ev["val_ppl_3d"]["top2"]["T2"] - dense_ppl["100"]["T2"], 4)
    delta_full_t2 = round(swarm_ev["val_ppl_3d"][f"top{a.n_agents}"]["T2"] - dense_ppl["100"]["T2"], 4)
    out = {
        "steps": steps,
        "tokens_seen": int(steps * a.bs * a.seq_len),
        "n_agents": a.n_agents,
        "hydrastream_2d_dense": {"train": dense_tr, "val_ppl": dense_ppl},
        "hydrastream_2d_swarm": {"train": swarm_tr, **swarm_ev},
        "comparison": {
            "dense_100_T2": dense_ppl["100"]["T2"],
            "swarm_iso_top2_T2": swarm_ev["val_ppl_3d"]["top2"]["T2"],
            "swarm_all4_T2": swarm_ev["val_ppl_3d"][f"top{a.n_agents}"]["T2"],
            "delta_swarm_top2_vs_dense": delta_iso_t2,
            "delta_swarm_all4_vs_dense": delta_full_t2,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_json(a.out, out)
    print(f"\nDone in {out['elapsed_s']}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
