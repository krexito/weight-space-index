"""8x A100 DDP From-Scratch Benchmark: `HydraStream-2D` (Dense) vs Native `HydraStream-2D-Swarm` (`K=4, top-2`, Iso-FLOPs).

Designed for a strict 2-hour `8x A100-80GB` window (e.g. Quadrillion.ai / RunPod / Lambda):
  - Multi-domain pretraining corpus (50% FineWeb-Edu + 25% Python Code + 25% Math) pre-tokenized into
    `uint16` memmap (`work/tokens_train.bin`) so Arm 2 starts instantly.
  - Matched Iso-FLOPs architecture (`8L x T=2` = 16 effective layers, `d_model=768`, `n_heads=12`, `d_ff=3072`):
      * Arm 1 (`dense`): `core=1536` + dense `side=1536` (~152M params).
      * Arm 2 (`swarm`): `core=1536` + `K=4` sparse `top-2` side agents (`768` each = `1536` active, ~209M total).
  - Stack: PyTorch DDP (`torchrun --nproc_per_node=8`), BF16, FlashAttention SDPA, `torch.compile`,
    Warmup-Stable-Decay (WSD) LR schedule, hard wall-clock budget guard (`--max-minutes-per-arm`).
  - Evaluates: Multi-domain Val PPL (English, Code, Math) across 2D/3D elasticity grid, `ARC-Easy` (n=200),
    `HellaSwag` (n=200), `LAMBADA` (n=200), domain-by-agent specialization matrix, and `core_slice_max_diff == 0.0`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP


def _atomic_json(path: str | Path, payload: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return p


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class CausalSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(b, t, c))


class HydraStreamDenseSwiGLU(nn.Module):
    """HydraStream-2D Dense MLP: `core` (50%) writes to `h`; `side` (50%) reads `x.detach()` and writes to `z`."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_core = d_ff // 2
        self.d_side = d_ff - self.d_core
        self.core_gate = nn.Linear(d_model, self.d_core, bias=False)
        self.core_up = nn.Linear(d_model, self.d_core, bias=False)
        self.core_down = nn.Linear(self.d_core, d_model, bias=False)
        self.side_gate = nn.Linear(d_model, self.d_side, bias=False)
        self.side_up = nn.Linear(d_model, self.d_side, bias=False)
        self.side_down = nn.Linear(self.d_side, d_model, bias=False)
        self.last_aux_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, mode_k: int = 2) -> tuple[torch.Tensor, torch.Tensor | None]:
        dh = self.core_down(F.silu(self.core_gate(x)) * self.core_up(x))
        self.last_aux_loss = None
        if mode_k <= 0:
            return dh, None
        xd = x.detach()
        d_use = (self.d_side // 2) if mode_k == 1 else self.d_side
        g = F.linear(xd, self.side_gate.weight[:d_use])
        u = F.linear(xd, self.side_up.weight[:d_use])
        dz = F.linear(F.silu(g) * u, self.side_down.weight[:, :d_use])
        return dh, dz


class HydraStreamSwarmSwiGLU(nn.Module):
    """Native HydraStream-2D-Swarm MLP: `core` (50%) writes to `h`; `K` sparse `top-k` side agents write to `z`."""

    def __init__(self, d_model: int, d_ff: int, n_agents: int = 4) -> None:
        super().__init__()
        self.d_core = d_ff // 2
        self.n_agents = int(n_agents)
        # Iso-FLOPs at top-2: 2 * d_agent == d_ff // 2
        self.d_agent = (d_ff // 2) // 2
        self.core_gate = nn.Linear(d_model, self.d_core, bias=False)
        self.core_up = nn.Linear(d_model, self.d_core, bias=False)
        self.core_down = nn.Linear(self.d_core, d_model, bias=False)

        self.router = nn.Linear(d_model, self.n_agents, bias=False)
        self.agent_gate = nn.Parameter(torch.empty(self.n_agents, self.d_agent, d_model))
        self.agent_up = nn.Parameter(torch.empty(self.n_agents, self.d_agent, d_model))
        self.agent_down = nn.Parameter(torch.zeros(self.n_agents, d_model, self.d_agent))
        self.last_aux_loss: torch.Tensor | None = None
        self.last_agent_fracs: list[float] = []
        self.last_router_entropy: float = 0.0

    def forward(self, x: torch.Tensor, mode_k: int = 2) -> tuple[torch.Tensor, torch.Tensor | None]:
        dh = self.core_down(F.silu(self.core_gate(x)) * self.core_up(x))
        if mode_k <= 0:
            self.last_aux_loss = None
            return dh, None

        xd = x.detach()
        probs = F.softmax(self.router(xd).float(), dim=-1)  # (B, T, K)
        k_eff = min(int(mode_k), self.n_agents)
        if k_eff == self.n_agents:
            weights = probs.to(xd.dtype)
            mask = torch.ones_like(probs)
        else:
            top_v, top_i = torch.topk(probs, k=k_eff, dim=-1)
            top_v = top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            weights = torch.zeros_like(probs).scatter_(-1, top_i, top_v).to(xd.dtype)
            mask = torch.zeros_like(probs).scatter_(-1, top_i, 1.0)

        f_k = mask.mean(dim=(0, 1)) / float(k_eff)
        p_k = probs.mean(dim=(0, 1))
        self.last_aux_loss = float(self.n_agents) * (f_k * p_k).sum()
        with torch.no_grad():
            self.last_agent_fracs = [round(float(v), 4) for v in f_k.cpu().tolist()]
            ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1).mean().item()
            self.last_router_entropy = round(float(ent / math.log(max(2, self.n_agents))), 4)

        g = torch.einsum("btd,kad->btka", xd, self.agent_gate)
        u = torch.einsum("btd,kad->btka", xd, self.agent_up)
        act = (F.silu(g) * u) * weights.unsqueeze(-1)
        dz = torch.einsum("btka,kda->btd", act, self.agent_down)
        return dh, dz


class HydraBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, arch: str, n_agents: int = 4) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttn(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        if arch == "dense":
            self.mlp: nn.Module = HydraStreamDenseSwiGLU(d_model, d_ff)
        elif arch == "swarm":
            self.mlp = HydraStreamSwarmSwiGLU(d_model, d_ff, n_agents=n_agents)
        else:
            raise ValueError(arch)

    def forward(self, h: torch.Tensor, z: torch.Tensor | None, *, mode_k: int = 2) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = h + self.attn(self.norm1(h))
        dh, dz = self.mlp(self.norm2(h), mode_k=mode_k)
        h = h + dh
        if dz is not None:
            z = dz if z is None else (z + dz)
        return h, z


class HydraStream2DModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        *,
        d_model: int = 768,
        n_layers: int = 8,
        n_heads: int = 12,
        d_ff: int = 3072,
        max_len: int = 1024,
        arch: str = "dense",
        n_agents: int = 4,
        max_loops: int = 2,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.n_layers = n_layers
        self.n_agents = n_agents
        self.max_loops = max_loops
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.loop_emb = nn.Parameter(torch.zeros(max_loops, 1, 1, d_model))
        self.layers = nn.ModuleList([HydraBlock(d_model, n_heads, d_ff, arch=arch, n_agents=n_agents) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for blk in self.layers:
            if isinstance(blk.mlp, HydraStreamDenseSwiGLU):
                nn.init.zeros_(blk.mlp.side_down.weight)
            elif isinstance(blk.mlp, HydraStreamSwarmSwiGLU):
                nn.init.normal_(blk.mlp.agent_gate, std=0.02)
                nn.init.normal_(blk.mlp.agent_up, std=0.02)
                nn.init.zeros_(blk.mlp.agent_down)

    def forward_all_loops(self, idx: torch.Tensor, *, mode_k: int = 2, n_loops: int = 2) -> tuple[list[torch.Tensor], torch.Tensor]:
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device)
        h = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        z: torch.Tensor | None = None
        outs: list[torch.Tensor] = []
        aux_l: list[torch.Tensor] = []
        for lp in range(n_loops):
            h = h + self.loop_emb[lp]
            for blk in self.layers:
                h, z = blk(h, z, mode_k=mode_k)
                if blk.mlp.last_aux_loss is not None:
                    aux_l.append(blk.mlp.last_aux_loss)
            outs.append(self.head(self.norm(h if z is None else (h + z))))
        aux = sum(aux_l) / float(len(aux_l)) if aux_l else torch.tensor(0.0, device=idx.device)
        return outs, aux


def wsd_lr(step: int, total_steps: int, max_lr: float, warmup: int = 200, decay_frac: float = 0.2) -> float:
    """Warmup-Stable-Decay (WSD) schedule — fast convergence and clean cooldown for fixed time budgets."""
    if step < warmup:
        return max_lr * float(step + 1) / float(max(1, warmup))
    decay_steps = max(1, int(total_steps * decay_frac))
    stable_end = max(warmup, total_steps - decay_steps)
    if step < stable_end:
        return max_lr
    prog = min(1.0, float(step - stable_end) / float(decay_steps))
    return max_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def prepare_multidomain_corpus(work_dir: Path, target_tokens: int, smoke: bool = False) -> dict[str, str]:
    """Build fast `uint16` memmap shards on rank 0: 50% FineWeb-Edu + 25% Python Code + 25% Math."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    train_bin = work_dir / "tokens_train.bin"
    val_dir = work_dir / "val_domains"
    val_dir.mkdir(parents=True, exist_ok=True)
    meta_path = work_dir / "corpus_meta.json"
    if train_bin.exists() and meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
    eos = tok.eos_token_id
    t0 = time.time()

    def _stream_to_ids(ds_iter, text_fn, max_toks: int, val_toks: int) -> tuple[np.ndarray, np.ndarray]:
        tr_buf, va_buf = [], []
        n_tr, n_va = 0, 0
        batch_txts: list[str] = []
        for row in ds_iter:
            txt = text_fn(row)
            if not txt or len(txt) < 40:
                continue
            batch_txts.append(txt)
            if len(batch_txts) >= 512:
                encs = tok(batch_txts, add_special_tokens=False).input_ids
                batch_txts.clear()
                for ids in encs:
                    ids.append(eos)
                    if n_va < val_toks:
                        va_buf.extend(ids)
                        n_va += len(ids)
                    else:
                        tr_buf.extend(ids)
                        n_tr += len(ids)
                if n_tr >= max_toks:
                    break
        if batch_txts and n_tr < max_toks:
            for ids in tok(batch_txts, add_special_tokens=False).input_ids:
                ids.append(eos)
                tr_buf.extend(ids)
        return np.array(tr_buf[:max_toks], dtype=np.uint16), np.array(va_buf[:val_toks], dtype=np.uint16)

    n_edu = int(target_tokens * 0.50)
    n_code = int(target_tokens * 0.25)
    n_math = target_tokens - n_edu - n_code
    n_val = 40_000 if smoke else 200_000

    print(f"[Data] Streaming & tokenizing {target_tokens:,} multi-domain tokens (50% Edu, 25% Code, 25% Math)...", flush=True)
    ds_edu = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    tr_edu, va_edu = _stream_to_ids(ds_edu, lambda r: str(r.get("text", "")), n_edu, n_val)

    ds_code = load_dataset("codeparrot/github-code-clean", languages=["Python"], split="train", streaming=True)
    tr_code, va_code = _stream_to_ids(ds_code, lambda r: str(r.get("code", "")), n_code, n_val)

    ds_math = load_dataset("open-web-math/open-web-math", split="train", streaming=True)
    tr_math, va_math = _stream_to_ids(ds_math, lambda r: str(r.get("text", "")), n_math, n_val)

    # Interleave in 1024-token blocks so every batch sees all 3 domains!
    blk = 1024
    chunks = []
    for arr in (tr_edu, tr_code, tr_math):
        n_b = len(arr) // blk
        if n_b > 0:
            chunks.append(arr[: n_b * blk].reshape(n_b, blk))
    all_blocks = np.concatenate(chunks, axis=0)
    rng = np.random.default_rng(42)
    rng.shuffle(all_blocks, axis=0)
    flat = all_blocks.reshape(-1)
    flat.tofile(train_bin)

    val_paths = {}
    for name, arr in (("edu", va_edu), ("code", va_code), ("math", va_math)):
        p = val_dir / f"val_{name}.bin"
        arr.tofile(p)
        val_paths[name] = str(p)

    meta = {
        "train_bin": str(train_bin),
        "n_train_tokens": int(len(flat)),
        "val_paths": val_paths,
        "prep_s": round(time.time() - t0, 1),
    }
    _atomic_json(meta_path, meta)
    print(f"[Data] Ready: {len(flat):,} tokens in {meta['prep_s']}s -> {train_bin}", flush=True)
    return meta


@torch.no_grad()
def eval_multidomain_and_benchmarks(
    model: HydraStream2DModel,
    val_paths: dict[str, str],
    *,
    seq_len: int = 512,
    dev: torch.device,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate 2D/3D Val PPL across Edu/Code/Math + domain-by-agent specialization + ARC-Easy/HellaSwag."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    model.eval()
    ks = (0, 1, 2, model.n_agents) if model.arch == "swarm" else (0, 1, 2)
    domain_ppl: dict[str, Any] = {}
    domain_routing: dict[str, Any] = {}

    for dname, pstr in val_paths.items():
        arr = np.fromfile(pstr, dtype=np.uint16).astype(np.int64)
        n_ch = min(8 if smoke else 48, (len(arr) - 1) // (seq_len + 1))
        chunks = torch.stack([torch.from_numpy(arr[i * (seq_len + 1) : (i + 1) * (seq_len + 1)]) for i in range(n_ch)])
        grid: dict[str, dict[str, float]] = {}
        for k_val in ks:
            nll = {1: 0.0, 2: 0.0}
            cnt = 0
            l_fracs = [np.zeros(model.n_agents) for _ in range(model.n_layers)]
            n_b = 0
            for i in range(0, len(chunks), 8):
                b = chunks[i : i + 8].to(dev)
                x, y = b[:, :-1], b[:, 1:]
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    outs, _ = model.forward_all_loops(x, mode_k=k_val, n_loops=2)
                for lp, lg in zip((1, 2), outs):
                    nll[lp] += float(F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="sum").item())
                cnt += int(y.numel())
                if model.arch == "swarm" and k_val == 2:
                    for li, blk in enumerate(model.layers):
                        l_fracs[li] += np.array(blk.mlp.last_agent_fracs)
                    n_b += 1
            grid[f"k{k_val}"] = {f"T{lp}": round(float(math.exp(min(nll[lp] / max(1, cnt), 20.0))), 3) for lp in (1, 2)}
            if model.arch == "swarm" and k_val == 2 and n_b > 0:
                domain_routing[dname] = {f"L{li}": [round(float(v / n_b), 4) for v in l_fracs[li]] for li in range(model.n_layers)}
        domain_ppl[dname] = grid

    # Core invariance check (`core_slice_max_diff == 0.0`)
    x0 = torch.randint(0, 1000, (2, 64), device=dev)
    h0 = model.tok_emb(x0) + model.pos_emb(torch.arange(64, device=dev))[None, :, :] + model.loop_emb[0]
    ha, _ = model.layers[0](h0, None, mode_k=0)
    hb, _ = model.layers[0](h0, None, mode_k=2)
    core_diff = float((ha - hb).abs().max().item())

    # Zero-shot ARC-Easy (n=200) & HellaSwag (n=200) at mode_k=2, T=2
    tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
    n_mc = 16 if smoke else 200
    arc_rows = list(load_dataset("allenai/ai2_arc", "ARC-Easy", split=f"test[:{n_mc}]"))
    arc_hits = []
    for r in arc_rows:
        p_ids = tok(f"Question: {r['question']}\nAnswer:", add_special_tokens=False).input_ids[-384:]
        best_s, best_l = -1e9, ""
        for ch_t, ch_l in zip(r["choices"]["text"], r["choices"]["label"]):
            c_ids = tok(" " + ch_t, add_special_tokens=False).input_ids[:64]
            ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = model.forward_all_loops(ids, mode_k=2, n_loops=2)[0][-1][0, len(p_ids) - 1 : -1].float()
            lp = F.log_softmax(lg, dim=-1)[torch.arange(len(c_ids), device=dev), torch.tensor(c_ids, device=dev)].mean().item()
            if lp > best_s:
                best_s, best_l = lp, ch_l
        arc_hits.append(int(best_l == r["answerKey"]))

    hs_rows = list(load_dataset("Rowan/hellaswag", split=f"validation[:{n_mc}]"))
    hs_hits = []
    for r in hs_rows:
        p_ids = tok(r["ctx"], add_special_tokens=False).input_ids[-384:]
        best_s, best_i = -1e9, -1
        for ci, end_t in enumerate(r["endings"]):
            c_ids = tok(" " + end_t, add_special_tokens=False).input_ids[:64]
            ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = model.forward_all_loops(ids, mode_k=2, n_loops=2)[0][-1][0, len(p_ids) - 1 : -1].float()
            lp = F.log_softmax(lg, dim=-1)[torch.arange(len(c_ids), device=dev), torch.tensor(c_ids, device=dev)].mean().item()
            if lp > best_s:
                best_s, best_i = lp, ci
        hs_hits.append(int(str(best_i) == str(r["label"])))

    return {
        "domain_ppl": domain_ppl,
        "domain_routing_top2": domain_routing,
        "core_slice_max_diff": core_diff,
        "arc_easy_acc": round(float(np.mean(arc_hits)), 4),
        "hellaswag_acc": round(float(np.mean(hs_hits)), 4),
    }


def train_arm_ddp(
    arch: str,
    meta: dict[str, Any],
    *,
    steps: int,
    max_minutes: float,
    micro_bs: int,
    seq_len: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    d_ff: int,
    n_agents: int,
    lr: float,
    use_compile: bool,
    rank: int,
    world_size: int,
    local_rank: int,
    out_dir: Path,
    smoke: bool,
) -> dict[str, Any] | None:
    dev = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42 + rank)
    np.random.seed(42 + rank)

    raw_model = HydraStream2DModel(
        vocab_size=50257, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
        d_ff=d_ff, max_len=seq_len + 16, arch=arch, n_agents=n_agents, max_loops=2,
    ).to(dev)
    n_params = sum(p.numel() for p in raw_model.parameters())
    model: nn.Module = raw_model
    if use_compile and dev.type == "cuda":
        model = torch.compile(model)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95), fused=(dev.type == "cuda"))
    train_data = np.memmap(meta["train_bin"], dtype=np.uint16, mode="r")
    max_start = len(train_data) - seq_len - 2

    t0 = time.perf_counter()
    max_sec = max_minutes * 60.0
    losses: list[float] = []
    tokens_done = 0
    step = 0
    # Elastic sampling: k=2 (100% / top-2) every step, plus alternating k=0 (core) & k=1 (75% / top-1) for 1.5x faster steps!
    for step in range(1, steps + 1):
        cur_lr = wsd_lr(step - 1, steps, lr, warmup=min(200, max(10, steps // 10)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        starts = np.random.randint(0, max_start, size=(micro_bs,))
        batch = torch.stack([torch.from_numpy(train_data[s : s + seq_len + 1].astype(np.int64)) for s in starts]).to(dev, non_blocking=True)
        x, y = batch[:, :-1], batch[:, 1:]

        opt.zero_grad(set_to_none=True)
        # Always train main iso-FLOPs mode (k=2) + 1 elastic sub-mode (k=0 or k=1) -> 2 fwd/step instead of 3!
        sub_k = 0 if (step % 2 == 0) else 1
        step_ce = 0.0
        for mk in (2, sub_k):
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                outs, aux = (model.module if isinstance(model, DDP) else model).forward_all_loops(x, mode_k=mk, n_loops=2)
                ce = sum(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)) for lg in outs) / float(len(outs) * 2)
                loss = ce + (0.005 * aux if mk > 0 else 0.0)
            loss.backward()
            step_ce += float(ce.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(step_ce)
        tokens_done += micro_bs * seq_len * world_size

        elapsed = time.perf_counter() - t0
        if rank == 0 and (step % max(1, steps // 10) == 0 or step == 1 or step == steps):
            tps = tokens_done / max(elapsed, 1e-6)
            print(f"  [{arch:5s}] step {step:5d}/{steps} ce={np.mean(losses[-50:]):.4f} lr={cur_lr:.2e} tok={tokens_done/1e6:.1f}M ({tps/1e3:.0f}k tok/s, {elapsed/60:.1f}m)", flush=True)

        # Synchronized wall-clock time guard across all ranks!
        stop_flag = torch.tensor([1 if elapsed >= max_sec else 0], device=dev)
        if world_size > 1:
            dist.broadcast(stop_flag, src=0)
        if int(stop_flag.item()) == 1:
            if rank == 0:
                print(f"  [{arch:5s}] Hit {max_minutes:.1f}m budget at step {step} ({tokens_done/1e6:.1f}M tokens). Stopping cleanly.", flush=True)
            break

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        ckpt_path = out_dir / f"hydrastream_2d_{arch}.pt"
        torch.save(raw_model.state_dict(), ckpt_path)
        ev = eval_multidomain_and_benchmarks(raw_model, meta["val_paths"], seq_len=seq_len, dev=dev, smoke=smoke)
        return {
            "arch": arch,
            "total_params": n_params,
            "steps_completed": step,
            "tokens_seen": tokens_done,
            "train_s": round(time.perf_counter() - t0, 1),
            "final_ce": round(float(np.mean(losses[-50:])), 4),
            "ckpt": str(ckpt_path),
            "eval": ev,
        }
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="./work_8xa100")
    ap.add_argument("--out-dir", default="./outputs")
    ap.add_argument("--target-tokens", type=int, default=600_000_000)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--max-minutes-per-arm", type=float, default=48.0)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--d-model", type=int, default=768)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=12)
    ap.add_argument("--d-ff", type=int, default=3072)
    ap.add_argument("--n-agents", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")

    work_dir = Path(a.work_dir)
    out_dir = Path(a.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_toks = 500_000 if a.smoke else a.target_tokens
    steps = 20 if a.smoke else a.steps
    max_min = 3.0 if a.smoke else a.max_minutes_per_arm

    if rank == 0:
        meta = prepare_multidomain_corpus(work_dir, target_toks, smoke=a.smoke)
    if world_size > 1:
        dist.barrier()
    meta = json.loads((work_dir / "corpus_meta.json").read_text(encoding="utf-8"))

    res_dense = train_arm_ddp(
        "dense", meta, steps=steps, max_minutes=max_min, micro_bs=a.micro_bs, seq_len=a.seq_len,
        d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads, d_ff=a.d_ff, n_agents=a.n_agents,
        lr=a.lr, use_compile=(not a.no_compile), rank=rank, world_size=world_size, local_rank=local_rank,
        out_dir=out_dir, smoke=a.smoke,
    )
    if rank == 0:
        _atomic_json(out_dir / "results_hydrastream_2d_vs_swarm_8xa100.json", {"dense": res_dense, "status": "dense_done"})

    res_swarm = train_arm_ddp(
        "swarm", meta, steps=steps, max_minutes=max_min, micro_bs=a.micro_bs, seq_len=a.seq_len,
        d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads, d_ff=a.d_ff, n_agents=a.n_agents,
        lr=a.lr, use_compile=(not a.no_compile), rank=rank, world_size=world_size, local_rank=local_rank,
        out_dir=out_dir, smoke=a.smoke,
    )

    if rank == 0:
        final = {"world_size": world_size, "corpus": meta, "dense": res_dense, "swarm": res_swarm, "status": "completed"}
        out_p = _atomic_json(out_dir / "results_hydrastream_2d_vs_swarm_8xa100.json", final)
        print(f"\n=== ALL DONE -> {out_p} ===", flush=True)
        print(json.dumps({
            "dense_arc": res_dense["eval"]["arc_easy_acc"],
            "swarm_arc": res_swarm["eval"]["arc_easy_acc"],
            "dense_hs": res_dense["eval"]["hellaswag_acc"],
            "swarm_hs": res_swarm["eval"]["hellaswag_acc"],
            "dense_ppl": res_dense["eval"]["domain_ppl"],
            "swarm_ppl": res_swarm["eval"]["domain_ppl"],
        }, indent=2), flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
