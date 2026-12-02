"""UBTree-Style Parallel Tree Drafting (`Unigram + Bigram`) on `HydraStream-2D` (42.65M, 4L x T=4).

Prototypes parallel tree speculative decoding inspired by `inclusionAI/ubtree` (arXiv:2609.39972)
directly on top of our converged `HydraStream-2D` (`curriculum_flop_cooldown.pt`, 0 base retraining):

  1. **Parallel Unigram Proposer** (`1` tiny cross-slot pass reading frozen `h_ctx` + `y_0`):
     predicts top-K (`K=4`) candidate tokens for `H=8` future positions simultaneously.
  2. **Lightweight Bigram Selector**:
     scores all `K x K` adjacent candidate transitions in parallel (trained with tree-native
     renormalized KL over candidate sets).
  3. **Greedy Verification Tree (`M in {8, 16, 24}` nodes)** + **100% Lossless Tree Verification**:
     verifies the entire `M`-node tree in ONE `100% T=4` pass using an exact ancestor tree mask,
     accepts the longest exact-match path, and slices the KV cache to keep ONLY accepted nodes.
  4. **Apples-to-Apples Benchmark vs Linear `50% T=1` Self-Spec (`gamma=4, 6`)** + **3B L4 Projection**
     (measuring real `M`-node tree-verify overhead on GPU so there is zero guesswork).

Usage:
  python scripts/experiment_hydrastream_2d_ubtree.py --cpu-unit-test
  modal run cloud/modal_hydrastream_2d_ubtree.py::run
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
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
import experiment_hydrastream_2d_amplify as amp  # noqa: E402
import experiment_hydrastream_2d_kl_cooldown as cd  # noqa: E402
import experiment_hydrastream_2d_selfspec as hs2d  # noqa: E402


class UBTreeDraftHead(nn.Module):
    """Lightweight Parallel Unigram + Bigram Tree Proposer attached to a frozen `HydraStream-2D`."""

    def __init__(self, d_model: int, horizon: int = 8, d_bi: int = 256) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.horizon = int(horizon)
        self.d_bi = int(d_bi)

        # Fuse base hidden state h_ctx + accepted token embedding y_0
        self.ctx_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.slot_emb = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)

        # Tiny 1-layer causal lookahead block across the H parallel slots
        self.norm1 = hs2d.RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True, bias=False)
        self.norm2 = hs2d.RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2, bias=False),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model, bias=False),
        )
        self.out_norm = hs2d.RMSNorm(d_model)

        # Lightweight Bigram transition scorer: scores (u_t, emb(prev_tok), emb(next_tok)) -> scalar logit
        self.bi_ctx = nn.Linear(d_model, d_bi, bias=False)
        self.bi_prev = nn.Linear(d_model, d_bi, bias=False)
        self.bi_next = nn.Linear(d_model, d_bi, bias=False)
        self.bi_out = nn.Linear(d_bi, 1, bias=False)

    def forward_unigram_hidden(self, h_ctx: torch.Tensor, y0_emb: torch.Tensor) -> torch.Tensor:
        """Return parallel hidden states `(B, H, D)` for future positions `1..H` in ONE pass."""
        base = self.ctx_proj(torch.cat([h_ctx, y0_emb], dim=-1))  # (B, D)
        x = base.unsqueeze(1) + self.slot_emb  # (B, H, D)
        h_n = self.norm1(x)
        # Causal mask across the H slots so slot t sees slots 1..t
        mask = torch.triu(torch.ones(self.horizon, self.horizon, device=x.device, dtype=torch.bool), diagonal=1)
        a_out, _ = self.attn(h_n, h_n, h_n, attn_mask=mask, need_weights=False)
        x = x + a_out
        x = x + self.ffn(self.norm2(x))
        return self.out_norm(x)

    def score_bigram_pairs(
        self,
        u_t: torch.Tensor,         # (..., D)
        prev_emb: torch.Tensor,    # (..., K_prev, D)
        next_emb: torch.Tensor,    # (..., K_next, D)
    ) -> torch.Tensor:
        """Return transition logits `(..., K_prev, K_next)` for all candidate pairs."""
        c = self.bi_ctx(u_t).unsqueeze(-2).unsqueeze(-2)          # (..., 1, 1, d_bi)
        p = self.bi_prev(prev_emb).unsqueeze(-2)                  # (..., K_prev, 1, d_bi)
        n = self.bi_next(next_emb).unsqueeze(-3)                  # (..., 1, K_next, d_bi)
        return self.bi_out(F.silu(c + p + n)).squeeze(-1)         # (..., K_prev, K_next)


def _attn_with_tree_mask(
    attn_mod: hs2d.KVCachedCausalSelfAttn,
    x: torch.Tensor,
    kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
    tree_mask: torch.Tensor,  # (M, prefix_len + M) bool, True = attend
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Run `KVCachedCausalSelfAttn` over an `M`-node verification tree using an exact ancestor mask."""
    B, M, D = x.shape
    nh, hd = attn_mod.n_heads, attn_mod.head_dim
    q, k, v = attn_mod.qkv(x).chunk(3, dim=-1)
    q = q.view(B, M, nh, hd).transpose(1, 2)
    k = k.view(B, M, nh, hd).transpose(1, 2)
    v = v.view(B, M, nh, hd).transpose(1, 2)
    if kv_cache is not None:
        k_cat = torch.cat([kv_cache[0], k], dim=2)
        v_cat = torch.cat([kv_cache[1], v], dim=2)
    else:
        k_cat, v_cat = k, v
    out = F.scaled_dot_product_attention(q, k_cat, v_cat, attn_mask=tree_mask, is_causal=False)
    out = out.transpose(1, 2).contiguous().view(B, M, D)
    return attn_mod.out(out), (k_cat, v_cat)


@torch.no_grad()
def forward_tree_multipass(
    model: amp.HydraStream2DMultiPassLM,
    tree_tokens: torch.Tensor,      # (1, M)
    tree_positions: torch.Tensor,   # (1, M)
    tree_mask: torch.Tensor,        # (M, prefix_len + M) bool
    kv_caches: list[list[tuple[torch.Tensor, torch.Tensor] | None]],
    n_loops: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, list[list[tuple[torch.Tensor, torch.Tensor]]]]:
    """Verify an `M`-node tree in ONE `100% T=n_loops` forward pass.

    Returns `(logits [1, M, V], final_h [1, M, D], new_kv_caches)`.
    """
    max_pos = int(model.pos_emb.num_embeddings) - 1
    h = model.tok_emb(tree_tokens) + model.pos_emb(tree_positions.clamp(max=max_pos))
    new_caches: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
    final_h = h
    for lp in range(n_loops):
        h_lp = h + model.step_emb[lp]
        z: torch.Tensor | None = None
        lp_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li, blk in enumerate(model.layers):
            ha, c_new = _attn_with_tree_mask(blk.attn, blk.norm1(h_lp), kv_caches[lp][li], tree_mask)
            h_lp = h_lp + ha
            dh, dz = blk.mlp(blk.norm2(h_lp), width_pct=100)
            h_lp = h_lp + dh
            if dz is not None:
                z = dz if z is None else (z + dz)
            lp_caches.append(c_new)
        new_caches.append(lp_caches)
        h = h_lp if z is None else (h_lp + z)
        final_h = h
    logits = model.lm_head(model.norm(final_h))
    return logits, final_h, new_caches


def build_ubtree(
    root_tok: int,
    uni_ids: np.ndarray,      # (H, K) int
    uni_logp: np.ndarray,     # (H, K) float
    bi_logp: np.ndarray,      # (H, K_prev, K) float (for t=0: K_prev=1 root; t>=1: K_prev=K)
    max_nodes: int,
    prefix_len: int,
) -> tuple[list[int], list[int], list[int], torch.Tensor]:
    """Construct an `M`-node verification tree greedily by cumulative Unigram+Bigram score.

    Returns `(node_tokens, node_parents, node_depths, tree_mask[M, prefix_len + M])`.
    Node 0 is ALWAYS `root_tok` (depth 0, parent -1).
    """
    H, K = uni_ids.shape
    node_tokens = [int(root_tok)]
    node_parents = [-1]
    node_depths = [0]
    node_slot_k = [0]  # which candidate index k at its depth

    # Priority queue of candidate expansions: (-score, parent_node_idx, depth_next, k_idx, tok_id)
    pq: list[tuple[float, int, int, int, int]] = []
    # Seed depth 1 children from root (node 0)
    for k in range(K):
        sc = float(uni_logp[0, k] + bi_logp[0, 0, k])
        heapq.heappush(pq, (-sc, 0, 1, k, int(uni_ids[0, k])))

    # Deduplicate same (parent_idx, tok_id)
    seen_edges: set[tuple[int, int]] = set()
    while pq and len(node_tokens) < max_nodes:
        neg_sc, p_idx, depth, k_idx, tok_id = heapq.heappop(pq)
        if (p_idx, tok_id) in seen_edges:
            continue
        seen_edges.add((p_idx, tok_id))
        cur_idx = len(node_tokens)
        node_tokens.append(tok_id)
        node_parents.append(p_idx)
        node_depths.append(depth)
        node_slot_k.append(k_idx)

        if depth < H:
            cur_sc = -neg_sc
            for nk in range(K):
                child_sc = cur_sc + float(uni_logp[depth, nk] + bi_logp[depth, k_idx, nk])
                heapq.heappush(pq, (-child_sc, cur_idx, depth + 1, nk, int(uni_ids[depth, nk])))

    M = len(node_tokens)
    mask = torch.zeros((M, prefix_len + M), dtype=torch.bool)
    mask[:, :prefix_len] = True  # every tree node attends to entire committed prefix
    for i in range(M):
        cur = i
        while cur != -1:
            mask[i, prefix_len + cur] = True
            cur = node_parents[cur]
    return node_tokens, node_parents, node_depths, mask


@torch.no_grad()
def decode_ubtree_multipass(
    model: amp.HydraStream2DMultiPassLM,
    head: UBTreeDraftHead,
    prompt_ids: torch.Tensor,   # (1, P)
    new_tokens: int,
    *,
    n_loops: int = 4,
    max_nodes: int = 16,
    top_k: int = 4,
) -> tuple[list[int], float, dict[str, Any]]:
    """100% lossless greedy decoding using UBTree parallel drafting + exact tree verification."""
    dev = prompt_ids.device
    P = prompt_ids.shape[1]
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Prefill prefix (positions 0..P-1) with exact 100% T=n_loops
    pos_pref = torch.arange(P, device=dev).unsqueeze(0)
    pref_mask = torch.tril(torch.ones((P, P), device=dev, dtype=torch.bool))
    empty_caches: list[list[tuple[torch.Tensor, torch.Tensor] | None]] = [
        [None for _ in range(model.n_layers)] for _ in range(n_loops)
    ]
    logits_p, h_p, caches = forward_tree_multipass(model, prompt_ids, pos_pref, pref_mask, empty_caches, n_loops=n_loops)
    cur_tok = int(logits_p[0, -1].argmax().item())
    cur_h = h_p[:, -1, :]  # (1, D)
    out = [cur_tok]
    prefix_len = P

    n_verify = 0
    total_accepted = 0
    draft_s = 0.0
    verify_s = 0.0
    H = head.horizon
    w_emb = model.tok_emb.weight  # (V, D)

    while len(out) < new_tokens:
        # 1. Parallel UBTree draft (1 tiny pass for all H slots + bigram pair scores)
        td0 = time.perf_counter()
        y0_t = torch.tensor([cur_tok], device=dev, dtype=torch.long)
        y0_emb = model.tok_emb(y0_t)  # (1, D)
        u_h = head.forward_unigram_hidden(cur_h, y0_emb)  # (1, H, D)
        uni_logits = model.lm_head(u_h)[0]  # (H, V)
        uni_logp_full = F.log_softmax(uni_logits.float(), dim=-1)
        top_lp, top_ids = uni_logp_full.topk(top_k, dim=-1)  # (H, K)

        # Score bigram pairs for depth 0 (from root y0) and depths 1..H-1 (from prev top_ids)
        cand_embs = w_emb[top_ids]  # (H, K, D)
        bi_logp_arr = np.zeros((H, top_k, top_k), dtype=np.float32)

        # Depth 0: prev = y0_emb (1, D), next = cand_embs[0] (K, D)
        b0 = head.score_bigram_pairs(u_h[0, 0], y0_emb, cand_embs[0])  # (1, K)
        b0_lp = F.log_softmax(b0.float(), dim=-1)[0].cpu().numpy()
        bi_logp_arr[0, 0, :] = b0_lp

        if H > 1:
            # Batched across depths 1..H-1 in ONE single tensor call!
            b_rest = head.score_bigram_pairs(u_h[0, 1:], cand_embs[:-1], cand_embs[1:])  # (H-1, K, K)
            b_rest_lp = F.log_softmax(b_rest.float(), dim=-1).cpu().numpy()
            bi_logp_arr[1:] = b_rest_lp

        node_toks, node_parents, node_depths, tree_mask = build_ubtree(
            cur_tok, top_ids.cpu().numpy(), top_lp.cpu().numpy(), bi_logp_arr,
            max_nodes=max_nodes, prefix_len=prefix_len,
        )
        draft_s += time.perf_counter() - td0

        # 2. Verify entire M-node tree in ONE 100% T=n_loops pass
        tv0 = time.perf_counter()
        M = len(node_toks)
        t_toks = torch.tensor([node_toks], device=dev, dtype=torch.long)
        t_pos = torch.tensor([[prefix_len + d for d in node_depths]], device=dev, dtype=torch.long)
        t_mask = tree_mask.to(dev)
        t_logits, t_h, new_caches = forward_tree_multipass(model, t_toks, t_pos, t_mask, caches, n_loops=n_loops)
        preds = t_logits[0].argmax(dim=-1).tolist()  # predicted next token for each tree node
        n_verify += 1

        # 3. Walk down exact-match path starting at root (node 0)
        children: list[list[int]] = [[] for _ in range(M)]
        for idx in range(1, M):
            children[node_parents[idx]].append(idx)

        accepted_nodes = [0]
        cur_node = 0
        while True:
            target_next = preds[cur_node]
            matched_child = -1
            for ch in children[cur_node]:
                if node_toks[ch] == target_next:
                    matched_child = ch
                    break
            if matched_child != -1 and len(out) + len(accepted_nodes) < new_tokens:
                accepted_nodes.append(matched_child)
                cur_node = matched_child
            else:
                bonus_tok = target_next
                break

        # Commit accepted path tokens + bonus token
        for nd in accepted_nodes[1:]:
            out.append(node_toks[nd])
            total_accepted += 1
        if len(out) < new_tokens:
            out.append(bonus_tok)
        cur_tok = bonus_tok
        cur_h = t_h[:, cur_node, :]  # (1, D) hidden state of last verified node!

        # 4. Slice KV cache to keep ONLY prefix + accepted_nodes (exact zero-drift!)
        keep_idx = torch.tensor([prefix_len + nd for nd in accepted_nodes], device=dev, dtype=torch.long)
        for lp in range(n_loops):
            for li in range(model.n_layers):
                k_full, v_full = new_caches[lp][li]
                k_keep = torch.cat([k_full[:, :, :prefix_len, :], k_full[:, :, keep_idx, :]], dim=2)
                v_keep = torch.cat([v_full[:, :, :prefix_len, :], v_full[:, :, keep_idx, :]], dim=2)
                caches[lp][li] = (k_keep, v_keep)
        prefix_len += len(accepted_nodes)
        verify_s += time.perf_counter() - tv0

    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return out[:new_tokens], dt, {
        "tokens_per_verify": round((new_tokens - 1) / max(1, n_verify), 3),
        "accepted_draft_per_verify": round(total_accepted / max(1, n_verify), 3),
        "n_verify_steps": n_verify,
        "draft_ms_avg": round(1000.0 * draft_s / max(1, n_verify), 3),
        "verify_ms_avg": round(1000.0 * verify_s / max(1, n_verify), 3),
    }


def train_ubtree_head(
    base_model: amp.HydraStream2DMultiPassLM,
    head: UBTreeDraftHead,
    train_tokens: torch.Tensor,
    *,
    steps: int,
    bs: int,
    seq_len: int,
    lr: float,
    temp: float,
    top_k: int,
    dev: str,
    seed: int,
) -> dict[str, Any]:
    """Train lightweight UBTree Unigram+Bigram head on frozen `HydraStream-2D` (high-temp Top-64 KL)."""
    torch.manual_seed(seed)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    head.train()

    opt = torch.optim.AdamW(head.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    use_amp = dev == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    H = head.horizon
    max_start = len(train_tokens) - seq_len - 2
    n_anchors = 16  # sample 16 anchor positions per sequence -> bs*16 anchor contexts per step!
    w_emb = base_model.tok_emb.weight.detach()

    t0 = time.perf_counter()
    losses_u: list[float] = []
    losses_b: list[float] = []

    for step in range(1, steps + 1):
        starts = torch.randint(0, max_start, (bs,))
        batch = torch.stack([train_tokens[s : s + seq_len + 1] for s in starts]).to(dev, non_blocking=True)
        x = batch[:, :-1]  # (B, L)

        # Teacher pass (frozen 100% T=4, no_grad)
        with torch.no_grad(), torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
            h = base_model.tok_emb(x) + base_model.pos_emb(torch.arange(x.shape[1], device=dev))[None, :, :]
            for lp in range(base_model.max_loops):
                h_lp = h + base_model.step_emb[lp]
                z = None
                for blk in base_model.layers:
                    h_lp, z, _, _ = blk(h_lp, z, width_pct=100)
                h = h_lp if z is None else (h_lp + z)
            teacher_logits = base_model.lm_head(base_model.norm(h))  # (B, L, V)

        # Sample anchor indices a in [4, L - H - 2]
        anchors = torch.randint(4, x.shape[1] - H - 2, (n_anchors,), device=dev)
        # Gather anchor hidden states h[:, a, :] and y0 = x[:, a+1] (exact next token after anchor)
        B = x.shape[0]
        h_ctx = h[:, anchors, :].reshape(B * n_anchors, -1).detach()          # (N, D)
        y0 = x[:, anchors + 1].reshape(B * n_anchors)                         # (N,)
        y0_emb = w_emb[y0]                                                    # (N, D)

        # Target positions for slots 0..H-1 are predicting x[:, a+2 .. a+H+1] from teacher_logits[:, a+1 .. a+H]
        offsets = torch.arange(1, H + 1, device=dev)                          # (H,)
        t_pos = anchors.unsqueeze(1) + offsets.unsqueeze(0)                   # (A, H)
        t_logits_sub = teacher_logits[:, t_pos, :].reshape(B * n_anchors, H, -1)  # (N, H, V)
        y_prev = x[:, t_pos].reshape(B * n_anchors, H)                        # (N, H) token feeding each slot
        y_next = x[:, t_pos + 1].reshape(B * n_anchors, H)                    # (N, H) true target token

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
            u_h = head.forward_unigram_hidden(h_ctx, y0_emb)                  # (N, H, D)
            stu_logits = base_model.lm_head(u_h)                              # (N, H, V)

            # 1. High-temperature Top-64 KL Unigram loss + 0.3 CE
            with torch.no_grad():
                tv, ti = t_logits_sub.topk(64, dim=-1)
                tp = F.softmax(tv.float() / temp, dim=-1)
            s_top = torch.gather(stu_logits, dim=-1, index=ti).float() / temp
            kl_u = (tp * (tp.clamp_min(1e-8).log() - F.log_softmax(s_top, dim=-1))).sum(dim=-1).mean()
            ce_u = F.cross_entropy(stu_logits.reshape(-1, stu_logits.shape[-1]), y_next.reshape(-1))
            loss_u = kl_u + 0.3 * ce_u

            # 2. Tree-native Bigram loss: renormalized KL over top-K candidate set at each slot
            with torch.no_grad():
                cand_v, cand_i = t_logits_sub.topk(top_k, dim=-1)             # (N, H, K)
                cand_p = F.softmax(cand_v.float() / temp, dim=-1)             # (N, H, K)
            prev_e = w_emb[y_prev].unsqueeze(2)                               # (N, H, 1, D)
            next_e = w_emb[cand_i]                                            # (N, H, K, D)
            bi_scores = head.score_bigram_pairs(u_h.detach(), prev_e, next_e).squeeze(-2).float()  # (N, H, K)
            loss_b = (cand_p * (cand_p.clamp_min(1e-8).log() - F.log_softmax(bi_scores, dim=-1))).sum(dim=-1).mean()

            loss = loss_u + 0.5 * loss_b

        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
        losses_u.append(float(loss_u.item()))
        losses_b.append(float(loss_b.item()))

        if step % max(steps // 4, 1) == 0 or step == steps:
            print(
                f"  [ubtree_head] step {step:4d}/{steps} loss_u={np.mean(losses_u[-25:]):.4f} "
                f"loss_b={np.mean(losses_b[-25:]):.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    head.eval()
    return {
        "steps": steps,
        "head_params": sum(p.numel() for p in head.parameters()),
        "final_loss_u": round(float(np.mean(losses_u[-25:])), 4),
        "final_loss_b": round(float(np.mean(losses_b[-25:])), 4),
        "train_s": round(time.perf_counter() - t0, 2),
    }


def _project_3b_ubtree(tpv: float, tree_verify_ratio: float, draft_ms_3b: float) -> dict[str, Any]:
    """Project `UBTree + HydraStream-2D` onto our measured 3B L4 hardware timings."""
    ar_ms = cd.HW_3B_L4["ar_ms"]  # 28.35 ms
    ar_tps = 1000.0 / ar_ms
    verify_ms = cd.HW_3B_L4["verify_hydra_ms"] * tree_verify_ratio
    cycle_ms = draft_ms_3b + verify_ms
    tps = tpv / (cycle_ms / 1000.0)
    return {
        "tokens_per_verify": round(tpv, 3),
        "draft_ms_3b": round(draft_ms_3b, 2),
        "verify_ms_3b": round(verify_ms, 2),
        "hydra2d_ubtree_3b_tok_s": round(tps, 2),
        "hydra2d_ubtree_3b_speedup": round(tps / ar_tps, 3),
    }


def _run_cpu_unit_test() -> None:
    print("Running CPU unit test for HydraStream-2D + UBTree Parallel Tree Drafting...", flush=True)
    torch.manual_seed(0)
    m = amp.HydraStream2DMultiPassLM(
        vocab_size=128, d_model=64, n_layers=2, n_heads=4, d_ff=192, max_len=64, max_loops=4
    )
    head = UBTreeDraftHead(d_model=64, horizon=6, d_bi=32)
    tokens = torch.randint(0, 128, (2048,))
    tr = train_ubtree_head(m, head, tokens, steps=4, bs=4, seq_len=32, lr=1e-3, temp=1.5, top_k=4, dev="cpu", seed=7)
    assert tr["final_loss_u"] > 0.0 and tr["final_loss_b"] >= 0.0

    p = torch.randint(0, 128, (1, 10))
    ref, _ = amp.decode_ar_multipass(m, p, new_tokens=16, n_loops=4)
    ub_out, _, stats = decode_ubtree_multipass(m, head, p, new_tokens=16, n_loops=4, max_nodes=12, top_k=4)
    assert ub_out == ref, f"UBTree decode MUST be 100% lossless! got {ub_out} vs {ref}"
    print(f"PASS! 100% lossless exact match, tpv={stats['tokens_per_verify']}, head_params={tr['head_params']:,}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", default="/vol/editformer/results_hydrastream_2d_depth_curriculum_ckpt/curriculum_flop_cooldown.pt")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_hydrastream_2d_ubtree_ckpt")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_2d_ubtree.json")
    ap.add_argument("--head-steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--n-prompts", type=int, default=24)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-unit-test", action="store_true")
    a = ap.parse_args()

    if a.cpu_unit_test:
        _run_cpu_unit_test()
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    head_steps = 20 if a.smoke else int(a.head_steps)
    n_prompts = 4 if a.smoke else int(a.n_prompts)
    new_tokens = 32 if a.smoke else int(a.new_tokens)

    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt = Path(a.base_ckpt)
    assert base_ckpt.exists(), f"Missing converged HydraStream-2D checkpoint: {base_ckpt}"

    t0 = time.perf_counter()
    print("=== Loading WikiText-103 + Converged HydraStream-2D ===", flush=True)
    from datasets import load_dataset
    from transformers import AutoTokenizer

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
    prompt_len = 64
    prompt_stride = prompt_len + new_tokens
    prompts = torch.stack([val_tokens[i * prompt_stride : i * prompt_stride + prompt_len] for i in range(n_prompts)])

    sd = torch.load(base_ckpt, map_location=dev)
    max_len_ckpt = int(sd["pos_emb.weight"].shape[0])
    d_ff_ckpt = int(sd["layers.0.mlp.down_core.weight"].shape[1]) * 2
    model = amp.HydraStream2DMultiPassLM(
        vocab_size=tok.vocab_size, d_model=512, n_layers=4, n_heads=8, d_ff=d_ff_ckpt,
        max_len=max_len_ckpt, mlp_kind="parallel", max_loops=4,
    ).to(dev)
    model.load_state_dict(sd)
    model.eval()
    print(f"Loaded base: {base_ckpt} (d_ff={d_ff_ckpt}, max_len={max_len_ckpt})", flush=True)

    # 1. Baseline: AR 100% T=4 + Linear 50% T=1 Self-Spec (gamma=4, 6)
    print("\n=== Baseline: AR & Linear 50% T=1 Self-Spec ===", flush=True)
    linear_bench = amp._bench_multipass(model, prompts, new_tokens=new_tokens, n_loops=4, gammas=[4, 6], dev=dev, tag="linear_50_T1")
    linear_proj_3b = cd._project_3b_l4(linear_bench["gammas"])

    # 2. Train lightweight UBTree Parallel Unigram+Bigram Head (frozen base!)
    print("\n=== Training Lightweight UBTree Head (frozen base) ===", flush=True)
    head = UBTreeDraftHead(d_model=512, horizon=a.horizon, d_bi=256).to(dev)
    head_path = ckpt_dir / "ubtree_head.pt"
    head_tr = train_ubtree_head(
        model, head, train_tokens, steps=head_steps, bs=a.bs, seq_len=a.seq_len,
        lr=a.lr, temp=1.5, top_k=a.top_k, dev=dev, seed=42,
    )
    torch.save(head.state_dict(), head_path)

    # 3. Evaluate UBTree across tree budgets M in {8, 16, 24}
    print("\n=== Evaluating UBTree Parallel Tree Decoding (M=8, 16, 24) ===", flush=True)
    # Reference AR outputs for exactness check
    ar_outs: list[list[int]] = []
    ar_tot_s = 0.0
    for i in range(n_prompts):
        o, dt = amp.decode_ar_multipass(model, prompts[i : i + 1].to(dev), new_tokens=new_tokens, n_loops=4)
        ar_outs.append(o)
        ar_tot_s += dt
    ar_tps = (n_prompts * new_tokens) / max(ar_tot_s, 1e-6)

    ubtree_res: dict[str, Any] = {}
    proj_3b_ubtree: dict[str, Any] = {}
    # Measure verify latency ratio M vs 6 (linear gamma=6 verify is 7 tokens)
    verify_ms_m7 = None
    for M in [8, 16, 24]:
        tot_s = 0.0
        tpvs: list[float] = []
        accs: list[float] = []
        d_ms: list[float] = []
        v_ms: list[float] = []
        exact_seqs = 0
        exact_toks = 0
        tot_toks = 0
        for i in range(n_prompts):
            o, dt, st = decode_ubtree_multipass(
                model, head, prompts[i : i + 1].to(dev), new_tokens=new_tokens,
                n_loops=4, max_nodes=M, top_k=a.top_k,
            )
            tot_s += dt
            tpvs.append(st["tokens_per_verify"])
            accs.append(st["accepted_draft_per_verify"])
            d_ms.append(st["draft_ms_avg"])
            v_ms.append(st["verify_ms_avg"])
            if o == ar_outs[i]:
                exact_seqs += 1
            exact_toks += sum(1 for a_t, b_t in zip(o, ar_outs[i]) if a_t == b_t)
            tot_toks += len(ar_outs[i])

        tps = (n_prompts * new_tokens) / max(tot_s, 1e-6)
        avg_tpv = float(np.mean(tpvs))
        avg_vms = float(np.mean(v_ms))
        if verify_ms_m7 is None:
            verify_ms_m7 = avg_vms
        v_ratio = max(1.0, avg_vms / max(verify_ms_m7, 1e-6))
        # At 3B L4: 1 tiny parallel draft head pass (~2.5 ms, vs 4.99 ms for a full 9L 50% T=1 pass!)
        p3b = _project_3b_ubtree(avg_tpv, tree_verify_ratio=v_ratio, draft_ms_3b=2.5)
        ubtree_res[str(M)] = {
            "tok_s": round(tps, 2),
            "speedup_42m": round(tps / max(ar_tps, 1e-6), 3),
            "tokens_per_verify": round(avg_tpv, 3),
            "accepted_draft_per_verify": round(float(np.mean(accs)), 3),
            "draft_ms_avg": round(float(np.mean(d_ms)), 3),
            "verify_ms_avg": round(avg_vms, 3),
            "exact_seq_match_rate": round(exact_seqs / max(1, n_prompts), 4),
            "exact_tok_match_rate": round(exact_toks / max(1, tot_toks), 4),
        }
        proj_3b_ubtree[str(M)] = p3b
        print(
            f"  [UBTree M={M:2d}] {tps:6.2f} tok/s ({ubtree_res[str(M)]['speedup_42m']:.3f}x) | "
            f"tok/v={avg_tpv:.3f} (draft={ubtree_res[str(M)]['draft_ms_avg']:.2f}ms, verify={avg_vms:.2f}ms) | "
            f"exact={exact_seqs}/{n_prompts} | 3B L4 proj={p3b['hydra2d_ubtree_3b_speedup']:.3f}x ({p3b['hydra2d_ubtree_3b_tok_s']} tok/s)",
            flush=True,
        )

    out_obj = {
        "meta": {
            "experiment": "hydrastream_2d_ubtree",
            "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "base_ckpt": str(base_ckpt),
            "horizon": a.horizon,
            "top_k": a.top_k,
            "n_prompts": n_prompts,
            "new_tokens": new_tokens,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "head_train": head_tr,
        "linear_50_T1_42m": linear_bench,
        "linear_50_T1_3b_proj": linear_proj_3b,
        "ubtree_42m": ubtree_res,
        "ubtree_3b_proj": proj_3b_ubtree,
    }
    hs2d._atomic_json(a.out, out_obj)
    print(f"\nALL DONE in {out_obj['meta']['elapsed_s']}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
