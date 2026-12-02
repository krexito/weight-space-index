"""Native `50% T=1` Tree Self-Speculative Decoding on `HydraStream-2D` (0 extra weights, 0 training).

Combines TWO discoveries:
  1. `HydraStream-2D`'s own `50% T=1` core already has full KV-cache attention (`62-68%` top-1)
     and exact Pass-1 KV reuse (`0.0` invalidation).
  2. Tree verification (`M=11..19` nodes) costs almost zero extra latency (`+3-4%`) on GPU,
     and drafting `W=2..3` frontier nodes per step in ONE batched `50% T=1` pass is also nearly
     free under `bs=1` memory-bandwidth saturation!

Compares on our converged `HydraStream-2D` checkpoints (`curriculum_tok_cooldown.pt` &
`curriculum_flop_cooldown.pt`, ZERO extra training):
  - `AR 100% T=4` (baseline)
  - `Linear 50% T=1` (`W=1, D=4` and `W=1, D=6`)
  - `Native Tree 50% T=1` (`W=2 D=5 [M=11]`, `W=2 D=6 [M=13]`, `W=3 D=6 [M=19]`)

Measures exact `tokens_per_verify`, real `draft_ms` & `verify_ms` scaling on GPU, `42M` tok/s,
and honest `3B` L4 hardware projection using the measured draft/verify ratios.

Usage:
  python scripts/experiment_hydrastream_2d_native_tree.py --cpu-unit-test
  modal run cloud/modal_hydrastream_2d_native_tree.py::run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_hydrastream_2d_amplify as amp  # noqa: E402
import experiment_hydrastream_2d_kl_cooldown as cd  # noqa: E402
import experiment_hydrastream_2d_selfspec as hs2d  # noqa: E402
import experiment_hydrastream_2d_ubtree as ub  # noqa: E402


@torch.no_grad()
def _forward_pass1_50_tree(
    model: amp.HydraStream2DMultiPassLM,
    tokens: torch.Tensor,          # (1, K)
    positions: torch.Tensor,       # (1, K)
    tree_mask: torch.Tensor,       # (K, cur_kv_len + K) bool
    pass1_caches: list[tuple[torch.Tensor, torch.Tensor] | None],
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    """Run ONE batched `50% T=1` pass over `K` frontier tree nodes with exact ancestor mask."""
    max_pos = int(model.pos_emb.num_embeddings) - 1
    h = model.tok_emb(tokens) + model.pos_emb(positions.clamp(max=max_pos)) + model.step_emb[0]
    new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for li, blk in enumerate(model.layers):
        ha, c_new = ub._attn_with_tree_mask(blk.attn, blk.norm1(h), pass1_caches[li], tree_mask)
        h = h + ha
        dh, _ = blk.mlp(blk.norm2(h), width_pct=50)
        h = h + dh
        new_caches.append(c_new)
    logits = model.lm_head(model.norm(h))  # (1, K, V)
    return logits, new_caches


@torch.no_grad()
def decode_native_tree_multipass(
    model: amp.HydraStream2DMultiPassLM,
    prompt_ids: torch.Tensor,  # (1, P)
    new_tokens: int,
    *,
    n_loops: int = 4,
    beam_w: int = 2,
    depth_d: int = 6,
) -> tuple[list[int], float, dict[str, Any]]:
    """100% lossless greedy decoding using Native `50% T=1` Beam-Tree Drafting + `100% T=4` Tree Verify."""
    dev = prompt_ids.device
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    P = prompt_ids.shape[1]

    if use_amp:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Prefill prefix (0..P-1) with exact 100% T=n_loops
    pos_pref = torch.arange(P, device=dev).unsqueeze(0)
    pref_mask = torch.tril(torch.ones((P, P), device=dev, dtype=torch.bool))
    empty_caches: list[list[tuple[torch.Tensor, torch.Tensor] | None]] = [
        [None for _ in range(model.n_layers)] for _ in range(n_loops)
    ]
    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
        logits_p, _, caches = ub.forward_tree_multipass(
            model, prompt_ids, pos_pref, pref_mask, empty_caches, n_loops=n_loops
        )
    cur_tok = int(logits_p[0, -1].argmax().item())
    out = [cur_tok]
    prefix_len = P

    n_verify = 0
    total_accepted = 0
    draft_s = 0.0
    verify_s = 0.0

    while len(out) < new_tokens:
        # 1. Native `50% T=1` Tree Drafting (D batched steps of width W, starting from Pass-1 KV!)
        td0 = time.perf_counter()
        # Start draft Pass-1 KV from the exact committed prefix Pass-1 KV (zero invalidation!)
        d_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [
            caches[0][li] for li in range(model.n_layers)
        ]
        node_toks = [cur_tok]
        node_parents = [-1]
        node_depths = [0]
        # Frontier starts with root (node 0, score 0.0)
        frontier_nodes = [0]
        frontier_scores = [0.0]

        for d_step in range(depth_d):
            K = len(frontier_nodes)
            cur_tree_len = len(node_toks)  # includes frontier nodes already appended
            # Actually, frontier_nodes are the LAST K nodes in node_toks!
            # Wait: d_caches currently holds prefix_len + (cur_tree_len - K) entries!
            f_toks = torch.tensor([[node_toks[nd] for nd in frontier_nodes]], device=dev, dtype=torch.long)
            f_pos = torch.tensor([[prefix_len + node_depths[nd] for nd in frontier_nodes]], device=dev, dtype=torch.long)

            # Build ancestor mask for the K frontier nodes against prefix_len + cur_tree_len
            f_mask = torch.zeros((K, prefix_len + cur_tree_len), device=dev, dtype=torch.bool)
            f_mask[:, :prefix_len] = True
            for r, nd in enumerate(frontier_nodes):
                cur = nd
                while cur != -1:
                    f_mask[r, prefix_len + cur] = True
                    cur = node_parents[cur]

            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                f_logits, d_caches = _forward_pass1_50_tree(model, f_toks, f_pos, f_mask, d_caches)

            logp = F.log_softmax(f_logits[0].float(), dim=-1)  # (K, V)
            # Pick top-beam_w candidates per frontier node, then global top-beam_w across frontier
            top_v, top_i = logp.topk(beam_w, dim=-1)  # (K, W)
            cands: list[tuple[float, int, int]] = []
            top_v_l = top_v.tolist()
            top_i_l = top_i.tolist()
            for r, p_nd in enumerate(frontier_nodes):
                base_sc = frontier_scores[r]
                for c_idx in range(beam_w):
                    cands.append((base_sc + top_v_l[r][c_idx], p_nd, top_i_l[r][c_idx]))
            cands.sort(key=lambda z: z[0], reverse=True)
            chosen = cands[:beam_w]

            next_frontier: list[int] = []
            next_scores: list[float] = []
            for sc, p_nd, tok_id in chosen:
                new_idx = len(node_toks)
                node_toks.append(tok_id)
                node_parents.append(p_nd)
                node_depths.append(d_step + 1)
                next_frontier.append(new_idx)
                next_scores.append(sc)
            frontier_nodes = next_frontier
            frontier_scores = next_scores

        # Build full M-node ancestor mask for verification
        M = len(node_toks)
        tree_mask = torch.zeros((M, prefix_len + M), device=dev, dtype=torch.bool)
        tree_mask[:, :prefix_len] = True
        for i in range(M):
            cur = i
            while cur != -1:
                tree_mask[i, prefix_len + cur] = True
                cur = node_parents[cur]
        draft_s += time.perf_counter() - td0

        # 2. Verify entire M-node tree in ONE `100% T=n_loops` pass
        tv0 = time.perf_counter()
        t_toks = torch.tensor([node_toks], device=dev, dtype=torch.long)
        t_pos = torch.tensor([[prefix_len + d for d in node_depths]], device=dev, dtype=torch.long)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            t_logits, _, new_caches = ub.forward_tree_multipass(
                model, t_toks, t_pos, tree_mask, caches, n_loops=n_loops
            )
        preds = t_logits[0].argmax(dim=-1).tolist()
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

        for nd in accepted_nodes[1:]:
            out.append(node_toks[nd])
            total_accepted += 1
        if len(out) < new_tokens:
            out.append(bonus_tok)
        cur_tok = bonus_tok

        # 4. Slice KV cache to keep ONLY prefix + accepted_nodes
        keep_idx = torch.tensor([prefix_len + nd for nd in accepted_nodes], device=dev, dtype=torch.long)
        for lp in range(n_loops):
            for li in range(model.n_layers):
                k_full, v_full = new_caches[lp][li]
                k_keep = torch.cat([k_full[:, :, :prefix_len, :], k_full[:, :, keep_idx, :]], dim=2)
                v_keep = torch.cat([v_full[:, :, :prefix_len, :], v_full[:, :, keep_idx, :]], dim=2)
                caches[lp][li] = (k_keep, v_keep)
        prefix_len += len(accepted_nodes)
        verify_s += time.perf_counter() - tv0

    if use_amp:
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return out[:new_tokens], dt, {
        "tree_nodes_M": 1 + depth_d * beam_w,
        "tokens_per_verify": round((new_tokens - 1) / max(1, n_verify), 3),
        "accepted_draft_per_verify": round(total_accepted / max(1, n_verify), 3),
        "n_verify_steps": n_verify,
        "draft_ms_avg": round(1000.0 * draft_s / max(1, n_verify), 3),
        "verify_ms_avg": round(1000.0 * verify_s / max(1, n_verify), 3),
    }


def _project_3b_native_tree(
    tpv: float,
    depth_d: int,
    draft_step_ratio: float,
    verify_ratio: float,
) -> dict[str, Any]:
    """Project Native `50% T=1` Tree onto measured 3B L4 timings (`ar=28.35, draft=4.99, verify=25.36`)."""
    ar_tps = 1000.0 / cd.HW_3B_L4["ar_ms"]
    draft_ms = depth_d * cd.HW_3B_L4["draft_ms"] * draft_step_ratio
    verify_ms = cd.HW_3B_L4["verify_hydra_ms"] * verify_ratio
    tps = tpv / ((draft_ms + verify_ms) / 1000.0)
    return {
        "tokens_per_verify": round(tpv, 3),
        "draft_ms_3b": round(draft_ms, 2),
        "verify_ms_3b": round(verify_ms, 2),
        "hydra2d_tree_3b_tok_s": round(tps, 2),
        "hydra2d_tree_3b_speedup": round(tps / ar_tps, 3),
    }


def _run_cpu_unit_test() -> None:
    print("Running CPU unit test for Native 50% T=1 Tree Self-Spec...", flush=True)
    torch.manual_seed(0)
    m = amp.HydraStream2DMultiPassLM(
        vocab_size=128, d_model=64, n_layers=2, n_heads=4, d_ff=192, max_len=64, max_loops=4
    )
    m.eval()
    p = torch.randint(0, 128, (1, 10))
    ref, _ = amp.decode_ar_multipass(m, p, new_tokens=16, n_loops=4)
    for w, d in [(1, 4), (2, 4), (3, 4)]:
        out, _, st = decode_native_tree_multipass(m, p, new_tokens=16, n_loops=4, beam_w=w, depth_d=d)
        assert out == ref, f"Native Tree (W={w}, D={d}) MUST be 100% lossless!"
    print(f"PASS! All (W=1,2,3 x D=4) 100% lossless exact match! (M={st['tree_nodes_M']}, tpv={st['tokens_per_verify']})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", default=[
        "/vol/editformer/results_hydrastream_2d_depth_curriculum_ckpt/curriculum_tok_cooldown.pt",
        "/vol/editformer/results_hydrastream_2d_depth_curriculum_ckpt/curriculum_flop_cooldown.pt",
    ])
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_2d_native_tree.json")
    ap.add_argument("--n-prompts", type=int, default=24)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-unit-test", action="store_true")
    a = ap.parse_args()

    if a.cpu_unit_test:
        _run_cpu_unit_test()
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_prompts = 4 if a.smoke else int(a.n_prompts)
    new_tokens = 32 if a.smoke else int(a.new_tokens)

    t0 = time.perf_counter()
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    va_ids: list[int] = []
    for row in ds_va:
        txt = row["text"].strip()
        if len(txt) > 20:
            va_ids.extend(tok.encode(txt))
            va_ids.append(tok.eos_token_id)
    val_tokens = torch.tensor(va_ids, dtype=torch.long)
    prompt_len = 64
    prompt_stride = prompt_len + new_tokens
    prompts = torch.stack([val_tokens[i * prompt_stride : i * prompt_stride + prompt_len] for i in range(n_prompts)])

    configs = [
        ("linear_W1_D4", 1, 4),
        ("linear_W1_D6", 1, 6),
        ("tree_W2_D5", 2, 5),
        ("tree_W2_D6", 2, 6),
        ("tree_W3_D6", 3, 6),
    ]

    all_models_res: dict[str, Any] = {}
    for ckpt_str in a.ckpts:
        ckpt_path = Path(ckpt_str)
        if not ckpt_path.exists():
            print(f"Skipping missing ckpt: {ckpt_path}", flush=True)
            continue
        tag = ckpt_path.stem
        print(f"\n=== Checkpoint: {tag} ===", flush=True)
        sd = torch.load(ckpt_path, map_location=dev)
        max_len_ckpt = int(sd["pos_emb.weight"].shape[0])
        d_ff_ckpt = int(sd["layers.0.mlp.down_core.weight"].shape[1]) * 2
        model = amp.HydraStream2DMultiPassLM(
            vocab_size=tok.vocab_size, d_model=512, n_layers=4, n_heads=8, d_ff=d_ff_ckpt,
            max_len=max_len_ckpt, mlp_kind="parallel", max_loops=4,
        ).to(dev)
        model.load_state_dict(sd)
        model.eval()

        # Reference AR outputs (in same autocast!)
        ar_outs: list[list[int]] = []
        ar_tot_s = 0.0
        for i in range(n_prompts):
            o, dt = amp.decode_ar_multipass(model, prompts[i : i + 1].to(dev), new_tokens=new_tokens, n_loops=4)
            ar_outs.append(o)
            ar_tot_s += dt
        ar_tps = (n_prompts * new_tokens) / max(ar_tot_s, 1e-6)
        print(f"  [{tag}] AR 100% T=4: {ar_tps:.2f} tok/s", flush=True)

        cfg_res: dict[str, Any] = {"ar_tok_s": round(ar_tps, 2), "configs": {}}
        base_draft_per_step_ms = None
        base_verify_ms = None

        for cname, w, d in configs:
            tot_s = 0.0
            tpvs, d_ms, v_ms = [], [], []
            exact_seqs = 0
            exact_toks = 0
            tot_toks = 0
            for i in range(n_prompts):
                o, dt, st = decode_native_tree_multipass(
                    model, prompts[i : i + 1].to(dev), new_tokens=new_tokens, n_loops=4, beam_w=w, depth_d=d
                )
                tot_s += dt
                tpvs.append(st["tokens_per_verify"])
                d_ms.append(st["draft_ms_avg"])
                v_ms.append(st["verify_ms_avg"])
                if o == ar_outs[i]:
                    exact_seqs += 1
                exact_toks += sum(1 for a_t, b_t in zip(o, ar_outs[i]) if a_t == b_t)
                tot_toks += len(ar_outs[i])

            tps = (n_prompts * new_tokens) / max(tot_s, 1e-6)
            avg_tpv = float(np.mean(tpvs))
            avg_dms = float(np.mean(d_ms))
            avg_vms = float(np.mean(v_ms))
            draft_per_step = avg_dms / float(d)
            if base_draft_per_step_ms is None:
                base_draft_per_step_ms = draft_per_step
                base_verify_ms = avg_vms
            d_ratio = max(1.0, draft_per_step / max(base_draft_per_step_ms, 1e-6))
            v_ratio = max(1.0, avg_vms / max(base_verify_ms, 1e-6))
            p3b = _project_3b_native_tree(avg_tpv, depth_d=d, draft_step_ratio=d_ratio, verify_ratio=v_ratio)

            cfg_res["configs"][cname] = {
                "beam_w": w,
                "depth_d": d,
                "tree_nodes_M": 1 + w * d,
                "tok_s_42m": round(tps, 2),
                "speedup_42m": round(tps / max(ar_tps, 1e-6), 3),
                "tokens_per_verify": round(avg_tpv, 3),
                "draft_ms_avg": round(avg_dms, 3),
                "verify_ms_avg": round(avg_vms, 3),
                "draft_step_ratio": round(d_ratio, 3),
                "verify_ratio": round(v_ratio, 3),
                "exact_seq_match_rate": round(exact_seqs / max(1, n_prompts), 4),
                "exact_tok_match_rate": round(exact_toks / max(1, tot_toks), 4),
                "projected_3b_l4": p3b,
            }
            print(
                f"  [{cname:13s} M={1+w*d:2d}] {tps:6.2f} tok/s ({tps/ar_tps:.3f}x) | "
                f"tok/v={avg_tpv:.3f} (d_ratio={d_ratio:.2f}, v_ratio={v_ratio:.2f}) | "
                f"exact={exact_seqs}/{n_prompts} | 3B L4={p3b['hydra2d_tree_3b_speedup']:.3f}x ({p3b['hydra2d_tree_3b_tok_s']} tok/s)",
                flush=True,
            )
        all_models_res[tag] = cfg_res
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()

    out_obj = {
        "meta": {
            "experiment": "hydrastream_2d_native_tree",
            "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "n_prompts": n_prompts,
            "new_tokens": new_tokens,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "models": all_models_res,
    }
    hs2d._atomic_json(a.out, out_obj)
    print(f"\nALL DONE in {out_obj['meta']['elapsed_s']}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
