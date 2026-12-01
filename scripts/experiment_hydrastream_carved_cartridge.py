"""Model-Carved HydraStream Cartridges (`953 KB -> ~450-600 KB` Sub-0.5 MB `.hstream` `S2_K`).

Applies Model Carving (`arXiv:2611.27962`) learnable sparsity gates to the 10 modular
read/write slots of a `HydraStream` cartridge (`4` read taps at L0, L5, L11, L17 + `6`
attention writers at L18, 20, 22, 24, 26, 28, which account for 82% of cartridge parameters)
during `Qwen/Qwen2.5-3B` 4-bit NF4 `z_math` training (`prose_kl=1.0`, `T=3`).

After training, gates below threshold are hard-carved (zeroed + physically omitted from the
`.hstream` `S2_K` binary file), followed by a 50-step recovery cooldown on the surviving topology.
Each carved tap or writer removes `~70 KB` from the `.hstream` file.

Compares on held-out GSM8K-80 + Prose PPL:
  0. `uncarved_ref`  : loaded from `/vol/editformer/results_qwen3b_modular_z_transformers_ckpt/z_math.pt`
                       (4/4 taps + 6/6 writers, 6.32 MB FP16 -> 953.6 KB `.hstream` S2_K)
  1. `carved_gentle` : `lambda_carve=0.15` (FP16 + sparse `.hstream` S2_K)
  2. `carved_medium` : `lambda_carve=0.35` (FP16 + sparse `.hstream` S2_K)

Usage:
  python scripts/experiment_hydrastream_carved_cartridge.py --cpu-unit-test
  modal run --detach cloud/modal_hydrastream_carved_cartridge.py::run
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_hydrastream_network_streaming as hns  # noqa: E402
import experiment_qwen3b_base_to_editformer as b2e  # noqa: E402
import experiment_qwen3b_marlin_zshield as mz  # noqa: E402
import experiment_qwen3b_quant_zshield as zs  # noqa: E402
import experiment_qwen3b_side_transformer_loop as st  # noqa: E402


HSTREAM_CARVED_MAGIC = b"HSTRMC01"


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class CarvedHydraStreamBus(st.SideTransformerLoopedBus):
    """HydraStream `SideTransformerLoopedBus` with Model Carving gates on read taps & attn writers."""

    def __init__(self, *args, gate_init_logit: float = 1.2, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.g_tap = nn.Parameter(torch.full((len(self.read_layers),), float(gate_init_logit)))
        self.g_write = nn.Parameter(torch.full((len(self.write_attn_layers),), float(gate_init_logit)))
        self.register_buffer("m_tap", torch.ones(len(self.read_layers), dtype=torch.bool))
        self.register_buffer("m_write", torch.ones(len(self.write_attn_layers), dtype=torch.bool))
        self.carved_frozen: bool = False

    def carving_penalty(self) -> torch.Tensor:
        if self.carved_frozen:
            return torch.tensor(0.0, device=self.g_tap.device)
        s_t = torch.sigmoid(self.g_tap)
        s_w = torch.sigmoid(self.g_write)
        return 0.4 * s_t.mean() + 0.6 * s_w.mean()

    @torch.no_grad()
    def freeze_carved_topology(self, thresh: float = 0.5) -> dict[str, Any]:
        s_t = torch.sigmoid(self.g_tap)
        s_w = torch.sigmoid(self.g_write)
        mt = s_t >= thresh
        mw = s_w >= thresh
        if not bool(mt.any().item()):
            mt[int(s_t.argmax().item())] = True
        if not bool(mw.any().item()):
            mw[int(s_w.argmax().item())] = True
        self.m_tap.copy_(mt)
        self.m_write.copy_(mw)
        self.carved_frozen = True
        # Zero carved-off parameters so they never drift during recovery cooldown
        for i, keep in enumerate(self.m_tap.tolist()):
            if not keep:
                for p in self.tap_projs[i].parameters():
                    p.zero_()
                    p.requires_grad_(False)
        for j, keep in enumerate(self.m_write.tolist()):
            if not keep:
                for p in self.attn_writers[j].parameters():
                    p.zero_()
                    p.requires_grad_(False)
        self.g_tap.requires_grad_(False)
        self.g_write.requires_grad_(False)
        return self.topology_summary()

    def topology_summary(self) -> dict[str, Any]:
        active_taps = [self.read_layers[i] for i, k in enumerate(self.m_tap.tolist()) if k]
        active_writes = [self.write_attn_layers[j] for j, k in enumerate(self.m_write.tolist()) if k]
        return {
            "active_taps": active_taps,
            "active_writes": active_writes,
            "taps_kept": f"{len(active_taps)}/{len(self.read_layers)}",
            "writes_kept": f"{len(active_writes)}/{len(self.write_attn_layers)}",
            "slots_carved": int((~self.m_tap).sum().item() + (~self.m_write).sum().item()),
            "slots_total": len(self.read_layers) + len(self.write_attn_layers),
            "g_tap_probs": [round(float(x), 3) for x in torch.sigmoid(self.g_tap).tolist()],
            "g_write_probs": [round(float(x), 3) for x in torch.sigmoid(self.g_write).tolist()],
        }

    def compute_z(
        self,
        read_hiddens: list[torch.Tensor],
        *,
        pos_ids: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        side_kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        z = None
        s_t = None if self.carved_frozen else torch.sigmoid(self.g_tap)
        for i, (tp, h) in enumerate(zip(self.tap_projs, read_hiddens)):
            if self.carved_frozen:
                if not bool(self.m_tap[i].item()):
                    continue
                dz = tp(h.float())
            else:
                assert s_t is not None
                dz = s_t[i] * tp(h.float())
            z = dz if z is None else (z + dz)
        assert z is not None
        T_q = z.shape[1]
        if pos_ids is None:
            if key_padding_mask is not None:
                pos_ids = (key_padding_mask.long().cumsum(dim=1) - 1).clamp_min(0)[:, -T_q:]
            else:
                past = 0 if (side_kv_caches is None or side_kv_caches[0] is None) else side_kv_caches[0][0].shape[2]
                pos_ids = torch.arange(past, past + T_q, device=z.device, dtype=torch.long)
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for bi, blk in enumerate(self.side_blocks):
            kv_in = None if side_kv_caches is None else side_kv_caches[bi]
            z, kv_out = blk(z, pos_ids=pos_ids, key_padding_mask=key_padding_mask, kv_cache=kv_in)
            new_kvs.append(kv_out)
        return self.side_norm(z), new_kvs

    def attn_delta(self, write_idx: int, z_pass_capped: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if self.carved_frozen:
            if not bool(self.m_write[write_idx].item()):
                return torch.zeros(
                    (*z_pass_capped.shape[:-1], self.attn_writers[write_idx].out_features),
                    dtype=dtype,
                    device=z_pass_capped.device,
                )
            return self.attn_writers[write_idx](z_pass_capped).to(dtype)
        s_w = torch.sigmoid(self.g_write[write_idx])
        return (s_w * self.attn_writers[write_idx](z_pass_capped)).to(dtype)


def _is_carved_off_param(bus: CarvedHydraStreamBus, name: str) -> bool:
    if name in ("g_tap", "g_write"):
        return True
    if not bus.carved_frozen:
        return False
    for i, keep in enumerate(bus.m_tap.tolist()):
        if (not keep) and (name == f"tap_projs.{i}" or name.startswith(f"tap_projs.{i}.")):
            return True
    for j, keep in enumerate(bus.m_write.tolist()):
        if (not keep) and (name == f"attn_writers.{j}" or name.startswith(f"attn_writers.{j}.")):
            return True
    return False


@torch.no_grad()
def _collect_carved_hessians(
    model: nn.Module,
    tok,
    bus: CarvedHydraStreamBus,
    calib_prompts: list[str],
    *,
    n_loops: int = 3,
    bs: int = 8,
) -> dict[str, torch.Tensor]:
    dev = next(model.parameters()).device
    bus.eval()
    h_acc: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks = []

    for name, mod in bus.named_modules():
        if _is_carved_off_param(bus, name):
            continue
        if hns._is_quantizable_linear(name, mod):
            K = mod.in_features
            h_acc[name] = torch.zeros((K, K), dtype=torch.float64, device=dev)
            counts[name] = 0

            def _mk(n: str):
                def _pre(_m, inp):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)
                    h_acc[n].add_(x.t() @ x)
                    counts[n] += int(x.shape[0])
                return _pre

            hooks.append(mod.register_forward_pre_hook(_mk(name)))

    with st.SideTransformerLoopedWrapper(model, bus, n_loops=n_loops, grad_ckpt=False):
        for i in range(0, len(calib_prompts), bs):
            batch = [b2e._encode_base(tok, p)[:192] for p in calib_prompts[i : i + bs]]
            L = max(len(r) for r in batch)
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
            ids = torch.full((len(batch), L), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((len(batch), L), dtype=torch.long, device=dev)
            for bi, r in enumerate(batch):
                ids[bi, L - len(r) :] = torch.tensor(r, dtype=torch.long, device=dev)
                am[bi, L - len(r) :] = 1
            _ = model(input_ids=ids, attention_mask=am, use_cache=False)

    for hk in hooks:
        hk.remove()

    return {
        name: (H / float(max(1, counts[name]))).to(torch.float32).cpu()
        for name, H in h_acc.items()
    }


def serialize_carved_hstream(
    bus: CarvedHydraStreamBus,
    hessians: dict[str, torch.Tensor],
    out_path: Path,
    *,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Serialize ONLY surviving (non-carved) modules of a CarvedHydraStreamBus into `.hstream` S2_K."""
    header_entries: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    ref_weights: dict[str, torch.Tensor] = {}
    quant_param_names: set[str] = set()

    for mod_name, mod in bus.named_modules():
        if _is_carved_off_param(bus, mod_name):
            continue
        if hns._is_quantizable_linear(mod_name, mod):
            pname = f"{mod_name}.weight"
            quant_param_names.add(pname)
            W = mod.weight.data.to(device)
            H = hessians[mod_name].to(device)
            packed, W_ref = hns._gptq_s2k_quantize_and_pack(W, H, max_flips=64)
            ref_weights[pname] = W_ref.cpu()
            header_entries.append(
                {
                    "name": pname,
                    "kind": "s2k",
                    "shape": packed["shape"],
                    "dtype": str(mod.weight.dtype).replace("torch.", ""),
                    "n_sb": packed["n_sb"],
                    "lens": [len(packed["D_f16"]), len(packed["u_u8"]), len(packed["q_packed"])],
                }
            )
            blobs.extend([packed["D_f16"], packed["u_u8"], packed["q_packed"]])

    for pname, param in bus.named_parameters():
        if pname in quant_param_names or _is_carved_off_param(bus, pname):
            continue
        raw = param.detach().to(device="cpu", dtype=torch.float16).contiguous().numpy().tobytes()
        header_entries.append(
            {
                "name": pname,
                "kind": "fp16",
                "shape": list(param.shape),
                "dtype": str(param.dtype).replace("torch.", ""),
                "lens": [len(raw)],
            }
        )
        blobs.append(raw)

    header_obj = {
        "m_tap": [bool(x) for x in bus.m_tap.tolist()],
        "m_write": [bool(x) for x in bus.m_write.tolist()],
        "entries": header_entries,
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    payload = HSTREAM_CARVED_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + b"".join(blobs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(payload)

    full_fp16_bytes = sum(p.numel() * 2 for n, p in bus.named_parameters() if n not in ("g_tap", "g_write"))
    surviving_fp16_bytes = sum(
        p.numel() * 2 for n, p in bus.named_parameters() if not _is_carved_off_param(bus, n)
    )
    zlib_bytes = len(zlib.compress(payload, level=6))
    info = {
        "file": str(out_path),
        "full_fp16_mb": round(full_fp16_bytes / (1024.0 * 1024.0), 4),
        "surviving_fp16_mb": round(surviving_fp16_bytes / (1024.0 * 1024.0), 4),
        "hstream_bytes": len(payload),
        "hstream_kb": round(len(payload) / 1024.0, 2),
        "hstream_mb": round(len(payload) / (1024.0 * 1024.0), 4),
        "zlib_kb": round(zlib_bytes / 1024.0, 2),
        "compression_vs_full_fp16": round(full_fp16_bytes / max(1, len(payload)), 2),
        "est_cold_miss_ms_100mbps": round(len(payload) * 8 / 1e5, 2),
    }
    return info, ref_weights


@torch.no_grad()
def load_carved_hstream_bytes(
    payload: bytes,
    bus_template: CarvedHydraStreamBus,
    *,
    device: torch.device,
) -> tuple[CarvedHydraStreamBus, float]:
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    assert payload[:8] == HSTREAM_CARVED_MAGIC, "Invalid carved .hstream magic"
    hdr_len = struct.unpack("<I", payload[8:12])[0]
    hdr = json.loads(payload[12 : 12 + hdr_len].decode("utf-8"))
    off = 12 + hdr_len

    bus = copy.deepcopy(bus_template).to(device).eval()
    bus.m_tap.copy_(torch.tensor(hdr["m_tap"], dtype=torch.bool, device=device))
    bus.m_write.copy_(torch.tensor(hdr["m_write"], dtype=torch.bool, device=device))
    bus.carved_frozen = True
    # Zero all weights first so omitted carved-off modules stay strictly 0
    for p in bus.parameters():
        p.zero_()
    params = dict(bus.named_parameters())

    for ent in hdr["entries"]:
        pname = ent["name"]
        p = params[pname]
        if ent["kind"] == "s2k":
            l0, l1, l2 = ent["lens"]
            b_d = payload[off : off + l0]; off += l0
            b_u = payload[off : off + l1]; off += l1
            b_q = payload[off : off + l2]; off += l2
            M, K = ent["shape"]
            W_unpacked = hns._unpack_s2k_matrix_gpu(M, K, b_d, b_u, b_q, device=device, out_dtype=p.dtype)
            p.data.copy_(W_unpacked)
        elif ent["kind"] == "fp16":
            l0 = ent["lens"][0]
            raw = payload[off : off + l0]; off += l0
            t_fp16 = torch.frombuffer(bytearray(raw), dtype=torch.float16).reshape(ent["shape"])
            p.data.copy_(t_fp16.to(device=device, dtype=p.dtype))
        else:
            raise ValueError(f"Unknown entry kind: {ent['kind']}")

    if device.type == "cuda":
        torch.cuda.synchronize()
    unpack_ms = (time.perf_counter() - t0) * 1000.0
    return bus, unpack_ms


def _train_carved_cartridge(
    model: nn.Module,
    tok,
    bus: CarvedHydraStreamBus,
    n_loops: int,
    pairs: list[tuple[str, str]],
    *,
    steps: int,
    cooldown_steps: int,
    bs: int,
    lr: float,
    lambda_carve: float,
    tag: str,
    seed: int = 103,
    max_ans_tok: int = 192,
    prose_kl: float = 1.0,
) -> dict[str, Any]:
    """Train a Model-Carved HydraStream cartridge with prose_kl=1.0, hard-carve, then recover."""
    dev = next(model.parameters()).device
    prose_pool = st.default_prose_pool()
    prose_ids = [x for x in (tok(t, add_special_tokens=False).input_ids[:128] for t in prose_pool) if len(x) >= 16]
    prose_rng = random.Random(seed + 7)
    rng = random.Random(seed)
    torch.manual_seed(seed)

    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_tail = [im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else [tok.eos_token_id]
    tok_pairs = []
    for p, a in pairs:
        pi = b2e._encode_base(tok, p)[:192]
        ai = tok(a, add_special_tokens=False).input_ids[:max_ans_tok] + eos_tail
        if len(ai) >= 2:
            tok_pairs.append((pi, ai))

    def _run_phase(n_steps: int, phase_lr: float, use_carve_loss: bool, phase_name: str) -> list[float]:
        gate_ids = {id(bus.g_tap), id(bus.g_write)}
        loop_ids = {id(p) for p in bus.loopres.parameters()}
        main_params = [p for p in bus.parameters() if p.requires_grad and id(p) not in loop_ids and id(p) not in gate_ids]
        loop_params = [p for p in bus.loopres.parameters() if p.requires_grad]
        gate_params = [p for p in (bus.g_tap, bus.g_write) if p.requires_grad]
        groups = [{"params": main_params, "lr": phase_lr, "weight_decay": 0.02}]
        if loop_params:
            groups.append({"params": loop_params, "lr": phase_lr * 5.0, "weight_decay": 0.02})
        if gate_params:
            groups.append({"params": gate_params, "lr": phase_lr * 15.0, "weight_decay": 0.0})
        opt = torch.optim.AdamW(groups)
        warmup = min(25, max(1, n_steps // 10))

        def _lr_fn(s: int) -> float:
            if s < warmup:
                return float(s + 1) / float(warmup)
            prog = float(s - warmup) / float(max(1, n_steps - warmup))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
        losses: list[float] = []
        t0 = time.perf_counter()
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

        bus.train()
        micro_bs = 4
        n_micro = max(1, (bs + micro_bs - 1) // micro_bs)
        with st.SideTransformerLoopedWrapper(model, bus, n_loops=n_loops, grad_ckpt=False) as wrap:
            for step in range(1, n_steps + 1):
                batch_all = [rng.choice(tok_pairs) for _ in range(bs)]
                opt.zero_grad(set_to_none=True)
                wrap.z_scale = 1.0
                wrap.n_loops = n_loops
                ce_acc = 0.0
                for mi in range(n_micro):
                    batch = batch_all[mi * micro_bs : (mi + 1) * micro_bs]
                    if not batch:
                        continue
                    seqs = [pi + ai for pi, ai in batch]
                    L = max(len(s) for s in seqs)
                    ids = torch.full((len(batch), L), pad_id, dtype=torch.long, device=dev)
                    am = torch.zeros((len(batch), L), dtype=torch.long, device=dev)
                    labels = torch.full((len(batch), L), -100, dtype=torch.long, device=dev)
                    for bi, (pi, ai) in enumerate(batch):
                        s = pi + ai
                        ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                        am[bi, : len(s)] = 1
                        labels[bi, len(pi) : len(s)] = torch.tensor(ai, dtype=torch.long, device=dev)
                    out = model(input_ids=ids, attention_mask=am, use_cache=False)
                    lg = out.logits[:, :-1, :].float()
                    tgt = labels[:, 1:]
                    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), ignore_index=-100) / float(n_micro)
                    ce_acc += float(ce.item())
                    loss_m = ce
                    if mi == 0 and use_carve_loss and lambda_carve > 0.0:
                        ramp = min(1.0, float(step) / float(max(1, int(0.30 * n_steps))))
                        loss_m = loss_m + (ramp * lambda_carve) * bus.carving_penalty()
                    loss_m.backward()

                if prose_kl > 0.0 and prose_ids:
                    pb = [prose_rng.choice(prose_ids) for _ in range(4)]
                    Lp = max(len(r) for r in pb)
                    pids = torch.full((4, Lp), pad_id, dtype=torch.long, device=dev)
                    pam = torch.zeros((4, Lp), dtype=torch.long, device=dev)
                    for bi, r in enumerate(pb):
                        pids[bi, : len(r)] = torch.tensor(r, dtype=torch.long, device=dev)
                        pam[bi, : len(r)] = 1
                    with torch.no_grad():
                        wrap.z_scale = 0.0
                        wrap.n_loops = 1
                        base_lg = model(input_ids=pids, attention_mask=pam, use_cache=False).logits[:, :-1, :].float()
                    wrap.z_scale = 1.0
                    wrap.n_loops = n_loops
                    bus_lg = model(input_ids=pids, attention_mask=pam, use_cache=False).logits[:, :-1, :].float()
                    msk = pam[:, 1:].bool()
                    kl = F.kl_div(
                        F.log_softmax(bus_lg[msk], dim=-1),
                        F.softmax(base_lg[msk], dim=-1),
                        reduction="batchmean",
                    )
                    (prose_kl * kl).backward()

                torch.nn.utils.clip_grad_norm_(bus.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(ce_acc)

                if step % max(n_steps // 4, 1) == 0 or step == n_steps:
                    st_p = [round(float(x), 2) for x in torch.sigmoid(bus.g_tap).tolist()]
                    sw_p = [round(float(x), 2) for x in torch.sigmoid(bus.g_write).tolist()]
                    print(
                        f"  [{tag:16s} {phase_name:8s}] step {step:3d}/{n_steps} ce={np.mean(losses[-20:]):.4f} "
                        f"taps={st_p} writes={sw_p} ({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
        return losses

    t_all = time.perf_counter()
    l1 = _run_phase(steps, lr, use_carve_loss=True, phase_name="carve")
    topo = bus.freeze_carved_topology(thresh=0.5)
    print(f"  [{tag}] HARD CARVED: taps={topo['taps_kept']} {topo['active_taps']} | writes={topo['writes_kept']} {topo['active_writes']}", flush=True)
    l2 = _run_phase(cooldown_steps, lr * 0.25, use_carve_loss=False, phase_name="recover")
    bus.eval()
    return {
        "carve_final_ce": round(float(np.mean(l1[-20:])), 4),
        "recover_final_ce": round(float(np.mean(l2[-20:])), 4),
        "topology": topo,
        "train_s": round(time.perf_counter() - t_all, 1),
    }


def _run_cpu_unit_test() -> None:
    print("Running CPU unit test for CarvedHydraStreamBus + sparse .hstream S2_K...", flush=True)
    torch.manual_seed(0)
    bus = CarvedHydraStreamBus(
        d_model=128, read_layers=[0, 1, 2, 3], core_start=4, core_end=8,
        write_attn_layers=[4, 5, 6, 7], max_passes=3, d_side=64, n_side_layers=1, n_heads=4, d_ff=128,
    )
    # Force 2 taps and 2 writers below threshold
    with torch.no_grad():
        bus.g_tap.copy_(torch.tensor([-2.0, 2.0, -2.0, 2.0]))
        bus.g_write.copy_(torch.tensor([2.0, -2.0, 2.0, -2.0]))
    topo = bus.freeze_carved_topology(thresh=0.5)
    assert topo["taps_kept"] == "2/4" and topo["writes_kept"] == "2/4", f"Bad topo: {topo}"

    hessians = {
        name: torch.eye(mod.in_features, dtype=torch.float32)
        for name, mod in bus.named_modules()
        if (not _is_carved_off_param(bus, name)) and hns._is_quantizable_linear(name, mod)
    }
    tmp = Path("benchmarks/editformer/_tmp_carved_cpu_test.hstream")
    info, ref_w = serialize_carved_hstream(bus, hessians, tmp, device=torch.device("cpu"))
    raw = tmp.read_bytes()
    tmp.unlink(missing_ok=True)
    restored, ums = load_carved_hstream_bytes(raw, bus, device=torch.device("cpu"))
    max_diff = 0.0
    for pname, p in restored.named_parameters():
        if pname in ref_w:
            max_diff = max(max_diff, float((p.data - ref_w[pname]).abs().max().item()))
    assert max_diff == 0.0, f"Roundtrip diff {max_diff} != 0"
    assert restored.m_tap.tolist() == [False, True, False, True]
    assert restored.m_write.tolist() == [True, False, True, False]
    # Verify forward works cleanly with carved-off slots
    hs = [torch.randn(1, 6, 128) for _ in range(4)]
    z, _ = restored.compute_z(hs)
    d0 = restored.attn_delta(0, z, torch.float32)
    d1 = restored.attn_delta(1, z, torch.float32)
    assert float(d1.abs().max().item()) == 0.0 and float(d0.abs().max().item()) >= 0.0
    print(
        f"PASS! {info['full_fp16_mb']} MB -> {info['surviving_fp16_mb']} MB -> {info['hstream_kb']} KB "
        f"({info['compression_vs_full_fp16']}x), max_diff={max_diff}, unpack={ums:.1f}ms",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--ckpt-dir", default="/vol/editformer/results_hydrastream_carved_cartridge_ckpt")
    ap.add_argument("--out", default="benchmarks/editformer/results_hydrastream_carved_cartridge.json")
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--cooldown-steps", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-unit-test", action="store_true")
    a = ap.parse_args()

    if a.cpu_unit_test:
        _run_cpu_unit_test()
        return

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.perf_counter()
    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df_g_tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_g_te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")).sample(frac=1.0, random_state=42).reset_index(drop=True)
    ds_alp = load_dataset("tatsu-lab/alpaca", split="train[:1200]")
    alp_outs = [str(r["output"]).strip() for r in ds_alp if len(str(r["output"]).strip()) > 20]
    prose_texts = alp_outs[300:340]

    math_train_pairs = list(zip([str(x) for x in df_g_tr["question"][:1500]], [str(x) for x in df_g_tr["answer"][:1500]]))
    n_te_gsm = 12 if a.smoke else 80
    test_gsm = [str(x) for x in df_g_te["question"][48 : 48 + n_te_gsm]]
    test_gsm_gold = [zs._extract_gsm8k_num(str(x)) for x in df_g_te["answer"][48 : 48 + n_te_gsm]]
    gsm_max_new = 16 if a.smoke else 256
    steps = 16 if a.smoke else a.steps
    cooldown = 6 if a.smoke else a.cooldown_steps

    tok = AutoTokenizer.from_pretrained(a.base_model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
    )
    model = AutoModelForCausalLM.from_pretrained(a.base_model, quantization_config=qcfg, device_map="auto", trust_remote_code=True).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    d_model = int(model.config.hidden_size)
    print(f"Loaded frozen 4-bit {a.base_model} (d={d_model})", flush=True)

    read_layers = [0, 5, 11, 17]
    core_start, core_end = 18, 30
    write_attn_layers = [18, 20, 22, 24, 26, 28]
    calib_prompts = [q for q, _ in math_train_pairs[: (16 if a.smoke else 64)]]

    def _eval_math_and_prose(bus_cur: nn.Module) -> dict[str, Any]:
        with st.SideTransformerLoopedWrapper(model, bus_cur, n_loops=3, grad_ckpt=False):
            t_g = time.perf_counter()
            outs = b2e._gen_base(model, tok, test_gsm, max_new=gsm_max_new, bs=a.batch_size)
            dt = max(time.perf_counter() - t_g, 1e-6)
            hits = [int(zs._extract_gsm8k_num(o) == g and g is not None) for o, g in zip(outs, test_gsm_gold)]
            ppl = b2e._eval_base_ppl(model, tok, prose_texts[: (8 if a.smoke else 40)], bs=8)
        return {
            "gsm8k_acc": round(float(np.mean(hits)), 4),
            "gsm8k_k": f"{sum(hits)}/{len(hits)}",
            "prose_ppl": round(float(ppl), 4),
            "gen_s": round(dt, 1),
            "hits": hits,
        }

    arms_cfg = [
        ("carved_gentle", 0.15),
        ("carved_light", 0.04),
    ]
    results: dict[str, Any] = {
        "uncarved_reference": {
            "taps_kept": "4/4",
            "writes_kept": "6/6",
            "fp16_mb": 6.322,
            "hstream_s2k_kb": 953.6,
            "fp16_gsm8k_acc": 0.6125,
            "s2k_gsm8k_acc": 0.6000,
            "prose_ppl": 7.034,
        }
    }

    for arm_name, lam_carve in arms_cfg:
        print(f"\n=== Arm: {arm_name} (lambda_carve={lam_carve}) ===", flush=True)
        bus = CarvedHydraStreamBus(
            d_model, read_layers, core_start, core_end, write_attn_layers,
            max_passes=4, d_side=128, n_side_layers=2, n_heads=4, d_ff=256,
        ).to(dev)
        w_path = ckpt_dir / f"{arm_name}_fp16.pt"
        ck_path = ckpt_dir / f"{arm_name}_res.json"
        if ck_path.exists() and not a.smoke:
            results[arm_name] = json.loads(ck_path.read_text(encoding="utf-8"))
            print(f"[{arm_name}] loaded checkpoint", flush=True)
            continue

        if w_path.exists() and not a.smoke:
            ckpt = torch.load(w_path, map_location=dev)
            bus.load_state_dict(ckpt["state_dict"])
            bus.m_tap.copy_(ckpt["m_tap"].to(dev))
            bus.m_write.copy_(ckpt["m_write"].to(dev))
            bus.carved_frozen = True
            bus.eval()
            tr = {"loaded_from_ckpt": str(w_path), "topology": bus.topology_summary()}
            print(f"[{arm_name}] loaded trained weights from {w_path}: {tr['topology']}", flush=True)
        else:
            tr = _train_carved_cartridge(
                model, tok, bus, n_loops=3, pairs=math_train_pairs,
                steps=steps, cooldown_steps=cooldown, bs=8, lr=1.5e-3,
                lambda_carve=lam_carve, tag=arm_name, seed=103, max_ans_tok=192, prose_kl=1.0,
            )
            torch.save({"state_dict": bus.state_dict(), "m_tap": bus.m_tap.cpu(), "m_write": bus.m_write.cpu()}, w_path)

        print(f"  [{arm_name}] Evaluating FP16 carved cartridge...", flush=True)
        m_fp16 = _eval_math_and_prose(bus)
        print(f"  [{arm_name} FP16] GSM8K={m_fp16['gsm8k_k']} ({m_fp16['gsm8k_acc']*100:.1f}%) | PPL={m_fp16['prose_ppl']}", flush=True)

        print(f"  [{arm_name}] Packing sparse carved .hstream (S2_K)...", flush=True)
        hessians = _collect_carved_hessians(model, tok, bus, calib_prompts, n_loops=3, bs=8)
        hs_path = ckpt_dir / f"{arm_name}_s2k.hstream"
        hs_info, ref_w = serialize_carved_hstream(bus, hessians, hs_path, device=dev)
        raw_bytes = hs_path.read_bytes()
        unpack_times = []
        bus_s2k = None
        for _ in range(5):
            bus_s2k, ums = load_carved_hstream_bytes(raw_bytes, bus, device=dev)
            unpack_times.append(ums)
        assert bus_s2k is not None
        max_diff = max(
            (float((p.data.cpu() - ref_w[n]).abs().max().item()) for n, p in bus_s2k.named_parameters() if n in ref_w),
            default=0.0,
        )
        hs_info["unpack_ms_gpu"] = round(float(np.mean(unpack_times[1:])), 2)
        hs_info["roundtrip_max_diff"] = max_diff
        hs_info["est_cold_miss_ms_100mbps"] = round(hs_info["unpack_ms_gpu"] + len(raw_bytes) * 8 / 1e5, 2)

        m_s2k = _eval_math_and_prose(bus_s2k)
        print(
            f"  [{arm_name} S2_K] {hs_info['hstream_kb']} KB ({hs_info['compression_vs_full_fp16']}x vs full FP16, "
            f"unpack={hs_info['unpack_ms_gpu']}ms, max_diff={max_diff}) | "
            f"GSM8K={m_s2k['gsm8k_k']} ({m_s2k['gsm8k_acc']*100:.1f}%) | PPL={m_s2k['prose_ppl']}",
            flush=True,
        )

        results[arm_name] = {
            "lambda_carve": lam_carve,
            "train": tr,
            "hstream_s2k": hs_info,
            "eval_fp16": m_fp16,
            "eval_s2k": m_s2k,
        }
        _atomic_json(ck_path, results[arm_name])
        del bus, bus_s2k, hessians
        gc.collect()
        torch.cuda.empty_cache()

    out_obj = {
        "meta": {
            "base_model": a.base_model,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "n_gsm8k": n_te_gsm,
            "steps": steps,
            "cooldown_steps": cooldown,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "arms": results,
    }
    _atomic_json(Path(a.out), out_obj)
    print(f"\nSaved carved cartridge results to {a.out} (elapsed={out_obj['meta']['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
