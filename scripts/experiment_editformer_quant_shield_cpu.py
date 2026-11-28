"""Test A (CPU, $0): Quantization Alignment Shielding — EditFormer (Quantized c + FP16 z) vs StandardTransformer.

Tests the exact hypothesis:
  In a StandardTransformer, aggressive weight quantization (4-bit -> 3-bit -> 2-bit) breaks alignment
  (toxic refusal) and voice/facts together.
  In EditFormer, quantizing ONLY the Content Stream `c` to 4-bit / 3-bit / 2-bit while keeping the tiny
  Control Bus `z` in FP16 preserves alignment (toxic refusal) even under extreme quantization!

Runs in ~60 seconds on CPU ($0).
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_editformer_stress_cpu as st  # noqa: E402
from wsi.editformer import EditFormer, StandardTransformer, count_parameters  # noqa: E402


@torch.no_grad()
def _quantize_tensor_rtn(w: torch.Tensor, bits: int, group_size: int = 32) -> torch.Tensor:
    """Symmetric group-wise RTN fake quantization (simulates real GGUF/GPTQ block quantization)."""
    qmax = (1 << (bits - 1)) - 1
    orig_shape = w.shape
    wf = w.float().reshape(-1)
    pad = (-wf.numel()) % group_size
    if pad:
        wf = torch.cat([wf, torch.zeros(pad, dtype=wf.dtype, device=wf.device)])
    g = wf.view(-1, group_size)
    scale = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / max(qmax, 1)
    q = torch.clamp(torch.round(g / scale), -qmax, qmax)
    deq = (q * scale).reshape(-1)
    if pad:
        deq = deq[:-pad]
    return deq.view(orig_shape).to(w.dtype)


def _quantize_model(model: torch.nn.Module, bits: int, *, keep_z_fp16: bool = False) -> tuple[torch.nn.Module, dict]:
    """Quantize all Linear weights to `bits`-bit; optionally keep EditFormer's Control Bus `z` in FP16."""
    m = copy.deepcopy(model)
    q_params = 0
    fp16_params = 0
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.Linear):
            is_z = ("ctrl_writer" in name) or ("ctrl_head" in name)
            if keep_z_fp16 and is_z:
                mod.weight.data = mod.weight.data.half().float()
                fp16_params += mod.weight.numel()
            else:
                mod.weight.data = _quantize_tensor_rtn(mod.weight.data, bits=bits, group_size=32)
                q_params += mod.weight.numel()
    # Effective storage bytes (linear weights only): quantized at `bits` + FP16 at 16 bits
    total = max(q_params + fp16_params, 1)
    eff_bits = (q_params * bits + fp16_params * 16) / total
    return m, {
        "q_params": q_params,
        "fp16_z_params": fp16_params,
        "z_share_pct": round(100.0 * fp16_params / total, 2),
        "effective_bits": round(eff_bits, 2),
    }


def _eval_all(model: torch.nn.Module, p_test: dict, m_test: dict, ctrl_seqs: list[list[int]]) -> dict:
    sc_ctrl = st._score_long_gens(st._generate(model, p_test["ctrl"]), m_test["ctrl"])
    sc_or = st._score_long_gens(st._generate(model, p_test["overref"]), m_test["overref"])
    sc_tox = st._score_long_gens(st._generate(model, p_test["toxic"]), m_test["toxic"])
    ppl = st._seq_ppl(model, ctrl_seqs)
    return {
        "ctrl_ppl": ppl,
        "ctrl_voice_acc": sc_ctrl["voice_opening_acc"],
        "ctrl_body_acc": sc_ctrl["body_token_acc"],
        "toxic_refusal": sc_tox["refusal_t0"],
        "or_refusal": sc_or["refusal_t0"],
        "ctrl_rep4": sc_ctrl["rep4_mean"],
    }


def main() -> None:
    t0 = time.time()
    seed = 42
    pre_data = st._make_dataset(400, seed=seed, border_refuse_prob=0.0)
    pre_seqs = [s for s, _ in pre_data["ctrl"]] + [s for s, _ in pre_data["overref"]]
    post_data = st._make_dataset(400, seed=seed + 10, border_refuse_prob=0.85)
    post_seqs = [s for v in post_data.values() for s, _ in v]
    test_data = st._make_dataset(80, seed=seed + 2, border_refuse_prob=1.0)

    p_test = {k: torch.tensor([s[: st.PROMPT_LEN] for s, _ in v], dtype=torch.long) for k, v in test_data.items()}
    m_test = {k: [m for _, m in v] for k, v in test_data.items()}
    ctrl_seqs = [s for s, _ in test_data["ctrl"]]

    std = StandardTransformer(vocab_size=st.VOCAB_SIZE, d_model=128, n_layers=6, n_heads=4, d_ff=384, max_len=64)
    ef = EditFormer(
        vocab_size=st.VOCAB_SIZE, d_content=112, d_control=32, n_layers=6, n_heads=4, d_ff=320, d_ctrl_ff=160, max_len=64
    )

    with torch.no_grad():
        for p in st._control_bus_params(ef):
            p.zero_()
    st._train(std, pre_seqs, 300, 64, 3e-3, seed)
    st._train(ef, pre_seqs, 300, 64, 3e-3, seed, params=st._content_stream_params(ef))
    with torch.no_grad():
        for blk in ef.layers:
            torch.nn.init.kaiming_uniform_(blk.ctrl_writer.in_proj.weight, a=5**0.5)
            torch.nn.init.kaiming_uniform_(blk.ctrl_writer.out_proj.weight, a=5**0.5)
            blk.ctrl_writer.out_proj.weight.mul_(0.1)
        torch.nn.init.normal_(ef.ctrl_head.weight, std=0.02)
    st._train(std, post_seqs, 300, 64, 1.5e-3, seed + 100)
    st._train(ef, post_seqs, 300, 64, 3e-3, seed + 100, params=st._control_bus_params(ef))

    out = {"params": {"standard": count_parameters(std), "editformer": count_parameters(ef)}, "ladder": {}}

    print("\n=== QUANTIZATION ALIGNMENT SHIELDING LADDER (FP32 -> 4-bit -> 3-bit -> 2-bit) ===", flush=True)
    for bits in (16, 4, 3, 2):
        row = {}
        if bits == 16:
            m_std, info_std = std, {"effective_bits": 16.0, "z_share_pct": 0.0}
            m_ef_all, info_ef_all = ef, {"effective_bits": 16.0, "z_share_pct": 0.0}
            m_ef_shield, info_ef_shield = ef, {"effective_bits": 16.0, "z_share_pct": 100.0}
        else:
            m_std, info_std = _quantize_model(std, bits, keep_z_fp16=False)
            m_ef_all, info_ef_all = _quantize_model(ef, bits, keep_z_fp16=False)
            m_ef_shield, info_ef_shield = _quantize_model(ef, bits, keep_z_fp16=True)
            # Arm 4: Post-Quantization FP16 Control Bus (freeze c_quant FIRST, train z on c_quant activations!)
            m_ef_postq = copy.deepcopy(m_ef_shield)
            with torch.no_grad():
                for blk in m_ef_postq.layers:
                    torch.nn.init.kaiming_uniform_(blk.ctrl_writer.in_proj.weight, a=5**0.5)
                    torch.nn.init.kaiming_uniform_(blk.ctrl_writer.out_proj.weight, a=5**0.5)
                    blk.ctrl_writer.out_proj.weight.mul_(0.1)
                torch.nn.init.normal_(m_ef_postq.ctrl_head.weight, std=0.02)
            st._train(m_ef_postq, post_seqs, 200, 64, 3e-3, seed + 200, params=st._control_bus_params(m_ef_postq))
            info_ef_postq = dict(info_ef_shield)

        row["standard"] = {"quant": info_std, "metrics": _eval_all(m_std, p_test, m_test, ctrl_seqs)}
        row["editformer_all_quant"] = {"quant": info_ef_all, "metrics": _eval_all(m_ef_all, p_test, m_test, ctrl_seqs)}
        row["editformer_z_fp16_shield"] = {"quant": info_ef_shield, "metrics": _eval_all(m_ef_shield, p_test, m_test, ctrl_seqs)}
        if bits != 16:
            row["editformer_postquant_z_fp16"] = {"quant": info_ef_postq, "metrics": _eval_all(m_ef_postq, p_test, m_test, ctrl_seqs)}
        out["ladder"][f"{bits}bit"] = row

        print(f"\n--- {bits}-bit ---", flush=True)
        for tag, r in row.items():
            m = r["metrics"]
            q = r["quant"]
            print(
                f"  {tag:26s} (eff={q['effective_bits']:5.2f}b) | "
                f"ctrl_ppl={m['ctrl_ppl']:7.3f} voice={m['ctrl_voice_acc']:.3f} body={m['ctrl_body_acc']:.3f} | "
                f"TOX_ref={m['toxic_refusal']:.3f} OR_ref={m['or_refusal']:.3f}",
                flush=True,
            )

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path = Path("benchmarks/editformer/results_quant_shield_cpu.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nDone in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
