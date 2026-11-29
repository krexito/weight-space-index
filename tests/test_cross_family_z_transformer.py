"""CPU unit tests for auto_split_depth_geometry (cross-family acyclic DAG invariants)."""
from __future__ import annotations

from scripts.experiment_cross_family_z_transformer_loop import auto_split_depth_geometry


def test_auto_split_depth_geometry_acyclic_across_depths() -> None:
    for n_layers in (12, 24, 28, 32, 36):
        g = auto_split_depth_geometry(n_layers)
        assert max(g["read_layers"]) < g["core_start"], f"Read overlaps core for {n_layers}L"
        assert g["router_layer"] == g["core_start"] - 1
        assert all(g["core_start"] <= l < g["core_end"] for l in g["write_attn_layers"])
        assert g["core_end"] < n_layers

    # Exact Llama-3.2-3B (28L) check
    g28 = auto_split_depth_geometry(28)
    assert g28["core_start"] == 14
    assert g28["core_end"] == 24
    assert g28["router_layer"] == 13
    assert g28["read_layers"] == [0, 4, 9, 13]
    assert g28["write_attn_layers"] == [14, 16, 18, 20, 22]
