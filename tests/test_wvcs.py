"""CPU unit tests for `wsi.wvcs` (Git-style version control for `.moipatch` weight commits)."""
from __future__ import annotations

import torch

from wsi.moipatch import Edit, MoIPatch
from wsi.wvcs import WeightRepo


def _toy_patch(module: str, vec: list[float], alpha: float) -> MoIPatch:
    u = torch.tensor(vec, dtype=torch.float32)
    u = u / u.norm()
    return MoIPatch(
        edits=[Edit(module=module, u=u, alpha=alpha, base_sha256="abc", base_dtype="bfloat16", shape=(len(vec), 8))],
        meta={"test": True},
    )


def test_wvcs_init_commit_branch_diff_merge_revert(tmp_path):
    repo = WeightRepo.init(tmp_path / "demo_repo", base_model="Qwen/Qwen3.5-0.8B")
    assert repo.current_branch() == "main"
    assert repo.resolve_ref("HEAD") is None

    # Commit 1 on main
    p1 = _toy_patch("layers.15.mlp.down_proj", [1.0, 0.0, 0.0, 0.0], alpha=6.0)
    c1 = repo.commit(p1, "Fix loops on L15", metrics={"math500": 0.287, "loops": 0.035})
    assert c1["n_edits"] == 1 and c1["patch_kb"] > 0

    # Branch & commit 2 on shared + new module
    repo.branch("fix/sycophancy")
    repo.checkout("fix/sycophancy")
    assert repo.current_branch() == "fix/sycophancy"

    p2 = MoIPatch(
        edits=[
            Edit(
                module="layers.15.mlp.down_proj",
                u=torch.tensor([0.6, 0.8, 0.0, 0.0], dtype=torch.float32),
                alpha=4.0,
                base_sha256="abc",
                base_dtype="bfloat16",
                shape=(4, 8),
            ),
            Edit(
                module="layers.14.mlp.down_proj",
                u=torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32),
                alpha=8.0,
                base_sha256="abc",
                base_dtype="bfloat16",
                shape=(4, 8),
            ),
        ]
    )
    c2 = repo.commit(p2, "Anti-sycophancy on L14/L15", metrics={"math500": 0.285, "syc_cave": 0.21})

    # Semantic diff between main and branch
    d = repo.diff(c1["id"], c2["id"])
    mod_by_name = {m["module"]: m for m in d["modules"]}
    assert mod_by_name["layers.14.mlp.down_proj"]["status"] == "added"
    assert mod_by_name["layers.15.mlp.down_proj"]["status"] == "modified"
    assert abs(mod_by_name["layers.15.mlp.down_proj"]["dir_cosine"] - 0.6) < 1e-4

    # Merge back into main with orthogonalize strategy
    repo.checkout("main")
    m = repo.merge("fix/sycophancy", strategy="orthogonalize", metrics={"math500": 0.29})
    assert len(m["parents"]) == 2
    mp_merged = repo.load_patch(m["id"])
    assert mp_merged is not None and len(mp_merged.edits) == 3
    # Orthogonalized edit on L15 must be perpendicular to c1's L15 direction [1,0,0,0]
    l15_edits = [e for e in mp_merged.edits if e.module == "layers.15.mlp.down_proj"]
    assert abs(float(l15_edits[0].u @ l15_edits[1].u)) < 1e-5

    # Revert merge restores c1 cleanly
    rev = repo.revert(m["id"])
    assert rev["n_edits"] == 1 and rev["modules"] == ["layers.15.mlp.down_proj"]
    assert len(repo.log("main")) == 3  # c1 -> m -> rev
    graph = repo.export_graph()
    assert graph["current_branch"] == "main" and len(graph["commits"]) == 4
