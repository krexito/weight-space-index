"""CPU unit tests for `wsi.wvcs` (Git-style version control for `.moipatch` weight commits + CLI + MCP)."""
from __future__ import annotations

import json

import torch

from wsi import mcp_server as mcp
from wsi.moipatch import Edit, MoIPatch
from wsi.wvcs import WeightRepo, vcs_cli_main


def _toy_patch(module: str, vec: list[float], alpha: float) -> MoIPatch:
    u = torch.tensor(vec, dtype=torch.float32)
    u = u / u.norm()
    return MoIPatch(
        edits=[Edit(module=module, u=u, alpha=alpha, base_sha256="abc", base_dtype="bfloat16", shape=(len(vec), 8))],
        meta={"test": True},
    )


def test_wvcs_staging_diff_branch_merge_revert_and_cli(tmp_path):
    repo_dir = tmp_path / "demo_repo"
    repo = WeightRepo.init(repo_dir, base_model="Qwen/Qwen3.5-0.8B")
    assert repo.current_branch() == "main"
    assert repo.status()["clean"] is True

    # Stage via `add` (like `git add`), inspect status + unified diff, then commit
    p1 = _toy_patch("layers.15.mlp.down_proj", [1.0, 0.0, 0.0, 0.0], alpha=6.0)
    p1_path = tmp_path / "p1.moipatch"
    p1.save(p1_path)
    repo.add(p1_path)
    assert repo.status()["clean"] is False
    udiff = repo.format_unified_diff()
    assert "diff --wsi a/layers.15.mlp.down_proj b/layers.15.mlp.down_proj" in udiff
    assert "+  edit:" in udiff

    c1 = repo.commit(None, "Fix loops on L15", metrics={"math500": 0.287, "loops": 0.035}, tags=["loops"], author="human+agent")
    assert repo.status()["clean"] is True
    assert c1["n_edits"] == 1 and "loops" in c1["tags"]
    assert "commit " + c1["id"] in repo.show(c1["id"])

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

    # Semantic diff + unified diff between main and branch
    d = repo.diff(c1["id"], c2["id"])
    mod_by_name = {m["module"]: m for m in d["modules"]}
    assert mod_by_name["layers.14.mlp.down_proj"]["status"] == "added"
    assert mod_by_name["layers.15.mlp.down_proj"]["status"] == "modified"
    assert abs(mod_by_name["layers.15.mlp.down_proj"]["dir_cosine"] - 0.6) < 1e-4
    assert "d_alpha=-2" in repo.format_unified_diff(c1["id"], c2["id"])

    # Merge back into main with orthogonalize strategy
    repo.checkout("main")
    m = repo.merge("fix/sycophancy", strategy="orthogonalize", metrics={"math500": 0.29})
    assert len(m["parents"]) == 2
    mp_merged = repo.load_patch(m["id"])
    assert mp_merged is not None and len(mp_merged.edits) == 3
    l15_edits = [e for e in mp_merged.edits if e.module == "layers.15.mlp.down_proj"]
    assert abs(float(l15_edits[0].u @ l15_edits[1].u)) < 1e-5

    # Revert merge restores c1 cleanly
    rev = repo.revert(m["id"])
    assert rev["n_edits"] == 1 and rev["modules"] == ["layers.15.mlp.down_proj"]
    assert "HEAD -> main" in repo.format_log_graph()

    # CLI smoke test
    assert vcs_cli_main(["--repo", str(repo_dir), "status"]) == 0
    assert vcs_cli_main(["--repo", str(repo_dir), "log", "--graph"]) == 0
    assert vcs_cli_main(["--repo", str(repo_dir), "show", "HEAD"]) == 0

    # MCP `wsi_vcs` tool smoke test
    resp = mcp.handle_rpc_message({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "tools/call",
        "params": {"name": "wsi_vcs", "arguments": {"action": "log", "repo_dir": str(repo_dir)}},
    })
    assert resp["result"]["isError"] is False
    out = json.loads(resp["result"]["content"][0]["text"])
    assert len(out["commits"]) >= 3 and "HEAD -> main" in out["graph"]
