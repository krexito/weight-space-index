"""Weight Version Control System (`wsi.wvcs`): lightweight Git for `.moipatch` weight commits.

Stores every weight edit as a portable `.moipatch` object (~10–100 KB instead of GB checkpoints),
content-addressed by SHA-256, with full branch/checkout/diff/merge/revert semantics:

    repo = WeightRepo.init("./my_model_vcs", base_model="Qwen/Qwen3.5-0.8B")
    c1 = repo.commit(patch_loop, "Fix reasoning loops in L15/L19", metrics={"math500": 0.287})
    repo.branch("fix/sycophancy")
    repo.checkout("fix/sycophancy")
    c2 = repo.commit(patch_syco, "Cut false-pushback sycophancy", metrics={"syc_cave": 0.22})
    repo.checkout("main")
    m = repo.merge("fix/sycophancy", strategy="orthogonalize")
    print(repo.diff(c1["id"], m["id"]))
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .moipatch import Edit, MoIPatch

VCS_DIRNAME = ".wsi-vcs"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha12(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


class WeightRepo:
    """File-backed Git-style repository for `.moipatch` weight revisions."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.vcs_dir = self.root / VCS_DIRNAME
        if not (self.vcs_dir / "config.json").exists():
            raise FileNotFoundError(f"Not a WSI weight repository: {self.root}")

    @classmethod
    def init(cls, root: str | Path, *, base_model: str, base_sha256: str = "") -> "WeightRepo":
        root_p = Path(root)
        vcs = root_p / VCS_DIRNAME
        (vcs / "objects").mkdir(parents=True, exist_ok=True)
        (vcs / "commits").mkdir(parents=True, exist_ok=True)
        (vcs / "refs" / "heads").mkdir(parents=True, exist_ok=True)
        cfg = {
            "schema": "wsi_wvcs/1",
            "base_model": str(base_model),
            "base_sha256": str(base_sha256),
            "created_utc": _now_iso(),
        }
        (vcs / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        (vcs / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (vcs / "refs" / "heads" / "main").write_text("", encoding="utf-8")
        return cls(root_p)

    @property
    def config(self) -> dict[str, Any]:
        return json.loads((self.vcs_dir / "config.json").read_text(encoding="utf-8"))

    def current_branch(self) -> str:
        head = (self.vcs_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: refs/heads/"):
            return head[len("ref: refs/heads/") :]
        return "DETACHED"

    def resolve_ref(self, ref: str | None = None) -> str | None:
        if ref is None or ref == "HEAD":
            head = (self.vcs_dir / "HEAD").read_text(encoding="utf-8").strip()
            if head.startswith("ref: "):
                rp = self.vcs_dir / head[len("ref: ") :]
                val = rp.read_text(encoding="utf-8").strip() if rp.exists() else ""
                return val or None
            return head or None
        bp = self.vcs_dir / "refs" / "heads" / ref
        if bp.exists():
            val = bp.read_text(encoding="utf-8").strip()
            return val or None
        cp = self.vcs_dir / "commits" / f"{ref}.json"
        if cp.exists():
            return ref
        # Prefix match on commit IDs
        matches = [p.stem for p in (self.vcs_dir / "commits").glob(f"{ref}*.json")]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous ref prefix `{ref}`: {matches}")
        raise KeyError(f"Unknown ref or commit: `{ref}`")

    def _update_head_ref(self, commit_id: str) -> None:
        head = (self.vcs_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            rp = self.vcs_dir / head[len("ref: ") :]
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(commit_id + "\n", encoding="utf-8")
        else:
            (self.vcs_dir / "HEAD").write_text(commit_id + "\n", encoding="utf-8")

    def _store_patch(self, patch: MoIPatch) -> tuple[str, float]:
        tmp = self.vcs_dir / "objects" / "_staging.moipatch"
        patch.save(tmp)
        raw = tmp.read_bytes()
        sha = _sha12(raw)
        dst = self.vcs_dir / "objects" / f"{sha}.moipatch"
        if not dst.exists():
            tmp.replace(dst)
        else:
            tmp.unlink(missing_ok=True)
        return sha, round(len(raw) / 1024.0, 2)

    def load_commit(self, ref: str = "HEAD") -> dict[str, Any]:
        cid = self.resolve_ref(ref)
        if not cid:
            raise KeyError(f"Ref `{ref}` has no commits yet")
        return json.loads((self.vcs_dir / "commits" / f"{cid}.json").read_text(encoding="utf-8"))

    def load_patch(self, ref: str = "HEAD") -> MoIPatch | None:
        c = self.load_commit(ref)
        psha = c.get("patch_sha")
        if not psha:
            return None
        return MoIPatch.load(self.vcs_dir / "objects" / f"{psha}.moipatch")

    def commit(
        self,
        patch: MoIPatch | None,
        message: str,
        *,
        metrics: dict[str, Any] | None = None,
        author: str = "user",
        extra_parents: list[str] | None = None,
    ) -> dict[str, Any]:
        parent = self.resolve_ref("HEAD")
        parents = ([parent] if parent else []) + [p for p in (extra_parents or []) if p and p != parent]
        if patch is not None:
            psha, pkb = self._store_patch(patch)
            modules = [e.module for e in patch.edits]
            routed = patch.router is not None or bool(patch.gates)
            n_edits = len(patch.edits)
        else:
            psha, pkb, modules, routed, n_edits = None, 0.0, [], False, 0

        ts = _now_iso()
        payload_for_id = json.dumps(
            {"parents": parents, "patch_sha": psha, "message": message, "ts": ts, "author": author},
            sort_keys=True,
        ).encode("utf-8")
        cid = _sha12(payload_for_id)
        rec = {
            "id": cid,
            "parents": parents,
            "branch": self.current_branch(),
            "message": message,
            "author": author,
            "timestamp_utc": ts,
            "patch_sha": psha,
            "patch_kb": pkb,
            "n_edits": n_edits,
            "modules": modules,
            "routed": routed,
            "metrics": dict(metrics or {}),
        }
        (self.vcs_dir / "commits" / f"{cid}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        self._update_head_ref(cid)
        return rec

    def log(self, ref: str = "HEAD", limit: int = 50) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        cid = self.resolve_ref(ref)
        seen: set[str] = set()
        while cid and cid not in seen and len(out) < limit:
            seen.add(cid)
            c = self.load_commit(cid)
            out.append(c)
            cid = c["parents"][0] if c.get("parents") else None
        return out

    def branches(self) -> dict[str, str | None]:
        out: dict[str, str | None] = {}
        heads = self.vcs_dir / "refs" / "heads"
        for bp in sorted(heads.rglob("*")):
            if bp.is_file():
                name = bp.relative_to(heads).as_posix()
                val = bp.read_text(encoding="utf-8").strip()
                out[name] = val or None
        return out

    def branch(self, name: str, *, start_point: str = "HEAD") -> str | None:
        bp = self.vcs_dir / "refs" / "heads" / name
        if bp.exists():
            raise ValueError(f"Branch `{name}` already exists")
        cid = self.resolve_ref(start_point)
        bp.parent.mkdir(parents=True, exist_ok=True)
        bp.write_text((cid + "\n") if cid else "", encoding="utf-8")
        return cid

    def checkout(self, ref: str) -> dict[str, Any]:
        bp = self.vcs_dir / "refs" / "heads" / ref
        if bp.exists():
            (self.vcs_dir / "HEAD").write_text(f"ref: refs/heads/{ref}\n", encoding="utf-8")
            cid = bp.read_text(encoding="utf-8").strip() or None
            return {"branch": ref, "commit": cid}
        cid = self.resolve_ref(ref)
        if not cid:
            raise KeyError(f"Cannot checkout `{ref}`")
        (self.vcs_dir / "HEAD").write_text(cid + "\n", encoding="utf-8")
        return {"branch": "DETACHED", "commit": cid}

    def diff(self, ref_a: str, ref_b: str = "HEAD") -> dict[str, Any]:
        """Semantic weight diff between two commits: modules, alpha shifts, direction cosine, router & metrics."""
        ca = self.load_commit(ref_a)
        cb = self.load_commit(ref_b)
        pa = self.load_patch(ca["id"])
        pb = self.load_patch(cb["id"])

        ea = {e.module: e for e in (pa.edits if pa else [])}
        eb = {e.module: e for e in (pb.edits if pb else [])}
        all_mods = sorted(set(ea) | set(eb))

        mod_diffs = []
        for m in all_mods:
            if m not in ea:
                mod_diffs.append({"module": m, "status": "added", "alpha_b": float(eb[m].alpha)})
            elif m not in eb:
                mod_diffs.append({"module": m, "status": "removed", "alpha_a": float(ea[m].alpha)})
            else:
                ua = ea[m].u.float().flatten()
                ub = eb[m].u.float().flatten()
                cos = float((ua @ ub) / (ua.norm() * ub.norm() + 1e-8)) if ua.shape == ub.shape else None
                da = float(eb[m].alpha) - float(ea[m].alpha)
                status = "unchanged" if (abs(da) < 1e-6 and cos is not None and abs(cos - 1.0) < 1e-5) else "modified"
                mod_diffs.append({
                    "module": m,
                    "status": status,
                    "alpha_a": float(ea[m].alpha),
                    "alpha_b": float(eb[m].alpha),
                    "delta_alpha": round(da, 5),
                    "dir_cosine": round(cos, 5) if cos is not None else None,
                })

        ma, mb = ca.get("metrics") or {}, cb.get("metrics") or {}
        metric_deltas = {}
        for k in sorted(set(ma) | set(mb)):
            va, vb = ma.get(k), mb.get(k)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                metric_deltas[k] = {"a": va, "b": vb, "delta": round(float(vb) - float(va), 5)}
            else:
                metric_deltas[k] = {"a": va, "b": vb}

        return {
            "ref_a": ca["id"],
            "ref_b": cb["id"],
            "delta_kb": round(float(cb["patch_kb"]) - float(ca["patch_kb"]), 2),
            "router_changed": bool(ca["routed"]) != bool(cb["routed"]),
            "modules": mod_diffs,
            "metrics": metric_deltas,
        }

    def merge(
        self,
        source_ref: str,
        *,
        message: str | None = None,
        strategy: str = "additive",
        metrics: dict[str, Any] | None = None,
        author: str = "user",
    ) -> dict[str, Any]:
        """Merge `source_ref` into current HEAD, composing `.moipatch` edits (`additive` or `orthogonalize`)."""
        if strategy not in ("additive", "orthogonalize"):
            raise ValueError(f"Unsupported merge strategy: {strategy!r}")
        cur_c = self.load_commit("HEAD")
        src_c = self.load_commit(source_ref)
        p_cur = self.load_patch(cur_c["id"])
        p_src = self.load_patch(src_c["id"])

        cur_edits = list(p_cur.edits) if p_cur else []
        src_edits = list(p_src.edits) if p_src else []
        cur_by_mod = {e.module: e for e in cur_edits}

        merged_edits = list(cur_edits)
        conflicts: list[str] = []
        for se in src_edits:
            if se.module in cur_by_mod:
                conflicts.append(se.module)
                if strategy == "orthogonalize":
                    u_base = cur_by_mod[se.module].u.float()
                    u_base = u_base / (u_base.norm() + 1e-8)
                    u_new = se.u.float()
                    u_orth = u_new - (u_new @ u_base) * u_base
                    if u_orth.norm() > 1e-6:
                        u_orth = u_orth / u_orth.norm()
                        merged_edits.append(
                            Edit(
                                module=se.module,
                                u=u_orth.to(se.u.dtype),
                                alpha=se.alpha,
                                idx=se.idx,
                                base_sha256=se.base_sha256,
                                base_dtype=se.base_dtype,
                                shape=se.shape,
                            )
                        )
                else:
                    merged_edits.append(se)
            else:
                merged_edits.append(se)

        merged_meta = {
            "merge_strategy": strategy,
            "merged_from": src_c["id"],
            "shared_modules": conflicts,
        }
        merged_router = (p_cur.router if p_cur and p_cur.router else None) or (p_src.router if p_src else None)
        merged_gates = list(p_cur.gates if p_cur else []) + list(p_src.gates if p_src else [])
        merged_patch = MoIPatch(edits=merged_edits, router=merged_router, gates=merged_gates, meta=merged_meta)
        msg = message or f"Merge `{source_ref}` ({src_c['id']}) into `{self.current_branch()}` [{strategy}]"
        return self.commit(merged_patch, msg, metrics=metrics, author=author, extra_parents=[src_c["id"]])

    def revert(self, ref: str = "HEAD", *, message: str | None = None, author: str = "user") -> dict[str, Any]:
        """Create a new commit restoring the state prior to `ref` (its first parent, or clean base)."""
        target = self.load_commit(ref)
        parent_id = target["parents"][0] if target.get("parents") else None
        prev_patch = self.load_patch(parent_id) if parent_id else None
        msg = message or f"Revert `{target['id']}` ({target['message']})"
        return self.commit(prev_patch, msg, author=author)

    def export_graph(self) -> dict[str, Any]:
        commits = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((self.vcs_dir / "commits").glob("*.json"))
        ]
        commits.sort(key=lambda c: c.get("timestamp_utc", ""), reverse=True)
        return {
            "config": self.config,
            "current_branch": self.current_branch(),
            "head": self.resolve_ref("HEAD"),
            "branches": self.branches(),
            "commits": commits,
        }
