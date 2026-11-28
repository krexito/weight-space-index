"""Weight Version Control System (`wsi.wvcs`): real Git workflow for `.moipatch` weight experiments.

Works identically to Git so both humans and pair-programming LLMs can explore, test, diff,
branch, commit, merge, and revert weight edits (~10–100 KB per commit instead of GB checkpoints):

    python -m wsi vcs init --model Llama-3.2-3B-Instruct
    python -m wsi vcs add patches/llama32_3b_syco_L14.moipatch
    python -m wsi vcs status
    python -m wsi vcs diff
    python -m wsi vcs commit -m "Cut false-pushback sycophancy on L14" --metrics '{"syc_cave": 0.219}'
    python -m wsi vcs log --graph
    python -m wsi vcs show HEAD
"""
from __future__ import annotations

import argparse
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


def _fmt_edit_line(e: Edit) -> str:
    cols = f"[{len(e.idx)} cols]" if e.idx is not None else "[all cols]"
    u_hash = hashlib.sha256(e.u.detach().cpu().float().numpy().tobytes()).hexdigest()[:8]
    return f"W' = W - {float(e.alpha):.4g} * u (u^T W)  {cols}  dir:{u_hash}"


def _fmt_router_line(patch: MoIPatch | None) -> str | None:
    if patch is None:
        return None
    parts = []
    if patch.router is not None:
        r = patch.router
        parts.append(f"layer={r.get('layer')} thr={r.get('threshold', r.get('thr'))}")
    if patch.gates:
        parts.append(f"{len(patch.gates)} gate(s)")
    return ", ".join(parts) if parts else None


class WeightRepo:
    """File-backed Git-style repository for `.moipatch` weight revisions with real staging (`add`/`status`)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.vcs_dir = self.root / VCS_DIRNAME
        if not (self.vcs_dir / "config.json").exists():
            raise FileNotFoundError(f"Not a WSI weight repository: {self.root} (run `wsi vcs init`)")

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

    @property
    def _index_path(self) -> Path:
        return self.vcs_dir / "INDEX.json"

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
        if ref == "base":
            return None
        bp = self.vcs_dir / "refs" / "heads" / ref
        if bp.exists():
            val = bp.read_text(encoding="utf-8").strip()
            return val or None
        cp = self.vcs_dir / "commits" / f"{ref}.json"
        if cp.exists():
            return ref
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
        if ref == "base":
            return None
        c = self.load_commit(ref)
        psha = c.get("patch_sha")
        if not psha:
            return None
        return MoIPatch.load(self.vcs_dir / "objects" / f"{psha}.moipatch")

    # ------------------------------------------------------------------ staging area (git add / status / reset)
    def add(self, patch_or_path: MoIPatch | str | Path) -> dict[str, Any]:
        """Stage a `.moipatch` for the next commit (like `git add`)."""
        if isinstance(patch_or_path, (str, Path)):
            src = str(patch_or_path)
            patch = MoIPatch.load(patch_or_path)
        else:
            src = "<in-memory>"
            patch = patch_or_path
        psha, pkb = self._store_patch(patch)
        idx = {
            "patch_sha": psha,
            "patch_kb": pkb,
            "source": src,
            "n_edits": len(patch.edits),
            "modules": [e.module for e in patch.edits],
            "routed": patch.router is not None or bool(patch.gates),
            "staged_utc": _now_iso(),
        }
        self._index_path.write_text(json.dumps(idx, indent=2), encoding="utf-8")
        return idx

    def reset(self) -> None:
        """Unstage any staged `.moipatch` (like `git reset`)."""
        self._index_path.unlink(missing_ok=True)

    def staged(self) -> dict[str, Any] | None:
        if not self._index_path.exists():
            return None
        return json.loads(self._index_path.read_text(encoding="utf-8"))

    def status(self) -> dict[str, Any]:
        head_id = self.resolve_ref("HEAD")
        head_c = self.load_commit(head_id) if head_id else None
        st = self.staged()
        return {
            "base_model": self.config["base_model"],
            "branch": self.current_branch(),
            "head": head_id,
            "head_message": head_c["message"] if head_c else None,
            "staged": st,
            "clean": st is None,
        }

    def format_status(self) -> str:
        s = self.status()
        lines = [
            f"On branch {s['branch']}  (base model: {s['base_model']})",
            f"HEAD: {s['head'] or '(no commits yet)'}" + (f" — {s['head_message']}" if s["head_message"] else ""),
        ]
        if s["staged"]:
            st = s["staged"]
            lines.append("\nChanges to be committed (use `wsi vcs reset` to unstage):")
            lines.append(f"  staged patch: {st['source']}  ({st['patch_kb']} KB, {'routed' if st['routed'] else 'static'})")
            for m in st["modules"]:
                lines.append(f"    modified:   {m}")
        else:
            lines.append("\nnothing staged to commit (use `wsi vcs add <file.moipatch>` to stage an edit)")
        return "\n".join(lines)

    # ------------------------------------------------------------------ commit / log / branch / checkout
    def commit(
        self,
        patch: MoIPatch | None = None,
        message: str = "",
        *,
        metrics: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        author: str = "user",
        extra_parents: list[str] | None = None,
        allow_empty: bool = False,
    ) -> dict[str, Any]:
        if not message:
            raise ValueError("Commit message is required")
        st = self.staged()
        if patch is None and st is not None:
            patch = MoIPatch.load(self.vcs_dir / "objects" / f"{st['patch_sha']}.moipatch")
        elif patch is None and not allow_empty:
            raise ValueError("Nothing staged to commit; pass `patch` or run `add()` first")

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
            "tags": list(tags or []),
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
        self.reset()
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

    def format_log_graph(self, limit: int = 30) -> str:
        """Render a Git-style ASCII commit graph with branch pointers, sizes, and metrics."""
        head_id = self.resolve_ref("HEAD")
        cur_br = self.current_branch()
        brs = self.branches()
        refs_by_cid: dict[str, list[str]] = {}
        for bname, cid in brs.items():
            if cid:
                label = f"HEAD -> {bname}" if (bname == cur_br and cid == head_id) else bname
                refs_by_cid.setdefault(cid, []).append(label)

        commits = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((self.vcs_dir / "commits").glob("*.json"))
        ]
        commits.sort(key=lambda c: c.get("timestamp_utc", ""), reverse=True)
        if not commits:
            return "(no commits yet)"

        lines = []
        for c in commits[:limit]:
            cid = c["id"]
            is_merge = len(c.get("parents") or []) > 1
            glyph = "* " if not is_merge else "*\\"
            ref_str = f" ({', '.join(refs_by_cid[cid])})" if cid in refs_by_cid else ""
            tags_str = (" " + " ".join(f"[{t}]" for t in c.get("tags") or [])) if c.get("tags") else ""
            m_str = ""
            if c.get("metrics"):
                m_str = "  {" + ", ".join(f"{k}={v}" for k, v in c["metrics"].items()) + "}"
            lines.append(f"{glyph} {cid}{ref_str} {c['message']}{tags_str}  ({c['patch_kb']} KB, {c['n_edits']} edits){m_str}")
        return "\n".join(lines)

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

    # ------------------------------------------------------------------ semantic & unified git diff
    def diff(self, ref_a: str | None = None, ref_b: str | None = None) -> dict[str, Any]:
        """Semantic weight diff between two refs (or HEAD vs staged when called with no args)."""
        if ref_a is None and ref_b is None:
            head_id = self.resolve_ref("HEAD")
            st = self.staged()
            if st is None:
                return {"ref_a": head_id or "base", "ref_b": "staged", "delta_kb": 0.0, "router_changed": False, "modules": [], "metrics": {}}
            ca = self.load_commit(head_id) if head_id else {"id": "base", "patch_kb": 0.0, "routed": False, "metrics": {}}
            pa = self.load_patch(head_id) if head_id else None
            cb = {"id": "staged", "patch_kb": st["patch_kb"], "routed": st["routed"], "metrics": {}}
            pb = MoIPatch.load(self.vcs_dir / "objects" / f"{st['patch_sha']}.moipatch")
        else:
            assert ref_a is not None
            if ref_a == "base":
                ca = {"id": "base", "patch_kb": 0.0, "routed": False, "metrics": {}}
                pa = None
            else:
                ca = self.load_commit(ref_a)
                pa = self.load_patch(ca["id"])
            target_b = ref_b or "HEAD"
            if target_b == "base":
                cb = {"id": "base", "patch_kb": 0.0, "routed": False, "metrics": {}}
                pb = None
            else:
                cb = self.load_commit(target_b)
                pb = self.load_patch(cb["id"])

        ea = {e.module: e for e in (pa.edits if pa else [])}
        eb = {e.module: e for e in (pb.edits if pb else [])}
        all_mods = sorted(set(ea) | set(eb))

        mod_diffs = []
        for m in all_mods:
            if m not in ea:
                mod_diffs.append({
                    "module": m,
                    "status": "added",
                    "alpha_b": float(eb[m].alpha),
                    "line_b": _fmt_edit_line(eb[m]),
                })
            elif m not in eb:
                mod_diffs.append({
                    "module": m,
                    "status": "removed",
                    "alpha_a": float(ea[m].alpha),
                    "line_a": _fmt_edit_line(ea[m]),
                })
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
                    "line_a": _fmt_edit_line(ea[m]),
                    "line_b": _fmt_edit_line(eb[m]),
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
            "router_a": _fmt_router_line(pa),
            "router_b": _fmt_router_line(pb),
            "router_changed": _fmt_router_line(pa) != _fmt_router_line(pb),
            "modules": mod_diffs,
            "metrics": metric_deltas,
        }

    def format_unified_diff(self, ref_a: str | None = None, ref_b: str | None = None) -> str:
        """Format a Git-style unified diff (`diff --wsi`, `@@`, `-`, `+`) readable by humans in 3 seconds."""
        d = self.diff(ref_a, ref_b)
        if not d["modules"] and not d["router_changed"] and not d["metrics"]:
            return "(no weight differences)"
        lines: list[str] = []
        for m in d["modules"]:
            mod = m["module"]
            st = m["status"]
            if st == "unchanged":
                continue
            lines.append(f"diff --wsi a/{mod} b/{mod}")
            lines.append(f"--- a/{d['ref_a']}:{mod}")
            lines.append(f"+++ b/{d['ref_b']}:{mod}")
            lines.append(f"@@ -{mod} +{mod} @@")
            if st == "added":
                lines.append("-  weights: unedited base (alpha = 0)")
                lines.append(f"+  edit:    {m['line_b']}")
            elif st == "removed":
                lines.append(f"-  edit:    {m['line_a']}")
                lines.append("+  weights: restored to unedited base (alpha = 0)")
            else:
                lines.append(f"-  edit:    {m['line_a']}")
                lines.append(f"+  edit:    {m['line_b']}  (d_alpha={m['delta_alpha']:+.4g}, cos={m['dir_cosine']})")
        if d["router_changed"]:
            lines.append("diff --wsi a/router b/router")
            lines.append("@@ -router +router @@")
            lines.append(f"-  router: {d['router_a'] or 'none (always-on)'}")
            lines.append(f"+  router: {d['router_b'] or 'none (always-on)'}")
        if d["metrics"]:
            lines.append("diff --wsi a/metrics b/metrics")
            lines.append("@@ -metrics +metrics @@")
            for k, v in d["metrics"].items():
                if v.get("a") is not None:
                    lines.append(f"-  {k}: {v['a']}")
                if v.get("b") is not None:
                    ds = f"  ({v['delta']:+.4g})" if "delta" in v else ""
                    lines.append(f"+  {k}: {v['b']}{ds}")
        return "\n".join(lines)

    def show(self, ref: str = "HEAD") -> str:
        """Render a Git-style `git show <commit>` (header + unified diff vs first parent)."""
        c = self.load_commit(ref)
        parent = c["parents"][0] if c.get("parents") else "base"
        hdr = [
            f"commit {c['id']} ({c['branch']})",
            f"Author: {c['author']}",
            f"Date:   {c['timestamp_utc']}",
            f"Size:   {c['patch_kb']} KB ({'routed' if c['routed'] else 'static'}, {c['n_edits']} edit(s))",
        ]
        if c.get("tags"):
            hdr.append(f"Tags:   {', '.join(c['tags'])}")
        hdr.append(f"\n    {c['message']}\n")
        return "\n".join(hdr) + self.format_unified_diff(parent, c["id"])

    # ------------------------------------------------------------------ merge / revert
    def merge(
        self,
        source_ref: str,
        *,
        message: str | None = None,
        strategy: str = "additive",
        metrics: dict[str, Any] | None = None,
        author: str = "user",
    ) -> dict[str, Any]:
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
        target = self.load_commit(ref)
        parent_id = target["parents"][0] if target.get("parents") else None
        prev_patch = self.load_patch(parent_id) if parent_id else None
        msg = message or f"Revert `{target['id']}` ({target['message']})"
        return self.commit(prev_patch, msg, author=author, allow_empty=True)

    def export_graph(self) -> dict[str, Any]:
        commits = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((self.vcs_dir / "commits").glob("*.json"))
        ]
        commits.sort(key=lambda c: c.get("timestamp_utc", ""), reverse=True)
        for c in commits:
            parent = c["parents"][0] if c.get("parents") else "base"
            c["unified_diff"] = self.format_unified_diff(parent, c["id"])
        return {
            "config": self.config,
            "current_branch": self.current_branch(),
            "head": self.resolve_ref("HEAD"),
            "branches": self.branches(),
            "commits": commits,
        }


def vcs_cli_main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m wsi vcs <subcommand>`."""
    ap = argparse.ArgumentParser(prog="wsi vcs", description="Git-style version control for model weight patches (.moipatch)")
    ap.add_argument("--repo", default=".", help="Path to weight repository directory (default: .)")
    sub = ap.add_subparsers(dest="sub", required=True)

    p_init = sub.add_parser("init", help="Initialize a new .wsi-vcs weight repo")
    p_init.add_argument("--model", required=True, help="Base model repo ID or path")
    p_init.add_argument("--base-sha", default="", help="Optional base checkpoint SHA-256")

    sub.add_parser("status", help="Show branch, HEAD, and staged .moipatch")

    p_add = sub.add_parser("add", help="Stage a .moipatch file for commit")
    p_add.add_argument("patch", help="Path to .moipatch file")

    sub.add_parser("reset", help="Unstage the currently staged .moipatch")

    p_commit = sub.add_parser("commit", help="Commit the staged .moipatch")
    p_commit.add_argument("-m", "--message", required=True)
    p_commit.add_argument("--metrics", default="{}", help="JSON dict of metrics, e.g. '{\"math500\": 0.48}'")
    p_commit.add_argument("--tag", action="append", default=[], help="Tag(s), e.g. --tag math --tag experiment")
    p_commit.add_argument("--author", default="human+agent")

    p_diff = sub.add_parser("diff", help="Show unified weight diff (HEAD vs staged, or ref_a vs ref_b)")
    p_diff.add_argument("refs", nargs="*", help="0 args: HEAD vs staged; 1 arg: ref vs HEAD; 2 args: ref_a vs ref_b")

    p_log = sub.add_parser("log", help="Show commit log")
    p_log.add_argument("--graph", action="store_true", default=True)
    p_log.add_argument("-n", "--limit", type=int, default=20)

    p_show = sub.add_parser("show", help="Show commit details and unified diff")
    p_show.add_argument("ref", nargs="?", default="HEAD")

    p_br = sub.add_parser("branch", help="List or create a branch")
    p_br.add_argument("name", nargs="?", default=None)

    p_co = sub.add_parser("checkout", help="Switch branch or commit")
    p_co.add_argument("ref")

    p_mg = sub.add_parser("merge", help="Merge another branch into current branch")
    p_mg.add_argument("branch")
    p_mg.add_argument("--strategy", default="additive", choices=("additive", "orthogonalize"))
    p_mg.add_argument("-m", "--message", default=None)

    p_rv = sub.add_parser("revert", help="Revert a commit")
    p_rv.add_argument("ref", nargs="?", default="HEAD")

    a = ap.parse_args(argv)
    if a.sub == "init":
        repo = WeightRepo.init(a.repo, base_model=a.model, base_sha256=a.base_sha)
        print(f"Initialized empty WSI weight repository in {repo.vcs_dir} (base={a.model})")
        return 0

    repo = WeightRepo(a.repo)
    if a.sub == "status":
        print(repo.format_status())
    elif a.sub == "add":
        st = repo.add(a.patch)
        print(f"Staged {a.patch} ({st['patch_kb']} KB, {st['n_edits']} edits)")
    elif a.sub == "reset":
        repo.reset()
        print("Unstaged.")
    elif a.sub == "commit":
        rec = repo.commit(
            None,
            a.message,
            metrics=json.loads(a.metrics) if a.metrics else {},
            tags=a.tag,
            author=a.author,
        )
        print(f"[{rec['branch']} {rec['id']}] {rec['message']} ({rec['patch_kb']} KB, {rec['n_edits']} edits)")
    elif a.sub == "diff":
        if len(a.refs) == 0:
            print(repo.format_unified_diff())
        elif len(a.refs) == 1:
            print(repo.format_unified_diff(a.refs[0], "HEAD"))
        else:
            print(repo.format_unified_diff(a.refs[0], a.refs[1]))
    elif a.sub == "log":
        print(repo.format_log_graph(limit=a.limit))
    elif a.sub == "show":
        print(repo.show(a.ref))
    elif a.sub == "branch":
        if a.name:
            repo.branch(a.name)
            print(f"Created branch {a.name}")
        else:
            cur = repo.current_branch()
            for bn, cid in repo.branches().items():
                mark = "* " if bn == cur else "  "
                print(f"{mark}{bn:24s} {cid or '(empty)'}")
    elif a.sub == "checkout":
        res = repo.checkout(a.ref)
        print(f"Switched to {res['branch']} ({res['commit'] or 'empty'})")
    elif a.sub == "merge":
        rec = repo.merge(a.branch, strategy=a.strategy, message=a.message)
        print(f"[{rec['branch']} {rec['id']}] {rec['message']}")
    elif a.sub == "revert":
        rec = repo.revert(a.ref)
        print(f"[{rec['branch']} {rec['id']}] {rec['message']}")
    return 0
