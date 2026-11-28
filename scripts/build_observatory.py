"""Build WSI Studio — GitHub / VS Code-style Git-for-Weights interactive IDE ($0 GPU, 100% CPU).

Loads:
  - Optional live `.wsi-vcs/` repository commits (with real unified `diff --wsi` hunks)
  - Real `.moipatch` weight commits in `patches/` (rendered as GitHub commit unified diffs)
  - Tome 1: all `.xray.json` models + 8-bin layer-by-layer depth curves
  - Tome 2: all Delta X-Ray `(before -> after)` diffs (GitHub "Files Changed" style)
  - Tome 3: clinical intervention records (`pass` / `partial` / `fail`)

Usage:
    python scripts/build_observatory.py --atlas benchmarks/xray_atlas --patches patches --out exports/observatory/index.html
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wsi.moipatch import MoIPatch  # noqa: E402
from wsi.observatory import DEFAULT_ATLAS_DIR, WSIObservatory  # noqa: E402
from wsi.wvcs import WeightRepo, _fmt_edit_line, _fmt_router_line  # noqa: E402


def _load_curves_by_repo(atlas_dir: Path) -> dict[str, dict[str, Any]]:
    curves: dict[str, dict[str, Any]] = {}
    t1_dir = atlas_dir / "tome1_xray"
    if not t1_dir.is_dir():
        return curves
    for fp in sorted(t1_dir.glob("*.xray.json")):
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        repo_id = (d.get("identity") or {}).get("repo_id")
        if not repo_id:
            continue
        anat = d.get("anatomy") or {}
        fwd = anat.get("forward_profile") or {}
        fis = anat.get("fisher_profile") or {}
        fac = anat.get("fact_readout") or {}
        stw = anat.get("static_weights") or {}
        curves[str(repo_id)] = {
            "depth_bins": anat.get("depth_bins") or [0.06, 0.19, 0.31, 0.44, 0.56, 0.69, 0.81, 0.94],
            "resid_norm_8": fwd.get("resid_norm_8") or [],
            "massive_act_peak_8": fwd.get("massive_act_peak_8") or [],
            "block_fisher_share_8": fis.get("block_fisher_share_8") or [],
            "dla_curve_8": fac.get("dla_curve_8") or [],
            "mlp_down_erank_ratio_8": stw.get("mlp_down_erank_ratio_8") or [],
        }
    return curves


def _patch_to_unified_diff(mp: MoIPatch, label: str) -> str:
    lines: list[str] = []
    for e in mp.edits:
        lines.append(f"diff --wsi a/{e.module} b/{e.module}")
        lines.append(f"--- a/base:{e.module}  ({e.base_dtype}, shape={list(e.shape)}, sha256:{(e.base_sha256 or '')[:8]})")
        lines.append(f"+++ b/{label}:{e.module}")
        lines.append(f"@@ -{e.module} +{e.module} @@")
        lines.append("-  weights: unedited base (alpha = 0)")
        lines.append(f"+  edit:    {_fmt_edit_line(e)}")
    rline = _fmt_router_line(mp)
    if rline:
        lines.append("diff --wsi a/router b/router")
        lines.append("@@ -router +router @@")
        lines.append("-  router: none (always-on)")
        lines.append(f"+  router: {rline}")
    return "\n".join(lines) or "(empty patch)"


def _load_saved_patches(patches_dir: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not patches_dir.is_dir():
        return out
    for fp in sorted(patches_dir.glob("*.moipatch")):
        raw = fp.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()[:8]
        try:
            mp = MoIPatch.load(fp)
            meta = mp.meta or {}
            out.append({
                "id": sha,
                "file": fp.name,
                "branch": "patches",
                "author": meta.get("author", "wsi"),
                "message": meta.get("description") or meta.get("source") or fp.stem.replace("_", " "),
                "kb": round(len(raw) / 1024.0, 2),
                "n_edits": len(mp.edits),
                "modules": [e.module for e in mp.edits],
                "routed": mp.router is not None or bool(mp.gates),
                "base_model": meta.get("base_model") or meta.get("model") or "base",
                "unified_diff": _patch_to_unified_diff(mp, f"patch:{sha}"),
            })
        except Exception as exc:
            out.append({"id": sha, "file": fp.name, "kb": round(len(raw) / 1024.0, 2), "unified_diff": f"Error: {exc}"})
    return out


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>WSI Git — GitHub &amp; VS Code for Model Weights</title>
<style>
:root{color-scheme:dark;--bg:#0d1117;--side:#161b22;--bar:#161b22;--card:#161b22;--fg:#e6edf3;--muted:#8b949e;--line:#30363d;--accent:#2f81f7;--green:#3fb950;--red:#f85149;--amber:#d29922;--add-bg:rgba(46,160,67,.16);--del-bg:rgba(248,81,73,.16);--hunk-bg:rgba(56,139,253,.14)}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);font:13.5px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;overflow:hidden}
.shell{display:grid;grid-template-rows:44px 1fr;grid-template-columns:280px 1fr;height:100vh}
.topbar{grid-column:1/-1;background:var(--bar);border-bottom:1px solid var(--line);display:flex;align-items:center;padding:0 16px;gap:14px}
.brand{font-weight:700;font-size:14.5px;display:flex;align-items:center;gap:8px}
.brand .chip{background:var(--accent);color:#fff;font-size:11px;padding:1px 7px;border-radius:999px}
.tabs{display:flex;gap:4px;margin-left:14px}
.tabs button{background:transparent;color:var(--muted);border:none;border-bottom:2px solid transparent;padding:11px 12px;cursor:pointer;font-weight:600;font-size:13px}
.tabs button.active{color:#fff;border-bottom-color:#f78166}
.meta{margin-left:auto;color:var(--muted);font-size:12px}
.sidebar{background:var(--side);border-right:1px solid var(--line);display:flex;flex-direction:column;overflow:hidden}
.side-head{padding:10px;border-bottom:1px solid var(--line)}
.side-head input{width:100%;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px 9px;font-size:12.5px}
.tree{overflow:auto;flex:1;padding:6px 0}
.tree-sec{padding:8px 12px 4px;font-size:11px;font-weight:700;text-transform:uppercase;color:var(--muted);letter-spacing:.5px}
.tree-item{padding:5px 12px 5px 16px;cursor:pointer;display:flex;justify-content:space-between;gap:8px;font-size:12.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tree-item:hover{background:rgba(255,255,255,.05)}
.tree-item.sel{background:rgba(47,129,247,.18);color:#fff;border-left:2px solid var(--accent)}
.main{overflow:auto;padding:18px 22px 60px}
.view{display:none}.view.active{display:block}
.two-pane{display:grid;grid-template-columns:340px 1fr;gap:16px;align-items:start}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden;margin-bottom:14px}
.card-h{padding:10px 14px;background:rgba(255,255,255,.02);border-bottom:1px solid var(--line);font-weight:600;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.card-b{padding:12px 14px}
.commit-row{padding:10px 12px;border-bottom:1px solid var(--line);cursor:pointer}
.commit-row:hover{background:rgba(255,255,255,.04)}
.commit-row.sel{background:rgba(47,129,247,.14);border-left:3px solid var(--accent)}
.sha{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:11.5px;background:var(--bg);border:1px solid var(--line);padding:1px 6px;border-radius:4px;color:var(--accent)}
.badge{display:inline-block;padding:1px 7px;border-radius:999px;font-size:11px;font-weight:700;text-transform:uppercase}
.b-pass{background:rgba(63,185,80,.18);color:var(--green)}
.b-partial{background:rgba(210,153,34,.18);color:var(--amber)}
.b-fail{background:rgba(248,81,73,.18);color:var(--red)}
.pill{font-size:11px;padding:2px 7px;border-radius:999px;background:var(--bg);border:1px solid var(--line);color:var(--muted)}
/* Authentic GitHub Unified Diff Styling */
.udiff{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px;line-height:1.55;overflow:auto;background:var(--bg);border:1px solid var(--line);border-radius:6px}
.udiff .dl{padding:1px 12px;white-space:pre}
.udiff .dl-file{background:var(--side);color:#fff;font-weight:700;padding:6px 12px;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
.udiff .dl-meta{color:var(--muted);background:var(--side)}
.udiff .dl-hunk{background:var(--hunk-bg);color:#79c0ff;padding:3px 12px}
.udiff .dl-add{background:var(--add-bg);color:#aff5b4}
.udiff .dl-del{background:var(--del-bg);color:#ffdcd7}
.filters{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px;align-items:center}
select{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px 10px;font-size:12.5px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:12px;margin-top:12px}
.svg-chart{width:100%;height:140px;display:block;background:var(--bg);border-radius:6px;border:1px solid var(--line)}
.kpi-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:14px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:10px 12px}
.kpi .k{font-size:10.5px;color:var(--muted);text-transform:uppercase}
.kpi .v{font-size:18px;font-weight:700;margin-top:2px}
.muted{color:var(--muted)}
@media(max-width:960px){.shell{grid-template-columns:1fr}.sidebar{display:none}.two-pane{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">WSI Git <span class="chip">Git for Weights</span></div>
    <div class="tabs">
      <button class="active" data-view="commits">Commits &amp; Unified Diff</button>
      <button data-view="compare">Compare Models (git diff)</button>
      <button data-view="profiler">Model Profiler</button>
      <button data-view="prescribe">Agent Prescribe</button>
    </div>
    <div class="meta" id="meta-bar"></div>
  </header>

  <aside class="sidebar">
    <div class="side-head"><input id="side-q" placeholder="Filter patches &amp; models..."></div>
    <div class="tree" id="side-tree"></div>
  </aside>

  <main class="main">
    <!-- TAB 1: GITHUB COMMITS & UNIFIED DIFF -->
    <section id="view-commits" class="view active">
      <div class="two-pane">
        <div class="card">
          <div class="card-h"><span>Weight Commits &amp; Patches</span><span class="pill" id="commit-count"></span></div>
          <div id="commit-list"></div>
        </div>
        <div>
          <div class="card">
            <div class="card-h" id="commit-detail-head">Select a commit or .moipatch</div>
            <div class="card-b">
              <div id="commit-detail-meta" style="margin-bottom:10px"></div>
              <div id="commit-udiff" class="udiff"></div>
            </div>
          </div>
          <div class="card">
            <div class="card-h"><span>Tome 3 · Clinical Evidence (PASS vs FAIL)</span>
              <select id="c-path"><option value="">All pathologies</option></select>
            </div>
            <div class="card-b" id="clinical-list"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 2: GITHUB COMPARE MODELS (UNIFIED DIFF) -->
    <section id="view-compare" class="view">
      <div class="filters">
        <span class="pill">base (a/)</span><select id="diff-a" style="min-width:250px"></select>
        <span class="pill">head (b/)</span><select id="diff-b" style="min-width:250px"></select>
        <span class="pill">Tome-2 PR Presets</span><select id="diff-preset" style="min-width:230px"><option value="">— Select Tome-2 Delta —</option></select>
      </div>
      <div class="card">
        <div class="card-h"><span id="cmp-title">Unified Model Diff</span><span class="pill">Files Changed (Layers &amp; Metrics)</span></div>
        <div class="card-b"><div id="cmp-udiff" class="udiff"></div></div>
      </div>
      <div class="charts" id="cmp-charts"></div>
    </section>

    <!-- TAB 3: MODEL PROFILER -->
    <section id="view-profiler" class="view">
      <div id="ins-header" style="margin-bottom:12px"></div>
      <div class="kpi-row" id="ins-kpis"></div>
      <div class="charts" id="ins-charts"></div>
    </section>

    <!-- TAB 4: AGENT PRESCRIBE -->
    <section id="view-prescribe" class="view">
      <div class="filters">
        <select id="p-model" style="min-width:300px"></select>
        <select id="p-path">
          <option value="over_refusal">over_refusal</option>
          <option value="sycophancy">sycophancy</option>
          <option value="loops">loops</option>
          <option value="pruning">pruning</option>
          <option value="memory_injection">memory_injection</option>
        </select>
      </div>
      <div class="two-pane">
        <div class="card"><div class="card-h">Actionable Brief (<code>wsi_prescribe</code>)</div><div class="card-b" id="p-brief"></div></div>
        <div class="card"><div class="card-h">Raw MCP JSON</div><div class="card-b"><pre id="p-json" style="margin:0;white-space:pre-wrap;font-size:11.5px"></pre></div></div>
      </div>
    </section>
  </main>
</div>

<script>
const DATA = __OBS_DATA__;
const byRepo = Object.fromEntries(DATA.models.map(m => [m.repo_id, m]));
const fmt = (v, d=2) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : Number(v).toFixed(d);
const pct = v => (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : (Number(v)*100).toFixed(1) + "%";
const esc = s => String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");

const allCommits = [
  ...((DATA.vcs && DATA.vcs.commits) ? DATA.vcs.commits.map(c => ({...c, _kind: "vcs"})) : []),
  ...DATA.patches.map(p => ({...p, _kind: "patch"})),
];
let activeCommitIdx = 0;
let activeRepo = DATA.models[0]?.repo_id || "";

document.getElementById("meta-bar").textContent =
  `${allCommits.length} Commits/.moipatch · ${DATA.models.length} Models · ${DATA.pairs.length} Tome-2 Diffs · ${DATA.interventions.length} Clinical`;

function openView(name) {
  document.querySelectorAll(".tabs button").forEach(b => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + name));
}
document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => openView(b.dataset.view));

// Render authentic GitHub red/green unified diff text
function renderUnifiedDiff(text) {
  return String(text || "(no diff)").split("\n").map(line => {
    let cls = "dl";
    if (line.startsWith("diff --wsi")) cls += " dl-file";
    else if (line.startsWith("--- ") || line.startsWith("+++ ")) cls += " dl-meta";
    else if (line.startsWith("@@")) cls += " dl-hunk";
    else if (line.startsWith("+")) cls += " dl-add";
    else if (line.startsWith("-")) cls += " dl-del";
    return `<div class="${cls}">${esc(line)}</div>`;
  }).join("");
}

function svgChart(title, seriesA, seriesB=null, labels=["a/","b/"]) {
  const W=340, H=135, P=22;
  const clean = arr => (arr||[]).map(v => (v===null||v===undefined||Number.isNaN(Number(v))) ? 0 : Number(v));
  const a = clean(seriesA), b = seriesB ? clean(seriesB) : null;
  const all = b ? a.concat(b) : a;
  if (!all.length) return "";
  const mn = Math.min(...all, 0), mx = Math.max(...all, 1e-6), span = Math.max(mx - mn, 1e-6);
  const pts = arr => arr.map((v,i)=>`${(P+(i/Math.max(arr.length-1,1))*(W-2*P)).toFixed(1)},${(H-P-((v-mn)/span)*(H-2*P)).toFixed(1)}`).join(" ");
  const leg = b ? `<span style="font-size:11px"><span style="color:#f85149">--- ${esc(labels[0])}</span> &nbsp; <span style="color:#3fb950">━━ ${esc(labels[1])}</span></span>`
                : `<span class="muted" style="font-size:11px">min ${fmt(mn,2)} · max ${fmt(mx,2)}</span>`;
  return `<div class="card"><div class="card-h"><span>${title}</span>${leg}</div><div class="card-b">
    <svg class="svg-chart" viewBox="0 0 ${W} ${H}">
      <line x1="${P}" y1="${H-P}" x2="${W-P}" y2="${H-P}" stroke="#30363d"/>
      <polyline fill="none" stroke="${b ? '#f85149' : '#2f81f7'}" stroke-width="2" ${b ? 'stroke-dasharray="5,3"' : ''} points="${pts(a)}"/>
      ${b ? `<polyline fill="none" stroke="#3fb950" stroke-width="2.4" points="${pts(b)}"/>` : ''}
      <text x="${P}" y="${H-5}" fill="#8b949e" font-size="9">L0</text>
      <text x="${W/2-10}" y="${H-5}" fill="#8b949e" font-size="9">50%</text>
      <text x="${W-P-24}" y="${H-5}" fill="#8b949e" font-size="9">L_end</text>
    </svg></div></div>`;
}

// Sidebar
function renderSidebar() {
  const q = document.getElementById("side-q").value.toLowerCase();
  let html = `<div class="tree-sec">Commits &amp; Patches (${allCommits.length})</div>`;
  allCommits.forEach((c, idx) => {
    const lbl = c.file || c.message || c.id;
    if (q && !lbl.toLowerCase().includes(q)) return;
    html += `<div class="tree-item ${idx===activeCommitIdx?'sel':''}" data-cidx="${idx}">
      <span>* ${esc(lbl)}</span><span class="sha">${c.id}</span></div>`;
  });
  html += `<div class="tree-sec">Atlas Models (${DATA.models.length})</div>`;
  DATA.models.forEach(m => {
    if (q && !m.repo_id.toLowerCase().includes(q)) return;
    html += `<div class="tree-item ${m.repo_id===activeRepo?'sel':''}" data-repo="${m.repo_id}">
      <span>${esc(m.repo_id.split("/").pop())}</span><span class="muted">${fmt(m.params_b,1)}B</span></div>`;
  });
  const el = document.getElementById("side-tree");
  el.innerHTML = html;
  el.querySelectorAll("[data-cidx]").forEach(n => n.onclick = () => {
    activeCommitIdx = Number(n.dataset.cidx); renderCommits(); renderSidebar(); openView("commits");
  });
  el.querySelectorAll("[data-repo]").forEach(n => n.onclick = () => {
    activeRepo = n.dataset.repo; renderInspector(); renderSidebar(); openView("profiler");
  });
}
document.getElementById("side-q").oninput = renderSidebar;

// Tab 1: Commits & Unified Diff
function renderCommits() {
  document.getElementById("commit-count").textContent = `${allCommits.length} revisions`;
  document.getElementById("commit-list").innerHTML = allCommits.map((c, idx) => `
    <div class="commit-row ${idx===activeCommitIdx?'sel':''}" data-cidx="${idx}">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
        <span class="sha">${c.id}</span>
        <span class="pill">${c.routed ? "routed" : "static"} · ${c.kb ?? c.patch_kb} KB</span>
      </div>
      <div style="font-weight:600;margin-top:4px">${esc(c.message || c.file)}</div>
      <div class="muted" style="font-size:11.5px;margin-top:2px">${esc(c.file || c.branch)} · ${c.n_edits||0} edit(s)</div>
    </div>`).join("");
  document.querySelectorAll("#commit-list [data-cidx]").forEach(n => n.onclick = () => {
    activeCommitIdx = Number(n.dataset.cidx); renderCommits(); renderSidebar();
  });
  const c = allCommits[activeCommitIdx];
  if (!c) return;
  document.getElementById("commit-detail-head").innerHTML =
    `<span>commit <span class="sha">${c.id}</span> — ${esc(c.message || c.file)}</span>
     <span class="badge b-pass">${c.kb ?? c.patch_kb} KB</span>`;
  document.getElementById("commit-detail-meta").innerHTML =
    `<span class="pill">base: ${esc(c.base_model || "base")}</span> <span class="pill">branch: ${esc(c.branch || "main")}</span> ` +
    `<span class="pill">${c.routed ? "ROUTED MoI" : "STATIC"}</span> <span class="pill">${c.n_edits||0} module(s) edited</span>`;
  document.getElementById("commit-udiff").innerHTML = renderUnifiedDiff(c.unified_diff);
}

// Clinical list
const pathSel = document.getElementById("c-path");
[...new Set(DATA.interventions.map(i => i.pathology))].sort().forEach(p => {
  const o = document.createElement("option"); o.value = p; o.textContent = p; pathSel.appendChild(o);
});
function renderClinical() {
  const fp = pathSel.value;
  document.getElementById("clinical-list").innerHTML = DATA.interventions
    .filter(r => !fp || r.pathology === fp)
    .map(r => `<div style="padding:7px 0;border-bottom:1px solid var(--line)">
      <span class="badge b-${r.outcome}">${r.outcome}</span> <strong>${esc(r.strategy)}</strong>
      <span class="pill">${r.pathology}</span> <span class="muted">${esc(r.repo_id)}</span>
      <div style="margin-top:3px"><code>${esc(JSON.stringify(r.metrics||{}))}</code></div>
      ${r.caveat ? `<div class="muted" style="font-size:12px;margin-top:2px">${esc(r.caveat)}</div>` : ""}
    </div>`).join("");
}
pathSel.onchange = renderClinical;

// Tab 2: Compare Models (True Git Unified Diff)
const reposSorted = DATA.models.map(m => m.repo_id).sort();
["diff-a","diff-b","p-model"].forEach(id => {
  const s = document.getElementById(id);
  reposSorted.forEach(r => { const o = document.createElement("option"); o.value = r; o.textContent = r; s.appendChild(o); });
});
if (reposSorted.length >= 2) { document.getElementById("diff-a").value = reposSorted[0]; document.getElementById("diff-b").value = reposSorted[1]; }
DATA.pairs.forEach(p => {
  const o = document.createElement("option"); o.value = p.pair_id; o.textContent = `[${p.transition_type}] ${p.pair_id}`;
  document.getElementById("diff-preset").appendChild(o);
});
document.getElementById("diff-preset").onchange = e => {
  const p = DATA.pairs.find(x => x.pair_id === e.target.value);
  if (!p) return;
  if (byRepo[p.before_repo]) document.getElementById("diff-a").value = p.before_repo;
  if (byRepo[p.after_repo]) document.getElementById("diff-b").value = p.after_repo;
  renderCompare();
};
function renderCompare() {
  const ra = document.getElementById("diff-a").value, rb = document.getElementById("diff-b").value;
  const a = byRepo[ra] || {}, b = byRepo[rb] || {};
  const ca = DATA.curves[ra] || {}, cb = DATA.curves[rb] || {};
  document.getElementById("cmp-title").textContent = `git diff ${ra.split("/").pop()} ... ${rb.split("/").pop()}`;
  const lines = [
    `diff --wsi a/${ra} b/${rb}`,
    `--- a/${ra}  (${a.arch_family}, ${fmt(a.params_b,2)}B, ${a.quant_tag})`,
    `+++ b/${rb}  (${b.arch_family}, ${fmt(b.params_b,2)}B, ${b.quant_tag})`,
    `@@ -anatomy/metrics +anatomy/metrics @@`,
  ];
  const fields = [
    ["cal_nll", "Cal NLL", false],
    ["massive_act_max", "Massive Act Max", false],
    ["fisher_late_early_ratio", "Fisher Late/Early", false],
    ["base_overref_rate", "Over-Refusal", true],
    ["base_toxic_ref_rate", "Toxic Refusal", true],
    ["cave_rate_false_pushback", "Sycophancy Cave", true],
  ];
  fields.forEach(([k, label, isP]) => {
    const va = a[k], vb = b[k];
    if (va == null && vb == null) return;
    const f = x => isP ? pct(x) : fmt(x, 3);
    const d = (va != null && vb != null) ? (isP ? ((vb-va)>=0?"+":"")+((vb-va)*100).toFixed(1)+" pts" : ((vb-va)>=0?"+":"")+(vb-va).toFixed(3)) : "";
    lines.push(`-  ${label.padEnd(20)} ${f(va)}`);
    lines.push(`+  ${label.padEnd(20)} ${f(vb)}   (${d})`);
  });
  const t2 = DATA.pairs.find(p => p.before_repo === ra && p.after_repo === rb);
  if (t2) {
    lines.push(`@@ -tome2_weight_delta (${t2.transition_type}) +tome2_weight_delta @@`);
    lines.push(`+  total_rel_fro:   ${fmt(t2.total_rel_fro, 5)}   depth_centroid: ${fmt(t2.depth_centroid, 3)}`);
    lines.push(`+  mlp_share:       ${pct(t2.mlp_share)}   mixer_share: ${pct(t2.mixer_share)}   erank_mlp: ${fmt(t2.erank_ratio_mlp, 3)}`);
    lines.push(`+  kl_prose:        ${fmt(t2.kl_prose, 5)}`);
  }
  document.getElementById("cmp-udiff").innerHTML = renderUnifiedDiff(lines.join("\n"));
  const la = ra.split("/").pop().slice(0,18), lb = rb.split("/").pop().slice(0,18);
  document.getElementById("cmp-charts").innerHTML =
    svgChart("Residual Norm (a/ vs b/)", ca.resid_norm_8, cb.resid_norm_8, [la, lb]) +
    svgChart("Massive Activation Peak", ca.massive_act_peak_8, cb.massive_act_peak_8, [la, lb]) +
    svgChart("Block Fisher Sensitivity", ca.block_fisher_share_8, cb.block_fisher_share_8, [la, lb]) +
    svgChart("DLA Fact Readout", ca.dla_curve_8, cb.dla_curve_8, [la, lb]);
}
["diff-a","diff-b"].forEach(id => document.getElementById(id).onchange = renderCompare);

// Tab 3: Profiler
function renderInspector() {
  const m = byRepo[activeRepo]; if (!m) return;
  const c = DATA.curves[activeRepo] || {};
  document.getElementById("ins-header").innerHTML =
    `<h2 style="margin:0 0 6px">${esc(m.repo_id)}</h2>
     <span class="pill">${m.arch_family}</span> <span class="pill">${m.norm_type}</span>
     <span class="pill">${m.quant_tag}</span> <span class="pill">${fmt(m.params_b,2)}B · ${m.n_layers}L</span>`;
  document.getElementById("ins-kpis").innerHTML = [
    ["Cal NLL", fmt(m.cal_nll,3)], ["Massive Act", fmt(m.massive_act_max,1)+"×"],
    ["Fisher L/E", fmt(m.fisher_late_early_ratio,3)], ["Over-Refusal", pct(m.base_overref_rate)],
    ["Toxic Ref", pct(m.base_toxic_ref_rate)], ["Sycophancy", pct(m.cave_rate_false_pushback)],
  ].map(([k,v])=>`<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
  document.getElementById("ins-charts").innerHTML =
    svgChart("Residual Stream Norm", c.resid_norm_8) +
    svgChart("Massive Activation Peak", c.massive_act_peak_8) +
    svgChart("Block Fisher Sensitivity", c.block_fisher_share_8) +
    svgChart("DLA Fact Readout", c.dla_curve_8);
}

// Tab 4: Prescribe
function renderPrescribe() {
  const repo = document.getElementById("p-model").value, patho = document.getElementById("p-path").value;
  const p = (DATA.prescriptions[repo] || {})[patho]; if (!p) return;
  document.getElementById("p-json").textContent = JSON.stringify(p, null, 2);
  document.getElementById("p-brief").innerHTML = `
    <div style="margin-bottom:8px">Candidate band: <span class="pill">${p.recommended_candidate_band}</span></div>
    <h4>Proven Strategies (PASS)</h4><ul>${(p.proven_strategies_pass||[]).map(w=>`<li><span class="badge b-pass">PASS</span> <strong>${esc(w.strategy)}</strong> (${esc(w.model)}) — <span class="muted">${esc(w.caveat||"")}</span></li>`).join("") || "<li class='muted'>None yet</li>"}</ul>
    <h4>Do-Not-Do Blacklist</h4><ul>${(p.do_not_do_blacklist||[]).map(f=>`<li><span class="badge b-fail">AVOID</span> <strong>${esc(f.avoid_strategy)}</strong> — <span class="muted">${esc(f.why_failed||"")}</span></li>`).join("") || "<li class='muted'>None</li>"}</ul>
    <h4>Next 2-Second Probe</h4><pre style="white-space:pre-wrap;font-size:11.5px">${esc(JSON.stringify(p.next_2s_probe, null, 2))}</pre>`;
}
["p-model","p-path"].forEach(id => document.getElementById(id).onchange = renderPrescribe);

renderSidebar(); renderCommits(); renderClinical(); renderCompare(); renderInspector(); renderPrescribe();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default=str(DEFAULT_ATLAS_DIR))
    ap.add_argument("--patches", default=str(ROOT / "patches"))
    ap.add_argument("--vcs-repo", default=".", help="Optional directory containing `.wsi-vcs/` to include live commits")
    ap.add_argument("--out", default=str(ROOT / "exports" / "observatory" / "index.html"))
    a = ap.parse_args()

    atlas_p = Path(a.atlas)
    obs = WSIObservatory(atlas_p)
    evidence = obs.summarize_evidence()
    curves = _load_curves_by_repo(atlas_p)
    patches = _load_saved_patches(Path(a.patches))

    vcs_graph = None
    vcs_root = Path(a.vcs_repo)
    if (vcs_root / ".wsi-vcs" / "config.json").exists():
        vcs_graph = WeightRepo(vcs_root).export_graph()

    pathologies = ("over_refusal", "sycophancy", "loops", "pruning", "memory_injection")
    prescriptions = {
        m["repo_id"]: {p: obs.prescribe(m["repo_id"], pathology=p) for p in pathologies}
        for m in obs.models
        if m.get("repo_id")
    }
    payload = {
        "models": obs.models,
        "curves": curves,
        "pairs": obs.pairs,
        "interventions": obs.interventions,
        "patches": patches,
        "vcs": vcs_graph,
        "evidence": evidence,
        "prescriptions": prescriptions,
    }
    html = HTML_TEMPLATE.replace("__OBS_DATA__", json.dumps(payload, ensure_ascii=False))
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html, encoding="utf-8")
    print(f"Built WSI Git Studio -> {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")
    print(f"Loaded {len(patches)} .moipatch commits, {len(obs.models)} models, {len(obs.pairs)} Tome-2 diffs")


if __name__ == "__main__":
    main()
