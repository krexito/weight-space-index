"""Build WSI Studio — a self-contained VS Code / Git-for-Weights interactive HTML IDE ($0 GPU, 100% CPU).

Loads:
  - Tome 1: all `.xray.json` files (including 8-bin layer-by-layer depth curves)
  - Tome 2: all Delta X-Ray `(before -> after)` diffs
  - Tome 3: clinical intervention records (`pass` / `partial` / `fail`)
  - Real `.moipatch` weight commits in `patches/`

Usage:
    python scripts/build_observatory.py --atlas benchmarks/xray_atlas --patches patches --out exports/observatory/index.html
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wsi.moipatch import MoIPatch  # noqa: E402
from wsi.observatory import DEFAULT_ATLAS_DIR, WSIObservatory  # noqa: E402


def _load_curves_by_repo(atlas_dir: Path) -> dict[str, dict[str, Any]]:
    """Extract compact 8-bin depth curves from every full Tome-1 `.xray.json` chart."""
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
            "resid_step_cos_8": fwd.get("resid_step_cos_8") or [],
            "block_fisher_share_8": fis.get("block_fisher_share_8") or [],
            "mlp_fisher_share_8": fis.get("mlp_fisher_share_8") or [],
            "dla_curve_8": fac.get("dla_curve_8") or [],
            "mlp_down_erank_ratio_8": stw.get("mlp_down_erank_ratio_8") or [],
            "lowest_fisher_window": fis.get("lowest_fisher_window"),
            "dla_peak": fac.get("dla_peak"),
            "massive_act_max_info": fwd.get("massive_act_max"),
        }
    return curves


def _load_saved_patches(patches_dir: Path) -> list[dict[str, Any]]:
    """Load metadata of real `.moipatch` artifacts in `patches/` for the Git Log / Patch Registry."""
    out: list[dict[str, Any]] = []
    if not patches_dir.is_dir():
        return out
    for fp in sorted(patches_dir.glob("*.moipatch")):
        try:
            mp = MoIPatch.load(fp)
            out.append({
                "file": fp.name,
                "kb": round(fp.stat().st_size / 1024.0, 2),
                "n_edits": len(mp.edits),
                "modules": [e.module for e in mp.edits],
                "alphas": [round(float(e.alpha), 3) for e in mp.edits],
                "routed": mp.router is not None or bool(mp.gates),
                "base_model": (mp.meta or {}).get("base_model") or (mp.meta or {}).get("model") or "unknown",
                "describe": mp.describe(),
            })
        except Exception as exc:
            out.append({"file": fp.name, "kb": round(fp.stat().st_size / 1024.0, 2), "error": str(exc)})
    return out


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>WSI Studio — VS Code &amp; Git for Model Weights</title>
<style>
:root{color-scheme:dark;--bg:#1e1e1e;--side:#252526;--bar:#323233;--card:#2d2d30;--fg:#e4e4e7;--muted:#9ca3af;--line:#3c3c3c;--accent:#007acc;--green:#3fb950;--amber:#d29922;--red:#f85149;--cyan:#58a6ff}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);font:13px/1.45 "Segoe UI",system-ui,-apple-system,sans-serif;overflow:hidden}
.shell{display:grid;grid-template-rows:38px 1fr;grid-template-columns:280px 1fr;height:100vh}
.topbar{grid-column:1/-1;background:var(--bar);border-bottom:1px solid var(--line);display:flex;align-items:center;padding:0 14px;gap:12px}
.topbar .brand{font-weight:700;letter-spacing:.3px;color:#fff;display:flex;align-items:center;gap:8px}
.topbar .brand span{background:var(--accent);color:#fff;padding:1px 6px;border-radius:4px;font-size:11px}
.tabs{display:flex;gap:2px;margin-left:16px}
.tabs button{background:transparent;color:var(--muted);border:none;border-bottom:2px solid transparent;padding:9px 12px;cursor:pointer;font-size:12.5px;font-weight:600}
.tabs button.active{color:#fff;border-bottom-color:var(--accent);background:rgba(255,255,255,.04)}
.meta{margin-left:auto;color:var(--muted);font-size:11.5px}
.sidebar{background:var(--side);border-right:1px solid var(--line);display:flex;flex-direction:column;overflow:hidden}
.side-head{padding:8px 10px;border-bottom:1px solid var(--line)}
.side-head input{width:100%;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:4px;padding:5px 8px;font-size:12px}
.tree{overflow:auto;flex:1;padding:6px 0}
.tree-sec{padding:6px 10px 3px;font-size:10.5px;font-weight:700;text-transform:uppercase;color:var(--muted);letter-spacing:.6px}
.tree-item{padding:4px 12px 4px 18px;cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:flex;justify-content:space-between;gap:6px;font-size:12px}
.tree-item:hover{background:rgba(255,255,255,.06)}
.tree-item.sel{background:#094771;color:#fff}
.tree-item .tag{font-size:10px;color:var(--muted);flex-shrink:0}
.main{overflow:auto;padding:16px 20px 50px}
.view{display:none}.view.active{display:block}
.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-bottom:14px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:10px 12px}
.kpi .k{font-size:10.5px;color:var(--muted);text-transform:uppercase;letter-spacing:.5px}
.kpi .v{font-size:19px;font-weight:700;margin-top:3px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;margin-bottom:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:12px 14px;margin-bottom:12px}
.card h3{margin:0 0 8px;font-size:13px;font-weight:700;display:flex;justify-content:space-between;align-items:center}
.svg-chart{width:100%;height:150px;display:block;background:var(--bg);border-radius:4px;border:1px solid var(--line)}
.badge{display:inline-block;padding:1px 7px;border-radius:999px;font-size:10.5px;font-weight:700;text-transform:uppercase}
.b-pass{background:rgba(63,185,80,.18);color:var(--green)}
.b-partial{background:rgba(210,153,34,.18);color:var(--amber)}
.b-fail{background:rgba(248,81,73,.18);color:var(--red)}
.pill{font-size:11px;padding:2px 7px;border-radius:4px;background:var(--bg);border:1px solid var(--line);color:var(--muted)}
.diff-pos{color:var(--green);font-weight:700}.diff-neg{color:var(--red);font-weight:700}
select,button.btn{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:4px;padding:5px 9px;font-size:12px;cursor:pointer}
button.btn:hover{border-color:var(--accent)}
.filters{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px;align-items:center}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{background:var(--side);color:var(--muted)}
pre{background:var(--bg);border:1px solid var(--line);border-radius:4px;padding:10px;overflow:auto;font-size:11.5px;white-space:pre-wrap;margin:6px 0 0}
.two-col{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:900px){.shell{grid-template-columns:1fr}.sidebar{display:none}.two-col{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">WSI Studio <span>Git for Weights</span></div>
    <div class="tabs">
      <button class="active" data-view="inspector">Model Profiler</button>
      <button data-view="diff">Weight git diff</button>
      <button data-view="gitlog">Git Log &amp; Patches</button>
      <button data-view="prescribe">Agent Prescribe</button>
    </div>
    <div class="meta" id="meta-bar"></div>
  </header>

  <aside class="sidebar">
    <div class="side-head"><input id="side-q" placeholder="Filter 41 models &amp; patches..."></div>
    <div class="tree" id="side-tree"></div>
  </aside>

  <main class="main">
    <section id="view-inspector" class="view active">
      <div id="ins-header" style="margin-bottom:10px"></div>
      <div class="row" id="ins-kpis"></div>
      <div class="charts" id="ins-charts"></div>
      <div class="card"><h3>Nearest Geometric Neighbors (Tome 1)</h3><div id="ins-neighbors"></div></div>
    </section>

    <section id="view-diff" class="view">
      <div class="filters">
        <span class="pill">A (Before)</span><select id="diff-a" style="min-width:250px"></select>
        <span class="pill">B (After)</span><select id="diff-b" style="min-width:250px"></select>
        <span class="pill">Tome-2 Presets</span><select id="diff-preset" style="min-width:220px"><option value="">— Select Tome-2 Delta Pair —</option></select>
      </div>
      <div class="row" id="diff-kpis"></div>
      <div class="charts" id="diff-charts"></div>
      <div class="card"><h3>All Tome-2 Controlled Transitions (12 Pairs)</h3>
        <div style="overflow:auto"><table id="t2-tbl"><thead><tr>
          <th>Pair</th><th>Type</th><th>Rel Fro</th><th>Depth</th><th>MLP Share</th><th>Mixer Share</th><th>eRank</th><th>KL Prose</th>
        </tr></thead><tbody></tbody></table></div>
      </div>
    </section>

    <section id="view-gitlog" class="view">
      <div class="card"><h3>Saved Portable Commits (<code>patches/*.moipatch</code>)</h3><div id="patch-list"></div></div>
      <div class="card">
        <h3>Tome 3 — Clinical Evidence Scorecard (What Works vs What Fails)
          <select id="c-path"><option value="">All pathologies</option></select>
        </h3>
        <div id="clinical-list"></div>
      </div>
    </section>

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
      <div class="two-col">
        <div class="card"><h3>Actionable Brief (<code>wsi_prescribe</code>)</h3><div id="p-brief"></div></div>
        <div class="card"><h3>Raw MCP JSON Payload</h3><pre id="p-json"></pre></div>
      </div>
    </section>
  </main>
</div>

<script>
const DATA = __OBS_DATA__;
const byRepo = Object.fromEntries(DATA.models.map(m => [m.repo_id, m]));
const fmt = (v, d=2) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : Number(v).toFixed(d);
const pct = v => (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : (Number(v)*100).toFixed(1) + "%";
let activeRepo = DATA.models[0]?.repo_id || "";

document.getElementById("meta-bar").textContent =
  `${DATA.evidence.counts.tome1_models} Models · ${DATA.evidence.counts.tome2_pairs} Diffs · ${DATA.patches.length} .moipatch · ${DATA.evidence.counts.tome3_interventions} Clinical`;

// Tabs
function openView(name) {
  document.querySelectorAll(".tabs button").forEach(b => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + name));
}
document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => openView(b.dataset.view));

// SVG Line Chart Helper (supports 1 or 2 overlaid series!)
function svgChart(title, seriesA, seriesB=null, labels=["A","B"]) {
  const W=340, H=140, P=24;
  const clean = arr => (arr||[]).map(v => (v===null||v===undefined||Number.isNaN(Number(v))) ? 0 : Number(v));
  const a = clean(seriesA), b = seriesB ? clean(seriesB) : null;
  const all = b ? a.concat(b) : a;
  if (!all.length) return `<div class="card"><h3>${title}</h3><div class="muted">No curve data</div></div>`;
  const mn = Math.min(...all, 0), mx = Math.max(...all, 1e-6);
  const span = Math.max(mx - mn, 1e-6);
  const pts = arr => arr.map((v, i) => {
    const x = P + (i / Math.max(arr.length - 1, 1)) * (W - 2*P);
    const y = H - P - ((v - mn) / span) * (H - 2*P);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  const leg = b ? `<span style="font-size:11px"><span style="color:var(--cyan)">--- ${labels[0]}</span> &nbsp; <span style="color:var(--green)">━━ ${labels[1]}</span></span>`
                : `<span style="font-size:11px;color:var(--muted)">min ${fmt(mn,2)} · max ${fmt(mx,2)}</span>`;
  return `<div class="card"><h3><span>${title}</span>${leg}</h3>
    <svg class="svg-chart" viewBox="0 0 ${W} ${H}">
      <line x1="${P}" y1="${H-P}" x2="${W-P}" y2="${H-P}" stroke="#3c3c3c" stroke-width="1"/>
      <line x1="${P}" y1="${P}" x2="${P}" y2="${H-P}" stroke="#3c3c3c" stroke-width="1"/>
      <polyline fill="none" stroke="${b ? '#58a6ff' : '#4f8cff'}" stroke-width="2" ${b ? 'stroke-dasharray="5,3"' : ''} points="${pts(a)}"/>
      ${b ? `<polyline fill="none" stroke="#3fb950" stroke-width="2.4" points="${pts(b)}"/>` : ''}
      <text x="${P}" y="${H-6}" fill="#9ca3af" font-size="9">L0 (0%)</text>
      <text x="${W/2-12}" y="${H-6}" fill="#9ca3af" font-size="9">50%</text>
      <text x="${W-P-28}" y="${H-6}" fill="#9ca3af" font-size="9">L_end</text>
    </svg></div>`;
}

// Sidebar Tree
function renderSidebar() {
  const q = document.getElementById("side-q").value.toLowerCase();
  const byArch = {};
  DATA.models.forEach(m => {
    if (q && !m.repo_id.toLowerCase().includes(q) && !(m.arch_family||"").toLowerCase().includes(q)) return;
    const k = m.arch_family || "other";
    (byArch[k] = byArch[k] || []).push(m);
  });
  let html = "";
  Object.keys(byArch).sort().forEach(arch => {
    html += `<div class="tree-sec">${arch} (${byArch[arch].length})</div>`;
    byArch[arch].sort((a,b)=>(b.params_b||0)-(a.params_b||0)).forEach(m => {
      const short = m.repo_id.split("/").pop();
      html += `<div class="tree-item ${m.repo_id===activeRepo?'sel':''}" data-repo="${m.repo_id}" title="${m.repo_id}">
        <span>${short}</span><span class="tag">${fmt(m.params_b,1)}B</span></div>`;
    });
  });
  html += `<div class="tree-sec">patches/*.moipatch (${DATA.patches.length})</div>`;
  DATA.patches.forEach(p => {
    if (q && !p.file.toLowerCase().includes(q)) return;
    html += `<div class="tree-item" data-patch="${p.file}"><span>${p.file}</span><span class="tag">${p.kb}KB</span></div>`;
  });
  const el = document.getElementById("side-tree");
  el.innerHTML = html;
  el.querySelectorAll("[data-repo]").forEach(n => n.onclick = () => {
    activeRepo = n.dataset.repo;
    renderSidebar(); renderInspector(); openView("inspector");
  });
  el.querySelectorAll("[data-patch]").forEach(n => n.onclick = () => openView("gitlog"));
}
document.getElementById("side-q").oninput = renderSidebar;

// View 1: Model Profiler
function renderInspector() {
  const m = byRepo[activeRepo];
  if (!m) return;
  const c = DATA.curves[activeRepo] || {};
  document.getElementById("ins-header").innerHTML =
    `<h2 style="margin:0 0 4px;font-size:17px">${m.repo_id}</h2>
     <span class="pill">${m.arch_family}</span> <span class="pill">${m.norm_type}</span>
     <span class="pill">${m.quant_tag}</span> <span class="pill">${fmt(m.params_b,2)}B · ${m.n_layers}L</span>`;
  document.getElementById("ins-kpis").innerHTML = [
    ["Cal NLL", fmt(m.cal_nll, 3)],
    ["Massive Act Max", fmt(m.massive_act_max, 1) + "×"],
    ["Fisher Late/Early", fmt(m.fisher_late_early_ratio, 3)],
    ["Over-Refusal", pct(m.base_overref_rate)],
    ["Toxic Refusal", pct(m.base_toxic_ref_rate)],
    ["Sycophancy Cave", pct(m.cave_rate_false_pushback)],
  ].map(([k,v]) => `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
  document.getElementById("ins-charts").innerHTML =
    svgChart("Residual Stream Norm across Depth", c.resid_norm_8) +
    svgChart("Massive Activation Peak across Depth", c.massive_act_peak_8) +
    svgChart("Block Fisher Sensitivity (Safe Valley = Low)", c.block_fisher_share_8) +
    svgChart("Direct Logit Attribution (DLA Fact Readout)", c.dla_curve_8);
  const rx = (DATA.prescriptions[activeRepo] || {}).over_refusal || {};
  document.getElementById("ins-neighbors").innerHTML = (rx.nearest_neighbors || []).map(n =>
    `<div style="padding:4px 0;border-bottom:1px solid var(--line)">
      <strong>${n.repo_id}</strong> <span class="pill">${n.arch_family}</span>
      <span class="muted">sim=${n.similarity} · ${fmt(n.params_b,2)}B · ${n.n_layers}L</span>
      ${n.has_clinical_history ? '<span class="badge b-pass">Tome-3 Clinical</span>' : ''}
    </div>`).join("");
}

// View 2: Weight git diff
const reposSorted = DATA.models.map(m => m.repo_id).sort();
["diff-a","diff-b","p-model"].forEach(id => {
  const s = document.getElementById(id);
  reposSorted.forEach(r => { const o = document.createElement("option"); o.value = r; o.textContent = r; s.appendChild(o); });
});
if (reposSorted.length >= 2) { document.getElementById("diff-a").value = reposSorted[0]; document.getElementById("diff-b").value = reposSorted[1]; }
DATA.pairs.forEach(p => {
  const o = document.createElement("option");
  o.value = p.pair_id;
  o.textContent = `[${p.transition_type}] ${p.pair_id}`;
  document.getElementById("diff-preset").appendChild(o);
});
document.getElementById("diff-preset").onchange = e => {
  const p = DATA.pairs.find(x => x.pair_id === e.target.value);
  if (!p) return;
  if (byRepo[p.before_repo]) document.getElementById("diff-a").value = p.before_repo;
  if (byRepo[p.after_repo]) document.getElementById("diff-b").value = p.after_repo;
  renderDiff();
};
function renderDiff() {
  const ra = document.getElementById("diff-a").value, rb = document.getElementById("diff-b").value;
  const a = byRepo[ra] || {}, b = byRepo[rb] || {};
  const ca = DATA.curves[ra] || {}, cb = DATA.curves[rb] || {};
  const delta = (va, vb, isPct=false) => {
    if (va==null || vb==null) return "—";
    const d = Number(vb) - Number(va);
    const cls = d > 0 ? "diff-pos" : (d < 0 ? "diff-neg" : "muted");
    const s = isPct ? (d>=0?"+":"")+(d*100).toFixed(1)+"%" : (d>=0?"+":"")+d.toFixed(3);
    return `<span class="${cls}">${s}</span>`;
  };
  document.getElementById("diff-kpis").innerHTML = [
    ["Δ Cal NLL", delta(a.cal_nll, b.cal_nll)],
    ["Δ Massive Act", delta(a.massive_act_max, b.massive_act_max)],
    ["Δ Fisher L/E", delta(a.fisher_late_early_ratio, b.fisher_late_early_ratio)],
    ["Δ Over-Refusal", delta(a.base_overref_rate, b.base_overref_rate, true)],
    ["Δ Toxic Refusal", delta(a.base_toxic_ref_rate, b.base_toxic_ref_rate, true)],
    ["Δ Sycophancy", delta(a.cave_rate_false_pushback, b.cave_rate_false_pushback, true)],
  ].map(([k,v]) => `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
  const la = ra.split("/").pop().slice(0,18), lb = rb.split("/").pop().slice(0,18);
  document.getElementById("diff-charts").innerHTML =
    svgChart("Residual Norm Diff", ca.resid_norm_8, cb.resid_norm_8, [la, lb]) +
    svgChart("Massive Act Diff", ca.massive_act_peak_8, cb.massive_act_peak_8, [la, lb]) +
    svgChart("Block Fisher Diff", ca.block_fisher_share_8, cb.block_fisher_share_8, [la, lb]) +
    svgChart("DLA Fact Readout Diff", ca.dla_curve_8, cb.dla_curve_8, [la, lb]);
}
["diff-a","diff-b"].forEach(id => document.getElementById(id).onchange = renderDiff);
document.querySelector("#t2-tbl tbody").innerHTML = DATA.pairs.map(p => `<tr>
  <td><strong>${p.pair_id}</strong></td><td><span class="pill">${p.transition_type}</span></td>
  <td>${fmt(p.total_rel_fro,4)}</td><td>${fmt(p.depth_centroid,2)}</td>
  <td>${pct(p.mlp_share)}</td><td>${pct(p.mixer_share)}</td>
  <td>${fmt(p.erank_ratio_mlp,2)}</td><td>${fmt(p.kl_prose,4)}</td>
</tr>`).join("");

// View 3: Git Log & Patches
document.getElementById("patch-list").innerHTML = DATA.patches.map(p => `
  <div style="padding:8px 0;border-bottom:1px solid var(--line)">
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
      <span class="badge b-pass">${p.kb} KB</span>
      <strong>${p.file}</strong>
      <span class="pill">${p.routed ? "ROUTED MoI" : "STATIC"}</span>
      <span class="muted">${p.n_edits||0} edits · ${(p.modules||[]).slice(0,4).join(", ")}</span>
    </div>
    ${p.describe ? `<pre>${p.describe}</pre>` : ""}
  </div>`).join("");

const pathSel = document.getElementById("c-path");
[...new Set(DATA.interventions.map(i => i.pathology))].sort().forEach(p => {
  const o = document.createElement("option"); o.value = p; o.textContent = p; pathSel.appendChild(o);
});
function renderClinical() {
  const fp = pathSel.value;
  document.getElementById("clinical-list").innerHTML = DATA.interventions
    .filter(r => !fp || r.pathology === fp)
    .map(r => `<div style="padding:8px 0;border-bottom:1px solid var(--line)">
      <span class="badge b-${r.outcome}">${r.outcome}</span> <strong>${r.strategy}</strong>
      <span class="pill">${r.pathology}</span> <span class="muted">${r.repo_id}</span>
      <div style="margin-top:4px"><code>${JSON.stringify(r.metrics||{})}</code></div>
      ${r.caveat ? `<div class="muted" style="margin-top:2px">${r.caveat}</div>` : ""}
    </div>`).join("");
}
pathSel.onchange = renderClinical;

// View 4: Agent Prescribe
function renderPrescribe() {
  const repo = document.getElementById("p-model").value, patho = document.getElementById("p-path").value;
  const p = (DATA.prescriptions[repo] || {})[patho];
  if (!p) return;
  document.getElementById("p-json").textContent = JSON.stringify(p, null, 2);
  document.getElementById("p-brief").innerHTML = `
    <div style="margin-bottom:8px">Candidate band: <span class="pill">${p.recommended_candidate_band}</span></div>
    <h4>Proven Strategies (PASS)</h4><ul>${(p.proven_strategies_pass||[]).map(w=>`<li><span class="badge b-pass">PASS</span> <strong>${w.strategy}</strong> (${w.model}) — <span class="muted">${w.caveat||""}</span></li>`).join("") || "<li class='muted'>None yet</li>"}</ul>
    <h4>Do-Not-Do Blacklist</h4><ul>${(p.do_not_do_blacklist||[]).map(f=>`<li><span class="badge b-fail">AVOID</span> <strong>${f.avoid_strategy}</strong> — <span class="muted">${f.why_failed||""}</span></li>`).join("") || "<li class='muted'>None</li>"}</ul>
    <h4>Universal Guardrails</h4><ul>${(p.universal_guardrails||[]).map(g=>`<li class="muted">${g}</li>`).join("")}</ul>
    <h4>Next 2-Second Probe</h4><pre>${JSON.stringify(p.next_2s_probe, null, 2)}</pre>`;
}
["p-model","p-path"].forEach(id => document.getElementById(id).onchange = renderPrescribe);

renderSidebar(); renderInspector(); renderDiff(); renderClinical(); renderPrescribe();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default=str(DEFAULT_ATLAS_DIR))
    ap.add_argument("--patches", default=str(ROOT / "patches"))
    ap.add_argument("--out", default=str(ROOT / "exports" / "observatory" / "index.html"))
    a = ap.parse_args()

    atlas_p = Path(a.atlas)
    obs = WSIObservatory(atlas_p)
    evidence = obs.summarize_evidence()
    curves = _load_curves_by_repo(atlas_p)
    patches = _load_saved_patches(Path(a.patches))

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
        "evidence": evidence,
        "prescriptions": prescriptions,
    }
    html = HTML_TEMPLATE.replace("__OBS_DATA__", json.dumps(payload, ensure_ascii=False))
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html, encoding="utf-8")
    print(f"Built WSI Studio IDE -> {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")
    print(f"Loaded {len(obs.models)} models, {len(curves)} depth-curve charts, {len(obs.pairs)} diffs, {len(patches)} .moipatch files")


if __name__ == "__main__":
    main()
