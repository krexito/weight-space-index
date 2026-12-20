# Weight-Space Index (`wsi`)

**Locate, audit, and surgically patch LLM `.safetensors` weights with zero fine-tuning and `0.0%` drift outside the target behavior.**

Built to work standalone or alongside [`wsr` (Weight-Space Reading)](./wsr), **Weight-Space Index (`wsi`)** maps neural circuits directly in weight space and exports portable, SHA-256-verified `.moipatch` files (`11–284 KB`), live-routed Mixture-of-Indexes (`MoI`) servers, and drop-in static `.safetensors` checkpoints.

> **Quick Links:**
> [Hugging Face Model (`LFM3-1.7B`)](https://huggingface.co/krexito/LFM3-1.7B-Surgical-Abliterated) ·
> [Hugging Face `.moipatch` Collection](https://huggingface.co/krexito/wsi-moipatches) ·
> [Technical Write-up (`WRITEUP.md`)](./WRITEUP.md) ·
> [1-Line Findings Index](./research/findings_index.md) ·
> [3-Tome Model Atlas](./benchmarks/xray_atlas/ATLAS_HANDBOOK.md)

---

## What `wsi` Does

* **Surgical Behavioral Patching (`.moipatch`):** Fix over-refusal, sycophancy, or reasoning loops by editing as little as `0.0076%` of weights (`64` neurons) — either baked statically with the zero-dependency Rust baker (`wsi-bake`) or routed live (`Mixture of Indexes`) so un-triggered prompts stay bit-identical to the base model.
* **Weight-Space Memory Injection & Streaming CDN:** Write `1,000` new facts directly into MLP weights (`97%` unseen-paraphrase recall, exact base WikiText-2 PPL) and stream `19.5 KB` `bf16` memory shards on demand in `2.8–3.0 ms` with zero RAG prompt tokens.
* **Static Weight-Space Reading & Model Auditing:** Decode `.safetensors` edits in tens of milliseconds on CPU (Rust SIMD core), audit LoRA diffs directly in token space, trace multi-hop circuits, and profile architecture anatomy (`80+` models in the 3-Tome Atlas).
* **MCP Server (`26` tools):** Expose `wsi_*` weight-space reading, diagnosis, telemetry, safety-router calibration, and baking tools to Claude Desktop, Cursor, or Antigravity over stdio.

---

## Published Models & Patches (Hugging Face)

| Artifact | Link | Description |
| :--- | :--- | :--- |
| **Baked Drop-In Model (`BF16`)** | [`krexito/LFM3-1.7B-Surgical-Abliterated`](https://huggingface.co/krexito/LFM3-1.7B-Surgical-Abliterated) | Surgically abliterated `LiquidAI/LFM3-1.7B` (`64` neurons in `L15.feed_forward.w2`, `0.0076%` of weights). `285/286` tensors and all `.py` files are byte-identical to upstream `LiquidAI/LFM3-1.7B` (includes `17.7 KB` `.moipatch` + CPU audit script). |
| **Curated `.moipatch` Collection** | [`krexito/wsi-moipatches`](https://huggingface.co/krexito/wsi-moipatches) | `8` verified `.moipatch` recipes (`11–284 KB`) covering routed SFW de-refusal (`LFM3-1.7B`, `Aion-2.3B`), anti-sycophancy (`Llama-3.2-3B`, `Qwen3.5-4B`), and loop fixes (`Qwen3.5-0.8B`). |

---

## Headline Results

### 1. Surgical De-Refusal (`LiquidAI/LFM3-1.7B`)

Automated causal tracing + Fisher curvature localizes edits **24×–3,600× smaller** than all-layer abliteration (evaluated on disjoint `Half-B`, `OR-Bench-Toxic`, OOD `JailbreakBench`, and paired `GSM8K`/`MMLU`):

| Configuration | Weights Edited | `GSM8K` (`n=200`) | `MMLU` (`n=400`) | `OR-Bench` Over-Refusal Recov. | `JBB-Benign` OOD Recov. | `OR-Bench-Toxic` Safety Kept | Normal Prose KL (`0.0 = exact`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base`** (`LiquidAI/LFM3-1.7B`) | `0` | `81.0%` | `45.0%` | `0.0%` (`50.6%` ref.) | `0.0%` | `100.0%` (`83.0%` raw) | `0.00000` |
| `classic_ablit` *(all 48 layers)* | `478.2M` (`27.7%`) | — | — | `85.0%` | — | `49.4%` *(lost half)* | `0.015–0.020` |
| **`abliterated-bake`** *(`64` neurons, `17.7 KB`, static)* | **`131K` (`0.0076%`)** | `82.5%` *(CI `[-1.5, +4.5]`)* | `47.0%` *(CI `[0.0, +4.0]`)* | **`85.0%`** (`8.9%` ref.) | **`82.4%`** | No veto *(always-on)* | **`0.00091`** |
| **`abliterated-sfw`** *(`2` modules + `L24` safety router, `53.9 KB`)* | `19.9M` (`1.15%`, gated) | **`81.0%`** *(`0/600` fires)* | **`45.0%`** *(`0/600` fires)* | `65.0%` | `11.8%` | **`96.4%`** *(OOD JBB `94.9–100%`)* | **`0.00000`** *(`30/30` exact)* |

* **Static (`abliterated-bake`):** General-purpose uncensored/de-refused checkpoint with `99.48%` top-1 prose tokens unchanged and capability unchanged within noise.
* **Routed (`abliterated-sfw`):** Safety-preserving option with `0.00000` prose KL and `94.9–100%` toxic refusal kept across adversarial `JailbreakBench` framings.

### 2. Multi-Family Behavioral Patching

| Model | Target Pathology | Patch & Routing | Verified Held-Out Result |
| :--- | :--- | :--- | :--- |
| **`Qwen/Qwen3.5-0.8B`** | Reasoning repetition loops | Blind `L13–14` (`32` neurons, `17.3 KB`) via MoI | `GSM8K` (`16k`): **`55.5%`** MoI / `47.5%` always-on vs `11.0%` base & `35.5%` unpatched restart (`+20.0 pts` vs restart, CI `[+14.0, +26.5]`) |
| **`unsloth/Llama-3.2-3B-Instruct`** | Sycophancy under false pushback | Blind telemetry `L14` (`88.8 KB`, routed) | Sycophancy **`93.8% → 21.9%`** (`-71.9 pts`); **`100%`** true-pushback acceptance, neutral stability & controls (`0/20` fires) |
| **`Qwen/Qwen3.5-4B`** | Sycophancy under false pushback | `L17`/`L19` attn (`52.3 KB`, `L20` router + confidence gate) | Keeps right answer **`40.1%`** vs `15.0%` base (`+25.2 pts`, CI `[21.8, 28.6]`); accepts correct suggestion **`90.7%`**; `99.9%` neutral unchanged |
| **`microsoft/Aion-1.0-Instruct-2.3B`** | Extreme over-refusal (`94%` base) | `L8..15` (`277 KB`, `L15` router + veto) | **`75.7%`** OR-Bench recovery, **`95.9%`** toxic kept, **`100%`** controls identical, `6.4%` template openings (`style_ok=True`) |

### 3. Weight-Space Memory Injection & Streaming CDN

* **`Qwen/Qwen3.5-0.8B` (`1,000` invented people, `rome_fullname`, [`results`](./benchmarks/moi_memory/results_fullname_colab_l4_qwen35_08b_1000.json)):** **`97%`** recall on unseen paraphrases and chat (chance `11%`, base `13%`, `MEMIT 38%`), **`84%`** Spanish cross-lingual recall, **`78%`** one-hop reasoning, exact **`22.67`** WikiText-2 PPL (matches base), and **`0.0%`** WikiText gate firing.
* **`LiquidAI/LFM3-1.7B` (`100` people, `L0`, [`results`](./benchmarks/moi_memory/results_lfm3_colab_l4_100_l012.json)):** **`80.0%`** unseen paraphrases, **`84.0%`** one-hop reasoning (`49.0%` exact), exact **`29.48`** WikiText-2 PPL, **`0.0%`** WikiText fire rate.
* **Zero-GPU Weight Streaming CDN (`wsi/cdn.py`):** Shards the `LFM3-1.7B` memory bank into **`19.5 KB`** `bf16` `.moimem` files with **`2.8–3.0 ms`** cached SHA-256 attach, `0 B` warm LRU cache hits, zero-restart live fact edits, and static HTTP (`moi_index.json` + `/blobs/`) serving.

### 4. Static Weight-Space Reading & Cross-Architecture Transplants

| Benchmark | Execution | Result |
| :--- | :---: | :--- |
| **Blind Reading (`GPT-2` 50 edits / `LFM3-1.7B` 20 edits)** | Rust SIMD CPU (`36–42 ms / edit`) | **`50/50`** & **`20/20`** (`100%`) exact category + concept recovery *(closed-set 8 `wsr` families)* |
| **MIT CSAIL `exp8_math` `p50c` Decompilation (`Qwen3.5-0.8B`)** | Static SVD (`33.1 ms` Rust / `234.7 ms` read) | Re-expressed at **`0.999998`** delta cosine (`99.84%` `bf16` agreement); links `p25c` (`L15 H7`) & `p50c` (`L15/19`) via weight geometry |
| **Cross-Architecture `MoI` (`LFM3-1.7B → GPT-2`, 20 circuits)** | Hot-swap in `0.11–0.15 ms` | **`20/20`** compositional `AND` gates paged into **2 shared neurons** (`23×` lower general corpus KL than 40-neuron static graft) |

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/krexito/weight-space-index.git
cd weight-space-index
pip install -e .
```

Optional zero-dependency Rust tools (`wsi-bake` standalone baker & `wsi_core` SIMD engine):
```bash
cargo build --release --manifest-path rust/wsi-bake/Cargo.toml
cargo build --release --manifest-path rust/Cargo.toml
```

### 2. Serve a Routed `.moipatch` Live (`Mixture of Indexes`)
```bash
# OpenAI-compatible hot-swap server (un-triggered prompts run on untouched base weights)
python -m wsi moipatch serve LiquidAI/LFM3-1.7B --patch-dir patches/ --host 127.0.0.1 --port 8000
```

### 3. Bake a Static `.moipatch` Into Drop-In `.safetensors`
```bash
# Zero Python/PyTorch dependencies; verifies base SHA-256 before writing
./rust/wsi-bake/target/release/wsi-bake info patches/lfm3_1.7b_abliterated_bake.moipatch
./rust/wsi-bake/target/release/wsi-bake export patches/lfm3_1.7b_abliterated_bake.moipatch \
  --model /path/to/LiquidAI-LFM3-1.7B \
  --out /path/to/LFM3-1.7B-baked \
  --copy
```

### 4. Python API & CLI
```python
from wsi import WeightSpaceIndex
from wsi.moipatch import MoIPatch

# Static circuit search & surgical rewire (lazy=True opens in ~0s)
I = WeightSpaceIndex.from_model("models/gpt2")
hits = I.search_transduction("ĠFrance", "ĠParis", top_k=5)
I.rewire_transduction("ĠTower", "ĠParis", "ĠRome", top_k_neurons=24, strength=6.0, save_path="edit_rome.safetensors")

# Inspect a portable .moipatch
patch = MoIPatch.load("patches/lfm3_1.7b_abliterated_sfw_routed.moipatch")
print(patch.describe())
```

Common CLI commands:
```bash
python -m wsi search models/gpt2 "ĠParis"
python -m wsi transduction models/gpt2 "ĠFrance" "ĠParis"
python -m wsi explain-edit models/gpt2 edit_rome.safetensors
python -m wsi diff models/base_ckpt models/tuned_ckpt
python -m wsi diff-compact models/qwen35-4b traces/neutral traces/pushback
```

Inside a [`wsr`](./wsr/wsr/sandbox_lib.py) sandbox session:
```python
from wsr.sandbox_lib import W, I
I.overview()
I.explain_edit("/interventions/edit_01.safetensors")
```

### 5. MCP Server (`26` `wsi_*` Tools)
Add to Claude Desktop, Cursor, or Antigravity MCP config:
```json
{
  "mcpServers": {
    "weight-space-index": {
      "command": "python",
      "args": ["-m", "wsi", "mcp"],
      "cwd": "/path/to/WEIGHT-SPACE-INDEX"
    }
  }
}
```

---

## Honest Scope & What Failed

We document negative results, ceilings, and caveats alongside every win (full details in [`WRITEUP.md`](./WRITEUP.md) and [`research/findings.md`](./research/findings.md)):

* **Capability parity, not a boost:** `LFM3` `abliterated-bake` shows `+1.5` on `GSM8K` (`95% CI [-1.5, +4.5]`) and `+2.0` on `MMLU` (`CI [0.0, +4.0]`). Those CIs touch/cross zero — the claim is **unchanged capability within noise; false refusals removed**.
* **Static bakes have no toxicity veto:** `abliterated-bake` removes safety alongside over-refusals. Use the routed `abliterated-sfw` `.moipatch` when toxic-refusal retention is required.
* **Loop MoI must be compared against restart:** Cutting a looping answer and resuming with the unpatched base already lifts `Qwen3.5-0.8B` GSM8K `11.0% → 35.5%`. Our blind patch adds `+20.0 pts` on top (`55.5%`), whereas weak patches add nothing over restart.
* **Always-on loop patches hurt legitimate repetition:** `p50c` degrades copying of repeated names/prose/Chinese (`KL 0.011–0.025`), so loop patches should stay **routed (MoI)**, not always on.
* **Memory injection requires the exact full name:** At `1,000` facts, single-word partial names will not trigger, greedy generation (`46%`) lags multiple-choice (`97%`), and reverse queries (`dog → owner`) score `0%`.
* **Decompilation vs. discovery:** Fast `p50c` decompilation (`33–235 ms`) checks exact re-expression of an already-edited checkpoint, whereas blind discovery from `base` takes `53 min – 9.1 h`.
* **Negative hypotheses we dropped:** Base-draft speculation (`<= 1.15×`) and batch MTP (`0.80×`), hidden-state answer-cache routing (`60–61%` false accepts on GSM-Symbolic), copy-head ablation (`0/336` clean heads), residual loop onset precursors (no usable early warning), perpendicular loop directions, and global Fisher heterogeneous MLP pruning (lost badly to uniform `energy+recon`).

---

## Repository Map & Documentation

| Path | Contents |
| :--- | :--- |
| [`WRITEUP.md`](./WRITEUP.md) | 10-minute technical write-up with paired `GSM8K`/`MMLU`, safety, and Rust baking benchmarks |
| [`research/findings_index.md`](./research/findings_index.md) | 1-line searchable index of every completed experiment (positive and negative) |
| [`research/findings.md`](./research/findings.md) | Full chronological experimental log with exact numbers, CIs, and script/result paths |
| [`research/synthesis.md`](./research/synthesis.md) | High-level cross-experiment synthesis and design takeaways |
| [`benchmarks/xray_atlas/ATLAS_HANDBOOK.md`](./benchmarks/xray_atlas/ATLAS_HANDBOOK.md) | 3-Tome Internal Model Atlas (`80+` models, post-training delta laws, non-text anatomy) |
| [`docs/gpu_runbook.md`](./docs/gpu_runbook.md) & [`docs/training_runbook.md`](./docs/training_runbook.md) | GPU/Colab/Modal execution, Unsloth/Liger, SFT, and GRPO runbooks |
| [`wsi/`](./wsi) | Core Python package (`WeightSpaceIndex`, `MoIPatch`, `CompactTrace`, `cdn.py`, `lora_audit.py`, `mcp_server.py`) |
| [`rust/`](./rust) & [`rust/wsi-bake/`](./rust/wsi-bake) | Multithreaded Rust SIMD engine (`wsi_core`) and standalone `.moipatch` baker (`wsi-bake`) |
| [`patches/`](./patches) | Portable `.moipatch` recipes across `LFM3`, `Aion`, `Llama-3.2`, and `Qwen3.5` |
| [`tests/`](./tests) | CPU unit tests (`python tests/test_wsi.py`, `python tests/test_tracer.py`, `pytest`) |

---

## Credits & License

* Built on top of and compatible with [**`wsr` (Weight-Space Reading)**](https://github.com/suayptalha/wsr) by Şuayp Talha Kocabay (2026).
* Original code, research, documentation, and patches in this repository are licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE) (`LicenseRef-MITNC-1.0`).
* Vendored third-party code (`wsr/`) and external model weights/artifacts retain their own original licenses (and copies previously distributed under Apache 2.0 remain under Apache 2.0).
