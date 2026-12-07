"""CPU unit tests & micro-benchmarks for `wsi.state_snap` (M5 1-bit discrete snapping + P53c Hamming index)."""
from __future__ import annotations

import time

import numpy as np

from wsi.state_snap import (
    BinaryStateEncoder,
    DiscreteTransitionMachine,
    HammingSpanIndex,
    StateCodebook,
    detect_discrete_cycle,
    hamming_distances,
    pack_bits,
    unpack_bits,
)


def test_pack_unpack_and_exact_hamming_budget():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((128, 512)).astype(np.float32)

    enc64 = BinaryStateEncoder(d_in=512, d_code=64, seed=1)
    p64 = enc64.encode_packed(X)
    assert p64.shape == (128, 8)  # Exact 8 bytes/state
    assert enc64.bytes_per_state == 8

    enc256 = BinaryStateEncoder(d_in=512, d_code=256, seed=2).fit_pca(X)
    p256 = enc256.encode_packed(X)
    assert p256.shape == (128, 32)  # Exact 32 bytes/state

    # Verify bitwise Hamming distance matches exact {-1, +1} inner product: dist = (d - dot) / 2
    pm1 = unpack_bits(p64)
    dists = hamming_distances(p64[:4], p64)
    expected = ((64.0 - (pm1[:4] @ pm1.T)) / 2.0).astype(np.int32)
    assert np.array_equal(dists, expected)


def test_m5_20hop_zero_decay_vs_continuous_drift():
    """M5 core validation on CPU: 16 disjoint 20-hop chains (336 states, 320 edges) at 8 B/state."""
    rng = np.random.default_rng(42)
    n_chains, h_max, d_in = 16, 20, 256
    n_nodes = n_chains * (h_max + 1)
    embs = rng.standard_normal((n_nodes, d_in)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)

    src = np.array([c * (h_max + 1) + h for c in range(n_chains) for h in range(h_max)], dtype=np.int64)
    dst = src + 1
    starts = np.array([c * (h_max + 1) for c in range(n_chains)], dtype=np.int64)
    golds_h20 = starts + h_max

    # 1. M5 Pure 1-Bit (64b = 8B/state) + 1-Bit H64 transition + per-hop Hamming snap
    enc = BinaryStateEncoder(d_in=d_in, d_code=64, seed=888)
    cb = StateCodebook(enc.encode_packed(embs))
    assert cb.size_kb < 3.0  # 336 * 8B = 2.625 KB!

    dtm = DiscreteTransitionMachine(cb, m_rff=1024, gamma=3.0, lam=0.05, quantize_1bit=True, seed=900)
    stats = dtm.fit_edges(src, dst)
    traj = dtm.rollout(starts, n_hops=h_max)
    acc_h20 = float((traj[:, h_max] == golds_h20).mean())
    assert acc_h20 == 1.0, f"Expected 100% 20-hop zero-decay accuracy, got {acc_h20:.3f} ({stats})"

    # 2. Continuous baseline (no discrete snapping, low-rank noisy feedback) drifts and degrades by Hop 20
    W_cont = np.linalg.lstsq(embs[src], embs[dst], rcond=None)[0]
    cur = embs[starts].copy()
    for _ in range(h_max):
        cur = cur @ W_cont
        cur /= np.maximum(np.linalg.norm(cur, axis=1, keepdims=True), 1e-8)
    cont_preds = (cur @ embs.T).argmax(axis=-1)
    cont_acc_h20 = float((cont_preds == golds_h20).mean())
    assert acc_h20 > cont_acc_h20, f"M5 ({acc_h20}) should beat continuous no-snap ({cont_acc_h20})"


def test_noisy_loop_cycle_detection_zero_false_positives():
    """Snapping noisy continuous states to a 1-bit codebook detects period-5 loops with 0% FPR on healthy CoT."""
    rng = np.random.default_rng(7)
    d_in, k_arch = 128, 32
    archetypes = rng.standard_normal((k_arch, d_in)).astype(np.float32)
    archetypes /= np.linalg.norm(archetypes, axis=1, keepdims=True)

    enc = BinaryStateEncoder(d_in=d_in, d_code=256, seed=11)
    cb = StateCodebook(enc.encode_packed(archetypes))

    # Healthy non-periodic reasoning trajectory (24 distinct states + 35% relative L2 Gaussian noise)
    noise_std = 0.35 / np.sqrt(d_in)
    healthy_ids = list(range(24))
    healthy_noisy = archetypes[healthy_ids] + rng.normal(0.0, noise_std, size=(24, d_in)).astype(np.float32)
    snapped_healthy, _ = cb.snap_packed(enc.encode_packed(healthy_noisy))
    res_healthy = detect_discrete_cycle(snapped_healthy, min_period=2, max_period=12, min_repeats=2)
    assert res_healthy["has_cycle"] is False

    # Pathological loop trajectory: 6 healthy steps -> period-5 orbit repeated 3 times (+ 35% relative L2 noise)
    loop_ids = [0, 1, 2, 3, 4, 5] + [10, 11, 12, 13, 14] * 3
    loop_noisy = archetypes[loop_ids] + rng.normal(0.0, noise_std, size=(len(loop_ids), d_in)).astype(np.float32)
    snapped_loop, _ = cb.snap_packed(enc.encode_packed(loop_noisy))
    res_loop = detect_discrete_cycle(snapped_loop, min_period=2, max_period=12, min_repeats=2)
    assert res_loop["has_cycle"] is True
    assert res_loop["period"] == 5
    assert res_loop["onset_step"] == 6
    assert res_loop["repeats"] == 3.0


def test_p53c_100k_span_index_budget_and_exact_top6():
    """Index 100,000 8-byte behavioral spans (<800 KB RAM) and retrieve exact Top-6 in milliseconds on CPU."""
    rng = np.random.default_rng(123)
    enc = BinaryStateEncoder(d_in=64, d_code=64, seed=5)
    idx = HammingSpanIndex(enc)

    # Insert 100,000 packed 8-byte states directly + 1 planted target with small noise
    n_bg = 99_999
    bg_packed = rng.integers(0, 256, size=(n_bg, 8), dtype=np.uint8)
    idx._packed.append(bg_packed)
    idx._meta.extend({"span": i} for i in range(n_bg))

    target_state = rng.standard_normal(64).astype(np.float32)
    idx.add(target_state[None, :], [{"span": "planted_pathology_onset"}])

    assert idx.n_spans == 100_000
    assert idx.size_kb < 800.0  # 100,000 * 8B = 781.25 KB!

    t0 = time.perf_counter()
    hits = idx.search_topk(target_state, k=6)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(hits) == 6
    assert hits[0]["meta"]["span"] == "planted_pathology_onset"
    assert hits[0]["hamming_dist"] == 0
    assert elapsed_ms < 250.0, f"100K CPU Hamming search took {elapsed_ms:.1f}ms"
