"""`wsi.state_snap`: M5 1-bit Discrete Snapping & P53c Hamming Trajectory Index for WSI / Observatory.

Applies three 1-bit primitives validated in HydraStream (`M5`, `M2b`, `P53c`) to WEIGHT-SPACE-INDEX:
  1. **8–32 B/state 1-bit encoding (`BinaryStateEncoder`)**: projects continuous hidden states or
     Observatory anatomy vectors to `64`-bit (`8 B`) or `256`-bit (`32 B`) binary codes (random or PCA-aligned).
  2. **1-bit Hopfield / Hamming discrete snapping (`StateCodebook` + `DiscreteTransitionMachine`)**:
     snaps predicted states back to discrete codebook attractors at every step, enabling 20-hop
     zero-decay trajectory rollouts and noise-immune periodic loop/cycle detection.
  3. **P53c-style 1-bit span index (`HammingSpanIndex`)**: stores `100K+` behavioral windows in `<1 MB`
     with millisecond CPU Hamming Top-K retrieval, leaving exact fp32 activations to `wsi.token_trace`
     GPU recompute on only the Top-K retrieved spans.

Important WSI boundary (from `research/findings.md`):
  - Use 1-bit + discrete snapping ONLY for indexing, routing, cycle detection, and discrete state transitions.
  - Keep `TokenTrace` (`token_ids -> fp32 recompute`) for exact causal gradients, SVD, and logit lens.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

# Precomputed popcount lookup table for uint8 bytes (0..255)
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def pack_bits(codes_pm1: np.ndarray) -> np.ndarray:
    """Pack `{-1, +1}` array `[..., d_code]` (`d_code % 8 == 0`) into `uint8 [..., d_code // 8]`."""
    arr = np.asarray(codes_pm1)
    if arr.shape[-1] % 8 != 0:
        raise ValueError(f"d_code must be a multiple of 8, got {arr.shape[-1]}")
    bits = (arr >= 0).astype(np.uint8)
    return np.packbits(bits, axis=-1)


def unpack_bits(packed: np.ndarray) -> np.ndarray:
    """Unpack `uint8 [..., d_code // 8]` back to `float32 {-1.0, +1.0}` `[..., d_code]`."""
    bits = np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1)
    return np.where(bits > 0, 1.0, -1.0).astype(np.float32)


def hamming_distances(query_packed: np.ndarray, db_packed: np.ndarray) -> np.ndarray:
    """Exact bitwise Hamming distance between `query_packed [B, n_bytes]` (or `[n_bytes]`) and `db_packed [N, n_bytes]`.

    Returns `int32 [B, N]` (or `[N]` if 1D query).
    """
    q = np.asarray(query_packed, dtype=np.uint8)
    db = np.asarray(db_packed, dtype=np.uint8)
    squeeze = q.ndim == 1
    if squeeze:
        q = q[None, :]
    # XOR -> popcount LUT -> sum over bytes
    xor = np.bitwise_xor(q[:, None, :], db[None, :, :])  # [B, N, n_bytes]
    dist = _POPCOUNT_LUT[xor].sum(axis=-1, dtype=np.int32)  # [B, N]
    return dist[0] if squeeze else dist


def _hadamard_matrix(n: int) -> np.ndarray:
    h = np.ones((1, 1), dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


def quant_dequant_1bit_h64(W: np.ndarray, group_size: int = 128) -> tuple[np.ndarray, float]:
    """M5 1-bit Hadamard-64 group quantization for transition matrices `W [M, d_code]` (`M % 64 == 0`)."""
    Wf = np.asarray(W, dtype=np.float32)
    M, r = Wf.shape
    if M % 64 != 0:
        raise ValueError(f"M must be divisible by 64, got {M}")
    H64 = _hadamard_matrix(64)
    Xr = np.einsum("ij,bjk->bik", H64, Wf.reshape(M // 64, 64, r)).reshape(M, r)
    flat = Xr.reshape(-1, group_size)
    scale = np.maximum(np.abs(flat).mean(axis=-1, keepdims=True), 1e-8).astype(np.float16).astype(np.float32)
    sgn = np.where(flat >= 0, 1.0, -1.0).astype(np.float32)
    deq_r = (sgn * scale).reshape(M, r)
    deq = np.einsum("ij,bjk->bik", H64, deq_r.reshape(M // 64, 64, r)).reshape(M, r)
    kb = (Wf.size * 1.0 + flat.shape[0] * 16.0) / 8.0 / 1024.0
    return deq, round(float(kb), 2)


class BinaryStateEncoder:
    """Project continuous states `[N, D]` to `d_code`-bit `{-1, +1}` codes (`d_code // 8` bytes/state)."""

    def __init__(self, d_in: int, d_code: int = 64, *, seed: int = 888) -> None:
        if d_code % 8 != 0 or d_code <= 0:
            raise ValueError(f"d_code must be a positive multiple of 8, got {d_code}")
        self.d_in = int(d_in)
        self.d_code = int(d_code)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.mean: np.ndarray = np.zeros(self.d_in, dtype=np.float32)
        self.proj: np.ndarray = (rng.standard_normal((self.d_in, self.d_code)) / math.sqrt(max(self.d_in, 1))).astype(
            np.float32
        )

    @property
    def bytes_per_state(self) -> int:
        return self.d_code // 8

    def fit_pca(self, X: np.ndarray) -> BinaryStateEncoder:
        """M2b-style PCA alignment: orient the 1-bit hyperplanes along top variance + random rotation."""
        Xf = np.asarray(X, dtype=np.float32)
        if Xf.ndim != 2 or Xf.shape[1] != self.d_in:
            raise ValueError(f"Expected [N, {self.d_in}], got {Xf.shape}")
        self.mean = Xf.mean(axis=0).astype(np.float32)
        Xc = Xf - self.mean
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        k = min(self.d_code, vt.shape[0])
        basis = vt[:k].T  # [D, k]
        # Random orthogonal mixing spreads energy evenly across all d_code bits (prevents bit imbalance)
        rng = np.random.default_rng(self.seed)
        if k >= self.d_code:
            q, _ = np.linalg.qr(rng.standard_normal((k, self.d_code)))
            mix = q[:, : self.d_code]
        else:
            q, _ = np.linalg.qr(rng.standard_normal((self.d_code, k)))
            mix = q.T  # [k, d_code] with orthonormal rows
        self.proj = (basis @ mix).astype(np.float32)
        return self

    def encode_pm1(self, X: np.ndarray, *, unit_norm: bool = False) -> np.ndarray:
        Xf = np.asarray(X, dtype=np.float32)
        squeeze = Xf.ndim == 1
        if squeeze:
            Xf = Xf[None, :]
        z = (Xf - self.mean) @ self.proj
        c = np.where(z >= 0.0, 1.0, -1.0).astype(np.float32)
        if unit_norm:
            c = c / math.sqrt(self.d_code)
        return c[0] if squeeze else c

    def encode_packed(self, X: np.ndarray) -> np.ndarray:
        return pack_bits(self.encode_pm1(X, unit_norm=False))


@dataclass
class StateCodebook:
    """Discrete 1-bit attractor bank for Hopfield / Hamming snapping (`M5`)."""

    codes_packed: np.ndarray  # [K, n_bytes] uint8
    labels: list[str] = field(default_factory=list)
    _codes_pm1_unit: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.codes_packed = np.asarray(self.codes_packed, dtype=np.uint8)
        if self.codes_packed.ndim != 2:
            raise ValueError(f"Expected 2D packed codebook [K, n_bytes], got {self.codes_packed.shape}")
        k = self.codes_packed.shape[0]
        if not self.labels:
            self.labels = [f"S{i}" for i in range(k)]
        pm1 = unpack_bits(self.codes_packed)
        self._codes_pm1_unit = pm1 / math.sqrt(pm1.shape[1])

    @property
    def n_states(self) -> int:
        return int(self.codes_packed.shape[0])

    @property
    def d_code(self) -> int:
        return int(self.codes_packed.shape[1] * 8)

    @property
    def size_kb(self) -> float:
        return round(float(self.codes_packed.nbytes) / 1024.0, 3)

    def snap_packed(self, query_packed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Snap packed 1-bit queries `[B, n_bytes]` to nearest codebook attractors.

        Returns `(nn_idx [B], hamming_dist [B])`.
        """
        q = np.asarray(query_packed, dtype=np.uint8)
        squeeze = q.ndim == 1
        if squeeze:
            q = q[None, :]
        dists = hamming_distances(q, self.codes_packed)  # [B, K]
        nn = dists.argmin(axis=-1).astype(np.int64)
        best_d = dists[np.arange(q.shape[0]), nn]
        return (int(nn[0]), int(best_d[0])) if squeeze else (nn, best_d)

    def snap_pm1(self, pred_pm1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fast matmul Hamming snap for float `{-1, +1}` predictions `[B, d_code]`."""
        p = np.asarray(pred_pm1, dtype=np.float32)
        sgn = np.where(p >= 0.0, 1.0, -1.0).astype(np.float32)
        scores = sgn @ self._codes_pm1_unit.T  # [B, K]
        nn = scores.argmax(axis=-1).astype(np.int64)
        return nn, self._codes_pm1_unit[nn]


class DiscreteTransitionMachine:
    """M5 1-bit RFF + 1-bit H64 transition operator with per-hop Hopfield discrete snapping."""

    def __init__(
        self,
        codebook: StateCodebook,
        *,
        m_rff: int = 1024,
        gamma: float = 3.0,
        lam: float = 0.05,
        quantize_1bit: bool = True,
        seed: int = 900,
    ) -> None:
        self.codebook = codebook
        self.d_code = codebook.d_code
        self.m_rff = int(m_rff)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.quantize_1bit = bool(quantize_1bit)
        rng = np.random.default_rng(seed)
        self.W_rff = (rng.standard_normal((self.d_code, self.m_rff)) * math.sqrt(2.0 * self.gamma)).astype(np.float32)
        self.b_rff = (rng.uniform(0.0, 2.0 * math.pi, size=(self.m_rff,))).astype(np.float32)
        self.scale_rff = math.sqrt(2.0 / self.m_rff)
        self.W: np.ndarray | None = None
        self.w_kb: float = 0.0

    def _encode_rff(self, c_unit: np.ndarray) -> np.ndarray:
        return (np.cos(c_unit @ self.W_rff + self.b_rff) * self.scale_rff).astype(np.float32)

    def fit_edges(self, src_idx: Sequence[int] | np.ndarray, dst_idx: Sequence[int] | np.ndarray) -> dict[str, Any]:
        src = np.asarray(src_idx, dtype=np.int64)
        dst = np.asarray(dst_idx, dtype=np.int64)
        C = self.codebook._codes_pm1_unit  # [K, d_code]
        Phi = self._encode_rff(C[src])     # [E, M]
        Y = C[dst]                         # [E, d_code]
        A = Phi.T @ Phi + self.lam * np.eye(self.m_rff, dtype=np.float32)
        W_fp32 = np.linalg.solve(A, Phi.T @ Y).astype(np.float32)
        if self.quantize_1bit and self.m_rff % 64 == 0:
            self.W, self.w_kb = quant_dequant_1bit_h64(W_fp32, group_size=128)
        else:
            self.W = W_fp32
            self.w_kb = round(float(W_fp32.nbytes) / 1024.0, 2)
        return {"n_edges": int(len(src)), "w_kb": self.w_kb, "codebook_kb": self.codebook.size_kb}

    def rollout(self, start_idx: Sequence[int] | np.ndarray, n_hops: int) -> np.ndarray:
        """Roll out `n_hops` steps with 1-bit Hamming discrete snap at every hop. Returns `[B, n_hops + 1]` state IDs."""
        if self.W is None:
            raise RuntimeError("Call fit_edges() before rollout()")
        s0 = np.asarray(start_idx, dtype=np.int64)
        B = s0.shape[0]
        traj = np.empty((B, n_hops + 1), dtype=np.int64)
        traj[:, 0] = s0
        cur = self.codebook._codes_pm1_unit[s0]
        for h in range(1, n_hops + 1):
            pred = self._encode_rff(cur) @ self.W
            nn, cur = self.codebook.snap_pm1(pred)
            traj[:, h] = nn
        return traj


def detect_discrete_cycle(
    state_ids: Sequence[int] | np.ndarray,
    *,
    min_period: int = 2,
    max_period: int = 24,
    min_repeats: int = 2,
) -> dict[str, Any]:
    """Detect closed periodic orbits `s[t] == s[t - p]` in a 1-bit snapped trajectory.

    Requires at least `min_repeats` full back-to-back period repetitions at the tail (or anywhere in sequence)
    so one-off repeats or brief lists do not trigger false alarms.
    """
    seq = [int(x) for x in state_ids]
    n = len(seq)
    for p in range(min_period, min(max_period, n // max(min_repeats, 1)) + 1):
        need = p * min_repeats
        if n < need:
            continue
        # Scan for earliest onset where a period-p cycle holds for `need` consecutive states
        for start in range(0, n - need + 1):
            block = seq[start : start + need]
            pattern = block[:p]
            if all(block[i] == pattern[i % p] for i in range(need)):
                # Measure full run length of this cycle
                end = start + need
                while end < n and seq[end] == pattern[(end - start) % p]:
                    end += 1
                return {
                    "has_cycle": True,
                    "period": p,
                    "onset_step": start,
                    "cycle_len": end - start,
                    "repeats": round((end - start) / p, 2),
                    "pattern": pattern,
                }
    return {"has_cycle": False, "period": None, "onset_step": None, "cycle_len": 0, "repeats": 0.0, "pattern": []}


class HammingSpanIndex:
    """P53c-style ultra-compact 1-bit index over token/behavior windows (`8–32 B/span`, CPU Hamming Top-K)."""

    def __init__(self, encoder: BinaryStateEncoder) -> None:
        self.encoder = encoder
        self._packed: list[np.ndarray] = []
        self._meta: list[dict[str, Any]] = []
        self._flat_cache: np.ndarray | None = None

    def add(self, states: np.ndarray, metas: Sequence[dict[str, Any]] | None = None) -> None:
        packed = self.encoder.encode_packed(states)
        if packed.ndim == 1:
            packed = packed[None, :]
        self._packed.append(packed)
        if metas is not None:
            self._meta.extend(dict(m) for m in metas)
        else:
            base = len(self._meta)
            self._meta.extend({"id": base + i} for i in range(packed.shape[0]))
        self._flat_cache = None

    def _db(self) -> np.ndarray:
        if self._flat_cache is None:
            self._flat_cache = np.concatenate(self._packed, axis=0) if self._packed else np.zeros((0, self.encoder.bytes_per_state), dtype=np.uint8)
        return self._flat_cache

    @property
    def n_spans(self) -> int:
        return int(self._db().shape[0])

    @property
    def size_kb(self) -> float:
        return round(float(self._db().nbytes) / 1024.0, 2)

    def search_topk(self, query_state: np.ndarray, k: int = 6) -> list[dict[str, Any]]:
        db = self._db()
        if db.shape[0] == 0:
            return []
        q_packed = self.encoder.encode_packed(query_state)
        if q_packed.ndim == 2:
            q_packed = q_packed[0]
        dists = hamming_distances(q_packed, db)  # [N]
        k_eff = min(int(k), db.shape[0])
        top_idx = np.argpartition(dists, k_eff - 1)[:k_eff]
        top_idx = top_idx[np.argsort(dists[top_idx])]
        d_bits = float(self.encoder.d_code)
        return [
            {
                "index": int(i),
                "hamming_dist": int(dists[i]),
                "similarity": round(1.0 - 2.0 * int(dists[i]) / d_bits, 4),
                "meta": self._meta[int(i)],
            }
            for i in top_idx
        ]
