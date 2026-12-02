"""3-Stream HydraStream-2D Library Bus (`h` + `z_base` + `z_lib`).

Extends the 2-stream HydraStream-2D design (`core` in residual `h`, `side1+side2` in `z_base`)
with a third parallel, non-invalidating bus `z_lib` dedicated to a modular library of
swappable "book" cartridges (`LibraryCartridge`) selected by a scalable `CosineTopKRouter`.

Key invariants:
  1. **Zero-invalidation:** `z_base` and `z_lib` read `(h + z_base).detach()` / `norm(h)` and
     never mutate `h` or `h`'s KV cache.
  2. **Bit-exact fallback:** when `z_lib` is disabled, empty, or gated to zero (below
     `min_score`), outputs are bit-identical (`0.0` max diff) to the base 2-stream model.
  3. **Isolated book training:** training a new book freezes `h` and `z_base`; gradients flow
     strictly through the active book(s) in `z_lib`.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class KVCachedCausalSelfAttn(nn.Module):
    """Causal self-attention supporting full-sequence forward and KV-cached incremental decode."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)

        t_k = k.shape[2]
        if t == 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        elif kv_cache is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            past = t_k - t
            q_idx = torch.arange(past, t_k, device=x.device)[:, None]
            k_idx = torch.arange(t_k, device=x.device)[None, :]
            mask = k_idx <= q_idx
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        return self.out(y.transpose(1, 2).contiguous().view(b, t, c)), new_cache


class HydraStreamSwiGLU(nn.Module):
    """HydraStream-MLP: `core` (50%) writes to `h`; `side1` (25%) & `side2` (25%) write to `z_base`."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_core = d_ff // 2
        self.d_s1 = d_ff // 4
        self.d_s2 = d_ff - self.d_core - self.d_s1
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down_core = nn.Linear(self.d_core, d_model, bias=False)
        self.down_side = nn.Linear(self.d_s1 + self.d_s2, d_model, bias=False)
        nn.init.zeros_(self.down_side.weight)

    def forward_side_only(self, x_norm: torch.Tensor, width_pct: int = 100) -> torch.Tensor:
        d_side = self.d_s1 if width_pct == 75 else (self.d_s1 + self.d_s2)
        gs = F.linear(x_norm, self.gate.weight[self.d_core : self.d_core + d_side])
        us = F.linear(x_norm, self.up.weight[self.d_core : self.d_core + d_side])
        return F.linear(F.silu(gs) * us, self.down_side.weight[:, :d_side])

    def forward(self, x: torch.Tensor, width_pct: int = 100) -> tuple[torch.Tensor, torch.Tensor | None]:
        gc = F.linear(x, self.gate.weight[: self.d_core])
        uc = F.linear(x, self.up.weight[: self.d_core])
        dh = self.down_core(F.silu(gc) * uc)
        if width_pct == 50:
            return dh, None
        dz = self.forward_side_only(x.detach(), width_pct=width_pct)
        return dh, dz


class LibraryCartridge(nn.Module):
    """A single modular "book" cartridge for the `z_lib` bus.

    Reads detached `(h + z_base)` representations at `read_layers` (or all layers)
    and produces a bounded residual contribution `dz_book` of shape `[B, T, d_model]`.
    Zero-initialized at `down_projs` so adding an untrained book causes 0.0 drift.
    """

    def __init__(
        self,
        name: str,
        d_model: int,
        n_layers: int,
        d_ff: int = 64,
        *,
        d_key: int | None = None,
        read_layers: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.name = str(name)
        self.d_model = int(d_model)
        self.read_layers = list(range(n_layers)) if read_layers is None else [int(i) for i in read_layers]
        self.d_key = int(d_key or d_model)

        self.key = nn.Parameter(torch.randn(self.d_key) * (1.0 / math.sqrt(self.d_key)))
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in self.read_layers])
        self.gate_projs = nn.ModuleList([nn.Linear(d_model, d_ff, bias=False) for _ in self.read_layers])
        self.up_projs = nn.ModuleList([nn.Linear(d_model, d_ff, bias=False) for _ in self.read_layers])
        self.down_projs = nn.ModuleList([nn.Linear(d_ff, d_model, bias=False) for _ in self.read_layers])
        for gp, up, dp in zip(self.gate_projs, self.up_projs, self.down_projs):
            nn.init.normal_(gp.weight, std=0.02)
            nn.init.normal_(up.weight, std=0.02)
            nn.init.zeros_(dp.weight)

    def forward(self, layer_states: Sequence[torch.Tensor]) -> torch.Tensor:
        dz: torch.Tensor | None = None
        for li, norm, gp, up, dp in zip(
            self.read_layers, self.norms, self.gate_projs, self.up_projs, self.down_projs
        ):
            x = norm(layer_states[li].detach())
            out = dp(F.silu(gp(x)) * up(x))
            dz = out if dz is None else (dz + out)
        assert dz is not None
        return dz


class CosineTopKRouter(nn.Module):
    """Scalable cosine-similarity top-k router over a dynamic catalog of books."""

    def __init__(
        self,
        d_model: int,
        d_key: int | None = None,
        *,
        top_k: int = 2,
        temperature: float = 0.1,
        min_score: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_key = int(d_key or d_model)
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.min_score = float(min_score)
        self.query_proj = nn.Linear(d_model, self.d_key, bias=False)
        nn.init.eye_(self.query_proj.weight) if self.d_key == self.d_model else nn.init.normal_(
            self.query_proj.weight, std=0.02
        )

    def score_books(
        self, route_state: torch.Tensor, books: Sequence[LibraryCartridge]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(weights [B, N], raw_cosine_scores [B, N])` for `N` books."""
        if not books:
            b = route_state.shape[0]
            empty = torch.zeros(b, 0, device=route_state.device, dtype=route_state.dtype)
            return empty, empty

        # Pool over sequence if 3D [B, T, D] and compute cosine routing in FP32 for AMP safety
        q_in = route_state.mean(dim=1) if route_state.dim() == 3 else route_state
        q = F.normalize(self.query_proj(q_in.detach()).float(), dim=-1)  # [B, d_key]
        keys = F.normalize(torch.stack([bk.key.float() for bk in books], dim=0), dim=-1)  # [N, d_key]
        cos = q @ keys.t()  # [B, N]

        k = min(self.top_k, len(books))
        top_vals, top_idx = torch.topk(cos, k=k, dim=-1)
        gate_vals = F.softmax(top_vals / max(1e-4, self.temperature), dim=-1).to(cos.dtype)

        # Abstain cleanly when even the best book is below `min_score`
        active = (top_vals[:, :1] >= self.min_score).to(gate_vals.dtype)
        gate_vals = gate_vals * active

        weights = torch.zeros_like(cos)
        weights.scatter_(1, top_idx, gate_vals)
        return weights, cos


class HydraStreamLibraryBus(nn.Module):
    """3rd parallel bus `z_lib` orchestrating a library of `LibraryCartridge` modules."""

    def __init__(
        self,
        d_model: int,
        *,
        route_layer: int = -1,
        top_k: int = 2,
        temperature: float = 0.1,
        min_score: float = 0.0,
        z_cap: float = 4.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.route_layer = int(route_layer)
        self.z_cap = float(z_cap)
        self.router = CosineTopKRouter(
            d_model, d_model, top_k=top_k, temperature=temperature, min_score=min_score
        )
        self.books = nn.ModuleList()

    def add_book(self, book: LibraryCartridge) -> int:
        self.books.append(book)
        return len(self.books) - 1

    def book_names(self) -> list[str]:
        return [bk.name for bk in self.books]

    def forward(
        self,
        layer_states: Sequence[torch.Tensor],
        *,
        force_book: str | int | None = None,
        route_state_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, dict[str, torch.Tensor]]:
        if len(self.books) == 0:
            return None, {}

        b = layer_states[0].shape[0]
        dev = layer_states[0].device
        dt = layer_states[0].dtype

        if force_book is not None:
            idx = self.book_names().index(force_book) if isinstance(force_book, str) else int(force_book)
            weights = torch.zeros(b, len(self.books), device=dev, dtype=dt)
            weights[:, idx] = 1.0
            cos = weights
        else:
            r_state = route_state_override if route_state_override is not None else layer_states[self.route_layer]
            weights, cos = self.router.score_books(r_state, list(self.books))

        if float(weights.abs().max().item()) == 0.0:
            return None, {"weights": weights, "cos": cos}

        z_lib: torch.Tensor | None = None
        for bi, bk in enumerate(self.books):
            w_b = weights[:, bi]
            if float(w_b.abs().max().item()) == 0.0:
                continue
            dz_b = bk(layer_states) * w_b.view(b, 1, 1)
            z_lib = dz_b if z_lib is None else (z_lib + dz_b)

        if z_lib is not None and self.z_cap > 0:
            z_lib = self.z_cap * torch.tanh(z_lib / self.z_cap)
        return z_lib, {"weights": weights, "cos": cos}


class _BaseBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = KVCachedCausalSelfAttn(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = HydraStreamSwiGLU(d_model, d_ff)

    def forward(
        self,
        h: torch.Tensor,
        z_base: torch.Tensor | None,
        *,
        width_pct: int = 100,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_kv = self.attn(self.norm1(h), kv_cache=kv_cache)
        h = h + attn_out
        x_norm = self.norm2(h)
        dh, dz = self.mlp(x_norm, width_pct=width_pct)
        h = h + dh
        if dz is not None:
            z_base = dz if z_base is None else (z_base + dz)
        return h, z_base, new_kv


class HydraStream3StreamLM(nn.Module):
    """3-stream HydraStream-2D LM: `h` (50% core) + `z_base` (side1+side2) + `z_lib` (library)."""

    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        max_len: int = 128,
        max_loops: int = 2,
        lib_top_k: int = 2,
        lib_min_score: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.max_loops = max_loops
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.step_emb = nn.Parameter(torch.zeros(max_loops, d_model))
        self.layers = nn.ModuleList([_BaseBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.library = HydraStreamLibraryBus(
            d_model, route_layer=-1, top_k=lib_top_k, min_score=lib_min_score
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for blk in self.layers:
            nn.init.zeros_(blk.mlp.down_side.weight)
        nn.init.eye_(self.library.router.query_proj.weight)

    def freeze_base(self) -> None:
        """Freeze `h` and `z_base` so only `library` (books/router) trains."""
        for name, p in self.named_parameters():
            if not name.startswith("library."):
                p.requires_grad_(False)

    def forward_all_loops(
        self,
        ids: torch.Tensor,
        *,
        width_pct: int = 100,
        n_loops: int | None = None,
        use_library: bool = True,
        force_book: str | int | None = None,
        return_meta: bool = False,
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], dict]:
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device).unsqueeze(0)
        h = self.tok_emb(ids) + self.pos_emb(pos)
        z_base: torch.Tensor | None = None
        k_loops = self.max_loops if n_loops is None else n_loops
        outs: list[torch.Tensor] = []
        last_meta: dict = {}

        for lp in range(k_loops):
            h = h + self.step_emb[lp].view(1, 1, -1)
            layer_states: list[torch.Tensor] = []
            for blk in self.layers:
                h, z_base, _ = blk(h, z_base, width_pct=width_pct)
                hz = h if z_base is None else (h + z_base)
                layer_states.append(hz.detach())

            h_out = h if z_base is None else (h + z_base)
            if use_library:
                z_lib, last_meta = self.library(layer_states, force_book=force_book)
                if z_lib is not None:
                    h_out = h_out + z_lib
            outs.append(self.lm_head(self.norm(h_out)))

        return (outs, last_meta) if return_meta else outs

    def run_pass(
        self,
        h: torch.Tensor,
        z_base: torch.Tensor | None,
        *,
        pass_idx: int,
        width_pct: int,
        pass_kv: list[tuple[torch.Tensor, torch.Tensor] | None],
        use_library: bool = True,
        force_book: str | int | None = None,
        route_state_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]]]:
        h = h + self.step_emb[pass_idx].view(1, 1, -1)
        new_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        layer_states: list[torch.Tensor] = []
        for li, blk in enumerate(self.layers):
            h, z_base, kv_l = blk(h, z_base, width_pct=width_pct, kv_cache=pass_kv[li])
            new_kv.append(kv_l)
            hz = h if z_base is None else (h + z_base)
            layer_states.append(hz.detach())

        z_lib: torch.Tensor | None = None
        if use_library:
            z_lib, _ = self.library(
                layer_states,
                force_book=force_book,
                route_state_override=route_state_override,
            )
        return h, z_base, z_lib, new_kv

    def logits_from_streams(
        self, h: torch.Tensor, z_base: torch.Tensor | None, z_lib: torch.Tensor | None
    ) -> torch.Tensor:
        h_out = h if z_base is None else (h + z_base)
        if z_lib is not None:
            h_out = h_out + z_lib
        return self.lm_head(self.norm(h_out))
