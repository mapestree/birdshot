"""Birdshot v1-proto model architecture (~4.4M quantized LoopLM + 256 MiB O(1) INT8 Engram)
and Stage-0 Memory-Sculpting BF16 Teacher (~58M core + identical 256 MiB Engram).

Design highlights (per blueprint.md):
- Custom 4,096-vocab BPE, tied tok_emb/lm_head
- Clean BF16/FP16 RMSNorms, RoPE, and CanonConv1d (no FPGA 9-bit scalar constraints)
- 6 unique blocks on students: B0 prelude (writes KV_0) -> B1..B4 looped core (R=1..3,
  default R=2 = 10 effective layers; B2 writes KV_1 on r=0; Canon r=0-only in loop) -> B5 coda
- Identical architecture across BitNet b1.58 Ternary (`ternary`) and Blackwell-native
  NVFP4 (`nvfp4`) arms for a clean apples-to-apples A/B
- Exact 256.0 MiB INT8 Engram cartridge (4,194,304 x 64 across 12 hash heads = 768 B/tok)
  injected at blocks (0, 2) on students and (1, 6) on the 12-layer Stage-0 teacher
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.quant import (
    QuantLinear,
    quantize_act_int8_ste,
    quantize_nvfp4_ste,
    quantize_unit_int8_ste,
    quantize_weight_ternary_ste,
)
from src.tokenizer import EOS_ID, PAD_ID, VOCAB_SIZE

HASH_MULTS: tuple[int, ...] = (
    0x9E3779B1,
    0x85EBCA77,
    0xC2B2AE3D,
    0x27D4EB2F,
    0x165667B1,
)

HEAD_SALTS: tuple[int, ...] = (
    0x00000000,
    0xA5A55A5A,
    0x3C6EF372,
    0xBB67AE85,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
    0x243F6A88,
    0x85A308D3,
    0x13198A2E,
    0x03707344,
)

# Exact 256.0 MiB: 4,194,304 rows x 64 B = 268,435,456 B across 12 hash heads (768 B/tok)
ENGRAM_256M_TABLES: tuple[tuple[str, tuple[int, ...], int], ...] = (
    # Local group (6 heads -> e_local[64])
    ("exact2", (0, 1), 524_288),          # T00: exact raw 2-gram (32 MiB)
    ("canon", (0, 1), 262_144),           # T01: canonical 2-gram (16 MiB)
    ("canon", (0, 1, 2), 262_144),        # T02: canonical 3-gram h0 (16 MiB)
    ("canon", (0, 1, 2), 262_144),        # T03: canonical 3-gram h1 (16 MiB)
    ("canon", (0, 1, 2, 3), 262_144),     # T04: canonical 4-gram h0 (16 MiB)
    ("canon", (0, 1, 2, 3), 262_144),     # T05: canonical 4-gram h1 (16 MiB)
    # Long / skip / anchor group (6 heads -> e_long[64])
    ("canon", (0, 1, 2, 3, 5), 524_288),  # T06: dilated skip 6-span (32 MiB)
    ("canon", (0, 1, 2, 4, 6), 524_288),  # T07: dilated skip 7-span (32 MiB)
    ("canon", (0, 1, 3, 5, 7), 524_288),  # T08: dilated skip 8-span (32 MiB)
    ("anchor", (0, 1, 2), 262_144),       # T09: 3-word causal anchor h0 (16 MiB)
    ("anchor", (0, 1), 262_144),          # T10: 2-word causal anchor (16 MiB)
    ("anchor", (0, 1, 2), 262_144),       # T11: 3-word causal anchor h1 (16 MiB)
)
assert sum(n for _, _, n in ENGRAM_256M_TABLES) == 4_194_304

# Exact 64.0 MiB L2-resident cartridge: 1,048,576 rows x 64 B = 67,108,864 B (exact 1/4 rows/head)
ENGRAM_64M_TABLES: tuple[tuple[str, tuple[int, ...], int], ...] = tuple(
    (kind, lags, n_rows // 4) for kind, lags, n_rows in ENGRAM_256M_TABLES
)
assert sum(n for _, _, n in ENGRAM_64M_TABLES) == 1_048_576

# Exact 1024.0 MiB (1 GiB) VRAM cartridge: 16,777,216 rows x 64 B (exact 4x rows/head)
ENGRAM_1024M_TABLES: tuple[tuple[str, tuple[int, ...], int], ...] = tuple(
    (kind, lags, n_rows * 4) for kind, lags, n_rows in ENGRAM_256M_TABLES
)
assert sum(n for _, _, n in ENGRAM_1024M_TABLES) == 16_777_216

# Exact 2048.0 MiB (2 GiB) VRAM cartridge: 33,554,432 rows x 64 B (exact 8x rows/head)
ENGRAM_2048M_TABLES: tuple[tuple[str, tuple[int, ...], int], ...] = tuple(
    (kind, lags, n_rows * 8) for kind, lags, n_rows in ENGRAM_256M_TABLES
)
assert sum(n for _, _, n in ENGRAM_2048M_TABLES) == 33_554_432

# Exact 4096.0 MiB (4 GiB) VRAM cartridge: 67,108,864 rows x 64 B (exact 16x rows/head = 4.295B params!)
ENGRAM_4096M_TABLES: tuple[tuple[str, tuple[int, ...], int], ...] = tuple(
    (kind, lags, n_rows * 16) for kind, lags, n_rows in ENGRAM_256M_TABLES
)
assert sum(n for _, _, n in ENGRAM_4096M_TABLES) == 67_108_864

ENGRAM_TABLES_BY_MB: dict[int, tuple[tuple[str, tuple[int, ...], int], ...]] = {
    64: ENGRAM_64M_TABLES,
    256: ENGRAM_256M_TABLES,
    1024: ENGRAM_1024M_TABLES,
    2048: ENGRAM_2048M_TABLES,
    4096: ENGRAM_4096M_TABLES,
}


@dataclass
class BirdshotConfig:
    vocab_size: int = VOCAB_SIZE
    dim: int = 256
    ffn_hidden: int = 768
    n_heads: int = 8
    n_kv_heads: int = 2
    ctx_len: int = 1024
    n_unique_blocks: int = 6            # B0 prelude, B1..B4 looped core, B5 coda
    default_loops: int = 2
    max_loops: int = 3
    quant_mode: str = "ternary"         # "bf16" | "ternary" | "nvfp4" | "nvfp4_w4a16"
    kv_quant: bool = True
    use_canon: bool = True
    canon_r0_only_in_loop: bool = True
    use_yoco: bool = True
    use_value_residual: bool = True
    use_qk_norm: bool = True
    use_loop_input_inj: bool = True
    use_loop_emb: bool = True
    use_loop_gamma: bool = True
    use_engram: bool = True
    engram_dim: int = 64                # concat(e_local[64], e_long[64]) -> 128-D input to injectors
    engram_tables: tuple[tuple[str, tuple[int, ...], int], ...] = ENGRAM_256M_TABLES
    engram_sparse: bool = True
    engram_inject_blocks: tuple[int, ...] = (0, 2)
    engram_init_std: float = 0.08
    engram_out_scale_init: float = 0.05
    engram_clamp: bool = True
    engram_dropout: float = 0.10
    engram_gate_heads: int = 4
    rope_theta: float = 10000.0
    dropout: float = 0.0
    ffn_dropout: float = 0.0
    tie_embeddings: bool = True
    teacher_mode: bool = False
    label: str = "birdshot_ternary"


def make_config(variant: str) -> BirdshotConfig:
    if variant == "teacher_60m_engram":
        # Stage-0 Memory-Sculpting Teacher (~57.8M BF16 core + exact 256 MiB INT8-STE Engram)
        # FFN dropout=0.10 + engram_dropout=0.0 + out_scale=0.25 pushes facts into the Engram table.
        return BirdshotConfig(
            vocab_size=VOCAB_SIZE,
            dim=768,
            ffn_hidden=2048,
            n_heads=12,
            n_kv_heads=2,
            ctx_len=1024,
            n_unique_blocks=12,
            default_loops=1,
            max_loops=1,
            quant_mode="bf16",
            kv_quant=False,
            use_canon=True,
            use_yoco=False,
            use_value_residual=True,
            use_qk_norm=True,
            use_loop_input_inj=False,
            use_loop_emb=False,
            use_loop_gamma=False,
            use_engram=True,
            engram_inject_blocks=(1, 6),
            engram_out_scale_init=0.25,
            engram_dropout=0.0,
            engram_gate_heads=8,
            ffn_dropout=0.10,
            teacher_mode=True,
            label="teacher_60m_engram_bf16",
        )
    if variant == "student_ternary":
        return BirdshotConfig(quant_mode="ternary", use_engram=True, label="birdshot_4m_ternary_engram")
    if variant == "student_nvfp4":
        return BirdshotConfig(quant_mode="nvfp4", use_engram=True, label="birdshot_4m_nvfp4_engram")
    if variant == "student_nvfp4_w4a16":
        return BirdshotConfig(quant_mode="nvfp4_w4a16", use_engram=True, label="birdshot_4m_nvfp4_w4a16_engram")
    if variant == "student_ternary_no_engram":
        return BirdshotConfig(quant_mode="ternary", use_engram=False, label="birdshot_4m_ternary_no_engram")
    if variant == "student_nvfp4_no_engram":
        return BirdshotConfig(quant_mode="nvfp4", use_engram=False, label="birdshot_4m_nvfp4_no_engram")
    if variant == "student_ternary_bitmatched":
        # Fair weight-bit-matched Ternary control: 11.87M active params (2.68x of 4.42M)
        # Matches 4.42M NVFP4 empirical weight entropy (18.43 vs 18.34 Mbits = 1.005x)
        # while keeping the identical 6-block LoopLM + 256.0 MiB Engram cartridge.
        return BirdshotConfig(
            vocab_size=VOCAB_SIZE,
            dim=448,
            ffn_hidden=1344,
            n_heads=14,
            n_kv_heads=2,
            engram_gate_heads=7,
            quant_mode="ternary",
            use_engram=True,
            label="birdshot_12m_ternary_bitmatched",
        )
    if variant == "student_nvfp4_l2_20m_256m":
        # Cache-targeted L2-sweet NVFP4 core: 18.40M active params = 9.94 MiB hot L2 (10.4% of 96 MiB RTX 5090 L2)
        # Perfect 1:1 warp symmetry (dim=512 = 512 threads, 16 heads = 16 warps, head_d=32 = 32 lanes, ffn=2048 = 32x64)
        return BirdshotConfig(
            vocab_size=VOCAB_SIZE,
            dim=512,
            ffn_hidden=2048,
            n_heads=16,
            n_kv_heads=4,
            engram_gate_heads=8,
            quant_mode="nvfp4",
            use_engram=True,
            engram_tables=ENGRAM_256M_TABLES,
            label="birdshot_18m_nvfp4_l2_256m",
        )
    if variant == "student_nvfp4_l2_20m_64m":
        # 100% L2-resident core + Engram cartridge: 9.94 MiB core + 64.0 MiB Engram = 73.94 MiB < 96 MiB RTX 5090 L2!
        return BirdshotConfig(
            vocab_size=VOCAB_SIZE,
            dim=512,
            ffn_hidden=2048,
            n_heads=16,
            n_kv_heads=4,
            engram_gate_heads=8,
            quant_mode="nvfp4",
            use_engram=True,
            engram_tables=ENGRAM_64M_TABLES,
            label="birdshot_18m_nvfp4_l2_64m",
        )
    if variant == "student_nvfp4_l2_30m_256m":
        # Wide L2-resident NVFP4 core: 29.96M active params = 16.17 MiB hot L2 (16.8% of 96 MiB L2)
        return BirdshotConfig(
            vocab_size=VOCAB_SIZE,
            dim=768,
            ffn_hidden=2048,
            n_heads=24,
            n_kv_heads=4,
            engram_gate_heads=12,
            quant_mode="nvfp4",
            use_engram=True,
            engram_tables=ENGRAM_256M_TABLES,
            label="birdshot_30m_nvfp4_l2_256m",
        )
    if variant == "student_nvfp4_l2_52m_256m":
        # Teacher-class L2-resident NVFP4 core: 52.53M active params = 28.31 MiB hot L2 (29.5% of 96 MiB L2)
        return BirdshotConfig(
            vocab_size=VOCAB_SIZE,
            dim=1024,
            ffn_hidden=2816,
            n_heads=32,
            n_kv_heads=4,
            engram_gate_heads=16,
            quant_mode="nvfp4",
            use_engram=True,
            engram_tables=ENGRAM_256M_TABLES,
            label="birdshot_52m_nvfp4_l2_256m",
        )
    raise ValueError(f"Unknown birdshot variant: {variant!r}")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight, self.eps)


class CanonConv1d(nn.Module):
    """Causal depthwise conv1d (k=4) residual — Physics of LM 4.1 (Allen-Zhu)."""

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, bias=False)
        nn.init.zeros_(self.conv.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        xt = F.pad(xt, (self.kernel_size - 1, 0))
        y = F.conv1d(xt, self.conv.weight, bias=None, groups=self.conv.groups).transpose(1, 2)
        return x + y


def precompute_rope(ctx_len: int, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(ctx_len).float()
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(2)
    c = cos[:T].to(x.dtype)[None, None, :, :]
    s = sin[:T].to(x.dtype)[None, None, :, :]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class EngramInjector(nn.Module):
    """Per-site (W_ek, W_ev) projection + per-head contextual sigmoid gates."""

    def __init__(self, cfg: BirdshotConfig, in_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.dim = cfg.dim
        self.n_gates = cfg.engram_gate_heads
        assert cfg.dim % self.n_gates == 0
        self.gate_dim = cfg.dim // self.n_gates
        self.w_ek = QuantLinear(in_dim, cfg.dim, quant_mode=cfg.quant_mode)
        self.w_ev = QuantLinear(in_dim, cfg.dim, quant_mode=cfg.quant_mode)
        self.k_norm = RMSNorm(cfg.dim)
        self.q_norm = RMSNorm(cfg.dim)
        self.out_scale = nn.Parameter(torch.tensor(cfg.engram_out_scale_init))
        self._last_alpha_mean: float = 0.0
        self._last_rel_norm: float = 0.0

    def forward(self, h: torch.Tensor, e_t: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        k_e = self.k_norm(self.w_ek(e_t)).view(B, T, self.n_gates, self.gate_dim)
        q_h = self.q_norm(h).view(B, T, self.n_gates, self.gate_dim)
        alpha = torch.sigmoid((k_e * q_h).sum(dim=-1, keepdim=True) / math.sqrt(self.gate_dim))
        v_e = self.w_ev(e_t).view(B, T, self.n_gates, self.gate_dim)
        delta = (self.out_scale * alpha * v_e).view(B, T, D)
        if not self.training:
            with torch.no_grad():
                self._last_alpha_mean = float(alpha.float().mean().item())
                h_n = h.float().norm(dim=-1).clamp(min=1e-6)
                d_n = delta.float().norm(dim=-1)
                self._last_rel_norm = float((d_n / h_n).mean().item())
        return h + delta


class EngramMemory(nn.Module):
    """Fused [4,194,304, 64] sparse Engram table (256.0 MiB INT8 cartridge)."""

    def __init__(self, cfg: BirdshotConfig):
        super().__init__()
        self.cfg = cfg
        self.engram_dim = cfg.engram_dim
        self.out_dim = cfg.engram_dim * 2  # 128-D concat(e_local[64], e_long[64])
        self.n_tables = len(cfg.engram_tables)

        offsets = []
        cur = 0
        for kind, lags, n_rows in cfg.engram_tables:
            assert (n_rows & (n_rows - 1)) == 0, f"n_rows must be power of 2, got {n_rows}"
            assert kind in ("exact2", "canon", "anchor"), f"unknown kind {kind}"
            offsets.append(cur)
            cur += n_rows
        self.total_rows = cur
        self.register_buffer("table_offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)

        self.table = nn.Embedding(self.total_rows, cfg.engram_dim, sparse=cfg.engram_sparse)
        nn.init.normal_(self.table.weight, mean=0.0, std=cfg.engram_init_std)
        with torch.no_grad():
            self.table.weight.clamp_(-1.0, 1.0)
        self.table_scales = nn.Parameter(torch.ones(self.n_tables))

        self.register_buffer("canonical_id", torch.arange(cfg.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("is_word_start", torch.zeros(cfg.vocab_size, dtype=torch.bool), persistent=True)

        self.local_idx = tuple(
            i for i, (k, lags, _) in enumerate(cfg.engram_tables)
            if k == "exact2" or (k == "canon" and max(lags) <= 3)
        )
        self.long_idx = tuple(i for i in range(self.n_tables) if i not in self.local_idx)

        self.injectors = nn.ModuleDict({
            str(b): EngramInjector(cfg, in_dim=self.out_dim) for b in cfg.engram_inject_blocks
        })

    def load_lut_arrays(self, canonical_id: list[int], is_word_start: list[bool]) -> None:
        with torch.no_grad():
            self.canonical_id.copy_(torch.tensor(canonical_id, dtype=torch.long, device=self.canonical_id.device))
            self.is_word_start.copy_(torch.tensor(is_word_start, dtype=torch.bool, device=self.is_word_start.device))

    @torch.no_grad()
    def clamp_table_(self) -> None:
        if self.cfg.engram_clamp:
            self.table.weight.clamp_(-1.0, 1.0)

    def _compute_anchor_ring(self, idx: torch.Tensor, canon: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        device = idx.device
        pos = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, T)

        prev_raw = torch.full_like(idx, PAD_ID) if T <= 1 else F.pad(idx[:, :-1], (1, 0), value=PAD_ID)
        prev_c = canon[prev_raw]
        curr_c = canon[idx]
        # 12-bit token IDs for 4,096 vocab -> 24-bit word-start pair signature
        pair_val = ((prev_c & 0xFFF) << 12) | (curr_c & 0xFFF)

        is_reset = (idx == EOS_ID) | (idx == PAD_ID)
        is_anchor = self.is_word_start[prev_raw] & (~is_reset) & (prev_raw != PAD_ID)

        seg_reset_pos = torch.cummax(torch.where(is_reset, pos, torch.full_like(pos, -1)), dim=1).values
        p0 = torch.cummax(torch.where(is_anchor, pos, torch.full_like(pos, -1)), dim=1).values
        shift_p0 = torch.full_like(p0, -1) if T <= 1 else F.pad(p0[:, :-1], (1, 0), value=-1)

        p1_raw = shift_p0.gather(1, p0.clamp(min=0))
        p1 = torch.where(p0 >= 0, p1_raw, torch.full_like(p1_raw, -1))
        p2_raw = shift_p0.gather(1, p1.clamp(min=0))
        p2 = torch.where(p1 >= 0, p2_raw, torch.full_like(p2_raw, -1))

        p0 = torch.where(p0 > seg_reset_pos, p0, torch.full_like(p0, -1))
        p1 = torch.where(p1 > seg_reset_pos, p1, torch.full_like(p1, -1))
        p2 = torch.where(p2 > seg_reset_pos, p2, torch.full_like(p2, -1))

        w0 = torch.where(p0 >= 0, pair_val.gather(1, p0.clamp(min=0)), torch.zeros_like(pair_val))
        w1 = torch.where(p1 >= 0, pair_val.gather(1, p1.clamp(min=0)), torch.zeros_like(pair_val))
        w2 = torch.where(p2 >= 0, pair_val.gather(1, p2.clamp(min=0)), torch.zeros_like(pair_val))
        return w0, w1, w2

    def compute_all_hashes(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        device = idx.device
        canon = self.canonical_id[idx]
        has_anchor = any(k == "anchor" for k, _, _ in self.cfg.engram_tables)
        anchors = self._compute_anchor_ring(idx, self.canonical_id) if has_anchor else None

        rows_list = []
        for t_idx, (kind, lags, n_rows) in enumerate(self.cfg.engram_tables):
            mask = n_rows - 1
            salt = HEAD_SALTS[t_idx % len(HEAD_SALTS)]
            if kind == "exact2":
                prev = torch.full_like(idx, PAD_ID) if T <= 1 else F.pad(idx[:, :-1], (1, 0), value=PAD_ID)
                pair = ((prev & 0xFFF) << 12) | (idx & 0xFFF)
                h_val = ((pair * HASH_MULTS[0]) ^ (pair >> 7)) & 0xFFFFFFFF
                h_val = (h_val ^ (h_val >> 16)) & mask
            elif kind == "canon":
                h_val = torch.full((B, T), salt, dtype=torch.int64, device=device)
                for j, lag in enumerate(lags):
                    if lag == 0:
                        tok = canon
                    elif lag >= T:
                        tok = torch.full_like(canon, PAD_ID)
                    else:
                        tok = F.pad(canon[:, :-lag], (lag, 0), value=PAD_ID)
                    mult = HASH_MULTS[(j + t_idx) % len(HASH_MULTS)]
                    h_val = (h_val ^ ((tok * mult) & 0xFFFFFFFF)) & 0xFFFFFFFF
                h_val = (h_val ^ (h_val >> 16)) & mask
            else:
                assert anchors is not None
                h_val = torch.full((B, T), salt, dtype=torch.int64, device=device)
                h_val = (h_val ^ ((canon * HASH_MULTS[t_idx % len(HASH_MULTS)]) & 0xFFFFFFFF)) & 0xFFFFFFFF
                for slot in lags:
                    mult = HASH_MULTS[(slot + 1 + t_idx) % len(HASH_MULTS)]
                    h_val = (h_val ^ ((anchors[slot] * mult) & 0xFFFFFFFF)) & 0xFFFFFFFF
                h_val = (h_val ^ (h_val >> 16)) & mask
            rows_list.append(h_val + self.table_offsets[t_idx])
        return torch.stack(rows_list, dim=-1)

    def lookup(
        self,
        idx: torch.Tensor,
        target_dtype: torch.dtype,
        knockout: bool = False,
        knockout_mask: Optional[torch.Tensor] = None,
        freeze_table: bool = False,
    ) -> torch.Tensor:
        B, T = idx.shape
        device = idx.device
        if knockout:
            return torch.zeros((B, T, self.out_dim), dtype=target_dtype, device=device)

        all_rows = self.compute_all_hashes(idx)
        if freeze_table or not self.table.weight.requires_grad:
            with torch.no_grad():
                raw = F.embedding(all_rows, self.table.weight)
        elif knockout_mask is None or not self.training:
            raw = self.table(all_rows)
        else:
            is_bool = knockout_mask.dtype == torch.bool
            ko_2d = knockout_mask.view(B, 1).expand(B, T) if knockout_mask.ndim == 1 else knockout_mask
            fact_mask = (~ko_2d) if is_bool else (ko_2d == 0)
            with torch.no_grad():
                raw_ng = F.embedding(all_rows, self.table.weight)
            if fact_mask.any():
                fact_emb = F.embedding(all_rows[fact_mask], self.table.weight, sparse=self.cfg.engram_sparse)
                raw = raw_ng.clone()
                raw[fact_mask] = fact_emb
            else:
                raw = raw_ng

        if self.cfg.engram_clamp:
            raw = quantize_unit_int8_ste(raw)
        t_scales = self.table_scales.clamp(min=1e-4).view(1, 1, self.n_tables, 1)
        raw = (raw * t_scales).to(target_dtype)

        e_local = raw[:, :, self.local_idx, :].sum(dim=2) * (1.0 / math.sqrt(len(self.local_idx)))
        e_long = raw[:, :, self.long_idx, :].sum(dim=2) * (1.0 / math.sqrt(len(self.long_idx)))
        if self.training and self.cfg.engram_dropout > 0.0:
            keep = (torch.rand((B, T, 1), device=device) >= self.cfg.engram_dropout).to(target_dtype)
            e_long = e_long * keep

        e_out = torch.cat([e_local, e_long], dim=-1)
        if knockout_mask is not None:
            is_ko1 = knockout_mask if knockout_mask.dtype == torch.bool else (knockout_mask == 1)
            keep = (~is_ko1).to(target_dtype).view(B, 1, 1) if is_ko1.ndim == 1 else (~is_ko1).to(target_dtype).unsqueeze(-1)
            e_out = e_out * keep
        return e_out

    def inject(self, block_idx: int, h: torch.Tensor, e_t: torch.Tensor) -> torch.Tensor:
        return self.injectors[str(block_idx)](h, e_t)


class Attention(nn.Module):
    def __init__(self, cfg: BirdshotConfig, produces_kv: bool = True):
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.produces_kv = produces_kv
        self.n_rep = self.n_heads // self.n_kv_heads

        self.wq = QuantLinear(cfg.dim, cfg.dim, cfg.quant_mode)
        if produces_kv:
            self.wk = QuantLinear(cfg.dim, self.kv_dim, cfg.quant_mode)
            self.wv = QuantLinear(cfg.dim, self.kv_dim, cfg.quant_mode)
        else:
            self.wk = None
            self.wv = None
        self.wo_norm = RMSNorm(cfg.dim)
        self.wo = QuantLinear(cfg.dim, cfg.dim, cfg.quant_mode)
        self.q_norm = RMSNorm(self.head_dim) if cfg.use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if cfg.use_qk_norm else nn.Identity()
        self.v_res_lambda = nn.Parameter(torch.tensor(0.5)) if cfg.use_value_residual else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        shared_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        v0: Optional[torch.Tensor] = None,
        force_reuse_kv: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        B, T, D = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(self.q_norm(q), cos, sin)

        if self.produces_kv and not force_reuse_kv:
            k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            k = apply_rope(self.k_norm(k), cos, sin)
            if v0 is None:
                v0 = v
            elif self.v_res_lambda is not None:
                lam = torch.sigmoid(self.v_res_lambda)
                v = lam * v + (1.0 - lam) * v0
            if self.cfg.kv_quant and self.cfg.quant_mode != "bf16":
                k = quantize_act_int8_ste(k)
                v = quantize_act_int8_ste(v)
            kv = (k, v)
        else:
            assert shared_kv is not None
            k, v = shared_kv
            kv = shared_kv

        if self.n_rep > 1:
            k_exp = k.repeat_interleave(self.n_rep, dim=1)
            v_exp = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_exp, v_exp = k, v

        y = F.scaled_dot_product_attention(
            q.contiguous(),
            k_exp.contiguous(),
            v_exp.contiguous(),
            is_causal=True,
            dropout_p=self.cfg.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        y = self.wo(self.wo_norm(y))
        return y, kv, (v0 if v0 is not None else v)


class ReLU2FFN(nn.Module):
    """W_up -> ReLU^2 -> SubLN -> (optional FFN dropout) -> W_down."""

    def __init__(self, cfg: BirdshotConfig):
        super().__init__()
        self.w_up = QuantLinear(cfg.dim, cfg.ffn_hidden, cfg.quant_mode)
        self.mid_norm = RMSNorm(cfg.ffn_hidden)
        self.ffn_drop = nn.Dropout(cfg.ffn_dropout) if cfg.ffn_dropout > 0.0 else nn.Identity()
        self.w_down = QuantLinear(cfg.ffn_hidden, cfg.dim, cfg.quant_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.w_up(x)).square()
        h = self.ffn_drop(self.mid_norm(h))
        return self.w_down(h)


class Block(nn.Module):
    def __init__(self, cfg: BirdshotConfig, produces_kv: bool = True):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim)
        self.ffn_norm = RMSNorm(cfg.dim)
        self.canon_attn = CanonConv1d(cfg.dim, 4) if cfg.use_canon else nn.Identity()
        self.canon_ffn = CanonConv1d(cfg.dim, 4) if cfg.use_canon else nn.Identity()
        self.attn = Attention(cfg, produces_kv=produces_kv)
        self.ffn = ReLU2FFN(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        shared_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        v0: Optional[torch.Tensor] = None,
        use_canon: bool = True,
        force_reuse_kv: bool = False,
        attn_gamma: Optional[torch.Tensor] = None,
        ffn_gamma: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        h_a = self.attn_norm(x)
        if attn_gamma is not None:
            h_a = h_a * attn_gamma
        if use_canon:
            h_a = self.canon_attn(h_a)
        attn_out, kv, v0 = self.attn(
            h_a, cos, sin, shared_kv=shared_kv, v0=v0, force_reuse_kv=force_reuse_kv,
        )
        x = x + attn_out
        h_f = self.ffn_norm(x)
        if ffn_gamma is not None:
            h_f = h_f * ffn_gamma
        if use_canon:
            h_f = self.canon_ffn(h_f)
        x = x + self.ffn(h_f)
        return x, kv, v0


class BirdshotModel(nn.Module):
    def __init__(self, cfg: BirdshotConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList()
        for i in range(cfg.n_unique_blocks):
            produces_kv = (i in (0, 2)) if cfg.use_yoco else True
            self.blocks.append(Block(cfg, produces_kv=produces_kv))

        self.is_looped = (not cfg.teacher_mode) and (cfg.n_unique_blocks == 6)
        if self.is_looped:
            self.n_loop_blocks = 4  # B1, B2, B3, B4
            self.loop_beta = nn.Parameter(torch.full((cfg.max_loops,), 1.5))
            self.loop_norm = nn.ModuleList([RMSNorm(cfg.dim) for _ in range(cfg.max_loops)])
            self.prelude_norm = RMSNorm(cfg.dim) if cfg.use_loop_input_inj else nn.Identity()
            self.loop_inj_alpha = nn.Parameter(torch.full((cfg.max_loops, cfg.dim), 0.10)) if cfg.use_loop_input_inj else None
            self.loop_emb = nn.Parameter(torch.zeros(cfg.max_loops, cfg.dim)) if cfg.use_loop_emb else None
            self.loop_gamma = nn.Parameter(torch.ones(cfg.max_loops, self.n_loop_blocks, 2, cfg.dim)) if cfg.use_loop_gamma else None

        self.engram = EngramMemory(cfg) if cfg.use_engram else None
        self.final_norm = RMSNorm(cfg.dim)
        self.lm_head = None if cfg.tie_embeddings else QuantLinear(cfg.dim, cfg.vocab_size, cfg.quant_mode)

        cos, sin = precompute_rope(cfg.ctx_len, cfg.dim // cfg.n_heads, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @torch.no_grad()
    def transplant_engram_from(self, src_state_dict: dict[str, torch.Tensor]) -> None:
        """Transplant sculpted Engram table + scales + LUTs from Stage-0 teacher.

        Supports both exact 1:1 copy (256 MiB -> 256 MiB) and algebraic modulo hash-folding
        when target rows are an exact power-of-2 submultiple (e.g., 256 MiB -> 64 MiB: folds
        the 4 aliased rows per sub-table via variance-preserving 1/sqrt(k) sum).
        """
        assert self.engram is not None
        src_w = src_state_dict["engram.table.weight"]
        dst_w = self.engram.table.weight
        if src_w.shape == dst_w.shape:
            dst_w.copy_(src_w.to(dst_w.device))
        else:
            assert src_w.shape[1] == dst_w.shape[1] and src_w.shape[0] % dst_w.shape[0] == 0, (
                f"Incompatible Engram transplant shapes: src={tuple(src_w.shape)} dst={tuple(dst_w.shape)}"
            )
            fold = src_w.shape[0] // dst_w.shape[0]
            scale = 1.0 / math.sqrt(float(fold))
            src_off = 0
            dst_off = 0
            for _, _, n_dst in self.cfg.engram_tables:
                n_src = n_dst * fold
                # Because hash index is (h & (n_rows - 1)), rows r, r+n_dst, ... alias identically!
                sub = src_w[src_off : src_off + n_src].to(dst_w.device, dtype=torch.float32)
                folded = sub.view(fold, n_dst, dst_w.shape[1]).sum(dim=0) * scale
                dst_w[dst_off : dst_off + n_dst].copy_(folded.to(dst_w.dtype))
                src_off += n_src
                dst_off += n_dst
        self.engram.clamp_table_()
        for key, attr in (
            ("engram.table_scales", "table_scales"),
            ("engram.canonical_id", "canonical_id"),
            ("engram.is_word_start", "is_word_start"),
        ):
            if key in src_state_dict:
                getattr(self.engram, attr).copy_(src_state_dict[key].to(getattr(self.engram, attr).device))

    def _lm_logits(self, h: torch.Tensor) -> torch.Tensor:
        h = self.final_norm(h)
        if self.lm_head is not None:
            return self.lm_head(h)
        qmode = self.cfg.quant_mode
        if qmode == "bf16":
            return F.linear(h, self.tok_emb.weight)
        if qmode == "ternary":
            hq = quantize_act_int8_ste(h)
            w_ste, _ = quantize_weight_ternary_ste(self.tok_emb.weight)
            return F.linear(hq, w_ste)
        if qmode == "nvfp4":
            hq = quantize_nvfp4_ste(h)
            w_ste = quantize_nvfp4_ste(self.tok_emb.weight)
            return F.linear(hq, w_ste)
        if qmode == "nvfp4_w4a16":
            w_ste = quantize_nvfp4_ste(self.tok_emb.weight)
            return F.linear(h, w_ste)
        raise RuntimeError(f"Unhandled quant_mode={qmode!r}")

    def _coda_logits(self, x: torch.Tensor, kv1, v0) -> torch.Tensor:
        xc, _, _ = self.blocks[5](
            x, self.rope_cos, self.rope_sin,
            shared_kv=kv1 if self.cfg.use_yoco else None, v0=v0, use_canon=True,
        )
        return self._lm_logits(xc)

    def forward(
        self,
        idx: torch.Tensor,
        loops: Optional[int] = None,
        return_all_loops: bool = False,
        targets: Optional[torch.Tensor] = None,
        ignore_index: int = PAD_ID,
        engram_knockout: bool = False,
        engram_knockout_mask: Optional[torch.Tensor] = None,
        freeze_engram_table: bool = False,
    ):
        cfg = self.cfg
        x = self.tok_emb(idx)
        e_t = (
            self.engram.lookup(
                idx, x.dtype,
                knockout=engram_knockout,
                knockout_mask=engram_knockout_mask,
                freeze_table=freeze_engram_table,
            )
            if self.engram is not None
            else None
        )

        if not self.is_looped:
            v0 = None
            for i, blk in enumerate(self.blocks):
                x, _, v0 = blk(x, self.rope_cos, self.rope_sin, shared_kv=None, v0=v0, use_canon=True)
                if self.engram is not None and i in cfg.engram_inject_blocks:
                    x = self.engram.inject(i, x, e_t)
            logits = self._lm_logits(x)
            loss = (
                F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=ignore_index)
                if targets is not None
                else None
            )
            return logits, loss

        R = cfg.default_loops if loops is None else loops
        assert 1 <= R <= cfg.max_loops, f"loops={R} out of [1, {cfg.max_loops}]"

        # B0 prelude: writes KV_0 + v0, post-B0 Engram injection
        x, kv0, v0 = self.blocks[0](x, self.rope_cos, self.rope_sin, shared_kv=None, v0=None, use_canon=True)
        if self.engram is not None and 0 in cfg.engram_inject_blocks:
            x = self.engram.inject(0, x, e_t)

        e0_norm = self.prelude_norm(x) if self.loop_inj_alpha is not None else None
        kv1 = None
        all_loop_logits = [] if return_all_loops else None

        for r in range(R):
            x_prev = x
            x_r = self.loop_norm[r](x)
            if e0_norm is not None:
                x_r = x_r + self.loop_inj_alpha[r].view(1, 1, -1) * e0_norm
            if self.loop_emb is not None:
                x_r = x_r + self.loop_emb[r].view(1, 1, -1)

            use_c = (r == 0) if cfg.canon_r0_only_in_loop else True
            lg = self.loop_gamma[r] if self.loop_gamma is not None else None

            # B1 (reuses KV_0)
            x_r, _, v0 = self.blocks[1](
                x_r, self.rope_cos, self.rope_sin,
                shared_kv=kv0 if cfg.use_yoco else None, v0=v0, use_canon=use_c,
                attn_gamma=lg[0, 0] if lg is not None else None,
                ffn_gamma=lg[0, 1] if lg is not None else None,
            )

            # B2 (writes KV_1 on r=0, reuses KV_1 on r>0; post-B2 Engram injection on r=0)
            if r == 0 or not cfg.use_yoco:
                x_r, kv1_new, v0 = self.blocks[2](
                    x_r, self.rope_cos, self.rope_sin,
                    shared_kv=None, v0=v0, use_canon=use_c,
                    attn_gamma=lg[1, 0] if lg is not None else None,
                    ffn_gamma=lg[1, 1] if lg is not None else None,
                )
                if r == 0:
                    kv1 = kv1_new
                if self.engram is not None and r == 0 and 2 in cfg.engram_inject_blocks:
                    x_r = self.engram.inject(2, x_r, e_t)
            else:
                x_r, _, v0 = self.blocks[2](
                    x_r, self.rope_cos, self.rope_sin,
                    shared_kv=kv1, v0=v0, use_canon=use_c, force_reuse_kv=True,
                    attn_gamma=lg[1, 0] if lg is not None else None,
                    ffn_gamma=lg[1, 1] if lg is not None else None,
                )

            # B3 & B4 (reuse KV_1)
            for b_offset, blk_idx in ((2, 3), (3, 4)):
                x_r, _, v0 = self.blocks[blk_idx](
                    x_r, self.rope_cos, self.rope_sin,
                    shared_kv=kv1 if cfg.use_yoco else None, v0=v0, use_canon=use_c,
                    attn_gamma=lg[b_offset, 0] if lg is not None else None,
                    ffn_gamma=lg[b_offset, 1] if lg is not None else None,
                )

            beta = torch.sigmoid(self.loop_beta[r])
            x = (1.0 - beta) * x_prev + beta * x_r

            if all_loop_logits is not None and r < R - 1:
                all_loop_logits.append(self._coda_logits(x, kv1, v0))

        # B5 coda (reuses KV_1)
        x_out, _, _ = self.blocks[5](
            x, self.rope_cos, self.rope_sin,
            shared_kv=kv1 if cfg.use_yoco else None, v0=v0, use_canon=True,
        )
        logits = self._lm_logits(x_out)
        if all_loop_logits is not None:
            all_loop_logits.append(logits)

        loss = (
            F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=ignore_index)
            if targets is not None
            else None
        )
        if return_all_loops:
            return logits, loss, all_loop_logits
        return logits, loss

    def param_breakdown(self) -> dict[str, int]:
        engram_emb = 0
        engram_proj = 0
        core = 0
        for name, p in self.named_parameters():
            if name == "engram.table.weight":
                engram_emb += p.numel()
            elif name.startswith("engram."):
                engram_proj += p.numel()
            else:
                core += p.numel()
        return {
            "core_params": core,
            "engram_proj_params": engram_proj,
            "active_total": core + engram_proj,
            "engram_table_params": engram_emb,
        }

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 80,
        temperature: float = 0.0,
        top_k: int = 20,
        loops: Optional[int] = None,
        stop_token: int = EOS_ID,
        engram_knockout: bool = False,
        rep_window: int = 32,
        rep_penalty: float = 0.0,
        pen_exempt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.eval()
        R = self.cfg.default_loops if loops is None else loops
        gen_start = idx.size(1)
        exempt = pen_exempt.to(idx.device) if pen_exempt is not None else None
        for _ in range(max_new_tokens):
            cond = idx[:, -self.cfg.ctx_len :]
            logits, _ = self(cond, loops=R, engram_knockout=engram_knockout)
            next_logits = logits[:, -1, :].float()
            if rep_penalty > 0.0 and idx.size(1) > gen_start:
                win_lo = max(gen_start, idx.size(1) - rep_window)
                recent = idx[:, win_lo:]
                for b in range(idx.size(0)):
                    uniq = torch.unique(recent[b])
                    if exempt is not None:
                        uniq = uniq[~exempt[uniq]]
                    if uniq.numel() > 0:
                        next_logits[b, uniq] -= rep_penalty
            if temperature <= 0.0:
                next_tok = next_logits.argmax(dim=-1, keepdim=True)
            else:
                scaled = next_logits / temperature
                if 0 < top_k < scaled.size(-1):
                    v, _ = torch.topk(scaled, top_k, dim=-1)
                    scaled = scaled.masked_fill(scaled < v[:, -1:], float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
            if (next_tok == stop_token).all():
                break
        return idx
