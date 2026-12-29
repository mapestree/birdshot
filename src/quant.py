"""Quantization-Aware Training (QAT STE) primitives for Birdshot.

Supports three exact hardware-matched modes:
  - `bf16`:    Dense BF16 (Stage-0 Memory-Sculpting Teacher).
  - `ternary`: BitNet b1.58 per-tensor absmean ternary weights {-1, 0, +1}
               + per-token INT8 activations (matches v4-ternary 2-bit __dp4a & m16n8k32 MMA).
  - `nvfp4`:   Blackwell-native NVFP4 E2M1 weights & activations with per-16 E4M3 block scales
               + FP32 tensor scale (matches sm_120 m16n8k64.f32.e2m1.e2m1.ue4m3 MMA).
  - `nvfp4_w4a16`: Optional ablation — NVFP4 weights with unquantized BF16 activations.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NVFP4_BLOCK_SIZE = 16
NVFP4_E2M1_MAX = 6.0
NVFP4_E4M3_MAX = 448.0


def quantize_weight_ternary_ste(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """BitNet b1.58 per-tensor absmean ternary STE."""
    scale = w.detach().float().abs().mean().clamp(min=1e-5)
    w_q = (w.float() / scale).round().clamp(-1.0, 1.0)
    w_deq = (w_q * scale).to(w.dtype)
    w_ste = w + (w_deq - w).detach()
    return w_ste, w_q


def quantize_act_int8_ste(x: torch.Tensor) -> torch.Tensor:
    """Per-token symmetric INT8 activation STE ([-127, +127])."""
    xf = x.float()
    scale = xf.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
    x_q = (xf / scale).round().clamp(-127.0, 127.0)
    x_deq = (x_q * scale).to(x.dtype)
    return x + (x_deq - x).detach()


def quantize_unit_int8_ste(w: torch.Tensor) -> torch.Tensor:
    """Hard [-1, +1] clamp + scale-free INT8 STE for 256 MiB Engram cartridge rows."""
    wc = w.clamp(-1.0, 1.0)
    wq = (wc * 127.0).round() / 127.0
    return wc + (wq - wc).detach()


def _quantize_e2m1_magnitude(v_abs: torch.Tensor) -> torch.Tensor:
    """Map non-negative values in [0, 6] to nearest E2M1 level {0, 0.5, 1, 1.5, 2, 3, 4, 6}.

    Midpoints: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0 (tie-to-even matches IEEE/FP4 rounding).
    """
    q = torch.zeros_like(v_abs)
    q = torch.where(v_abs >= 0.25, 0.5, q)
    q = torch.where(v_abs >= 0.75, 1.0, q)
    q = torch.where(v_abs >= 1.25, 1.5, q)
    q = torch.where(v_abs >= 1.75, 2.0, q)
    q = torch.where(v_abs >= 2.50, 3.0, q)
    q = torch.where(v_abs >= 3.50, 4.0, q)
    q = torch.where(v_abs >= 5.00, 6.0, q)
    return q


def quantize_nvfp4_ste(x: torch.Tensor, block_size: int = NVFP4_BLOCK_SIZE) -> torch.Tensor:
    """Blackwell-native NVFP4 QAT STE: 1x16 E2M1 blocks + UE4M3 block scale + FP32 tensor scale.

    Quantizes along the last dimension (reduction dim K for both weights [N, K] and activations [..., K]).
    """
    orig_shape = x.shape
    k = orig_shape[-1]
    assert k % block_size == 0, f"NVFP4 requires last dim multiple of {block_size}, got {k}"

    xf = x.float()
    # 1. Global FP32 tensor scale so all block scales fit cleanly in UE4M3 [0, 448.0]
    amax_global = xf.detach().abs().amax().clamp(min=1e-12)
    s_tensor = amax_global / (NVFP4_E2M1_MAX * NVFP4_E4M3_MAX)

    # 2. Per-16-element UE4M3 block scale
    xb = xf.reshape(-1, k // block_size, block_size)
    blk_amax = xb.detach().abs().amax(dim=-1, keepdim=True)
    s_blk_raw = (blk_amax / (NVFP4_E2M1_MAX * s_tensor)).clamp(min=0.0, max=NVFP4_E4M3_MAX)
    s_blk_fp8 = s_blk_raw.to(torch.float8_e4m3fn).float()
    s_eff = (s_blk_fp8 * s_tensor).clamp(min=1e-12)

    # 3. Quantize to signed E2M1 grid {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}
    v = xb / s_eff
    q_mag = _quantize_e2m1_magnitude(v.abs())
    q_val = torch.copysign(q_mag, v)
    x_deq = (q_val * s_eff).reshape(orig_shape).to(x.dtype)
    return x + (x_deq - x).detach()


def quantize_nvfp4_pack(w: torch.Tensor, block_size: int = NVFP4_BLOCK_SIZE) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Pack a 2D weight tensor [N, K] into exact Blackwell NVFP4 format for v4-nvfp4 CUDA export.

    Returns:
      - codes_u8: [N, K // 2] uint8 (2 x 4-bit E2M1 nibbles per byte: low=even, high=odd)
      - scales_fp8: [N, K // 16] float8_e4m3fn block scales
      - s_tensor: float32 global tensor scale
    """
    assert w.ndim == 2 and w.size(1) % block_size == 0
    wf = w.detach().float()
    n, k = wf.shape
    amax_global = wf.abs().amax().clamp(min=1e-12)
    s_tensor = float((amax_global / (NVFP4_E2M1_MAX * NVFP4_E4M3_MAX)).item())

    wb = wf.reshape(n, k // block_size, block_size)
    blk_amax = wb.abs().amax(dim=-1, keepdim=True)
    s_blk_fp8 = (blk_amax / (NVFP4_E2M1_MAX * s_tensor)).clamp(min=0.0, max=NVFP4_E4M3_MAX).to(torch.float8_e4m3fn)
    s_eff = (s_blk_fp8.float() * s_tensor).clamp(min=1e-12)

    v = wb / s_eff
    va = v.abs()
    # E2M1 3-bit magnitude encoding: 0->0, 0.5->1, 1.0->2, 1.5->3, 2.0->4, 3.0->5, 4.0->6, 6.0->7
    mag_code = torch.zeros_like(va, dtype=torch.uint8)
    mag_code = torch.where(va >= 0.25, torch.tensor(1, dtype=torch.uint8, device=w.device), mag_code)
    mag_code = torch.where(va >= 0.75, torch.tensor(2, dtype=torch.uint8, device=w.device), mag_code)
    mag_code = torch.where(va >= 1.25, torch.tensor(3, dtype=torch.uint8, device=w.device), mag_code)
    mag_code = torch.where(va >= 1.75, torch.tensor(4, dtype=torch.uint8, device=w.device), mag_code)
    mag_code = torch.where(va >= 2.50, torch.tensor(5, dtype=torch.uint8, device=w.device), mag_code)
    mag_code = torch.where(va >= 3.50, torch.tensor(6, dtype=torch.uint8, device=w.device), mag_code)
    mag_code = torch.where(va >= 5.00, torch.tensor(7, dtype=torch.uint8, device=w.device), mag_code)

    sign_bit = (v < 0).to(torch.uint8) << 3
    # Keep -0 as +0
    nibbles = torch.where(mag_code == 0, torch.zeros_like(mag_code), sign_bit | mag_code).reshape(n, k)
    packed = (nibbles[:, 0::2] & 0x0F) | ((nibbles[:, 1::2] & 0x0F) << 4)
    return packed.contiguous(), s_blk_fp8.squeeze(-1).contiguous(), s_tensor


class QuantLinear(nn.Module):
    """Unified linear layer supporting bf16, ternary (BitNet b1.58), nvfp4 (W4A4), and nvfp4_w4a16."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        quant_mode: str = "ternary",
        bias: bool = False,
    ):
        super().__init__()
        assert quant_mode in ("bf16", "ternary", "nvfp4", "nvfp4_w4a16"), f"Unknown quant_mode={quant_mode!r}"
        self.in_features = in_features
        self.out_features = out_features
        self.quant_mode = quant_mode
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant_mode == "bf16":
            return F.linear(x, self.weight, self.bias)
        if self.quant_mode == "ternary":
            xq = quantize_act_int8_ste(x)
            w_ste, _ = quantize_weight_ternary_ste(self.weight)
            return F.linear(xq, w_ste, self.bias)
        if self.quant_mode == "nvfp4":
            xq = quantize_nvfp4_ste(x)
            w_ste = quantize_nvfp4_ste(self.weight)
            return F.linear(xq, w_ste, self.bias)
        if self.quant_mode == "nvfp4_w4a16":
            w_ste = quantize_nvfp4_ste(self.weight)
            return F.linear(x, w_ste, self.bias)
        raise RuntimeError(f"Unhandled quant_mode={self.quant_mode!r}")
