"""CPU-only (0-GPU) unit tests for Birdshot Phase 2 binary exporter & compiled CUDA libraries.

Verifies:
  1. Exact byte-for-byte layout parity between csrc/export_birdshot.py and the C++ loaders in
     csrc/birdshot_ternary.cu and csrc/birdshot_nvfp4.cu (0 trailing bytes, exact magics).
  2. Exact 256.0 MiB (+ 60 B header) Engram cartridge binary format (`BSENG256`).
  3. NVFP4 nibble + UE4M3 block-scale round-trip == quantize_nvfp4_ste() (0.00 max error).
  4. Both compiled shared libraries (`libbirdshot_ternary.so`, `libbirdshot_nvfp4.so`) load
     cleanly via ctypes with all expected C symbols present.
"""

from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from csrc.engine import _load_library, detect_core_arm  # noqa: E402
from csrc.export_birdshot import (  # noqa: E402
    CARTRIDGE_MAGIC,
    CORE_MAGIC_NVFP4,
    CORE_MAGIC_TERNARY,
    export_cartridge,
    export_core,
)
from src.model import BirdshotModel, make_config  # noqa: E402
from src.quant import quantize_nvfp4_pack, quantize_nvfp4_ste  # noqa: E402


def _expected_quant_bytes(rows: int, cols: int, mode: str) -> int:
    if mode == "ternary":
        return rows * cols + 4
    if mode == "nvfp4":
        return rows * (cols // 2) + rows * (cols // 16) + 4
    raise ValueError(mode)


def _expected_core_bytes(mode: str) -> int:
    b = 8 + 4 + 4  # magic, ver, has_engram
    b += 4096 * 256 * 4 + _expected_quant_bytes(4096, 256, mode)  # tok_emb + lm_head
    b += 256 * 4 + 256 * 4 + 3 * 256 * 4  # final_norm, prelude_norm, loop_norm[3]
    b += (3 + 3 * 256 + 3 * 256 + 3 * 4 * 2 * 256) * 4  # loop scalars
    for blk in range(6):
        pkv = blk in (0, 2)
        b += 4  # produces_kv
        b += (256 + 256 + 4 * 256 + 4 * 256 + 32 + 32 + 256 + 1) * 4
        b += _expected_quant_bytes(256, 256, mode)  # wq
        b += _expected_quant_bytes(256, 256, mode)  # wo
        b += _expected_quant_bytes(768, 256, mode)  # w_up
        b += _expected_quant_bytes(256, 768, mode)  # w_down
        b += 768 * 4  # mid_norm
        if pkv:
            b += _expected_quant_bytes(64, 256, mode)  # wk
            b += _expected_quant_bytes(64, 256, mode)  # wv
    for _ in range(2):
        b += _expected_quant_bytes(256, 128, mode)  # w_ek
        b += _expected_quant_bytes(256, 128, mode)  # w_ev
        b += (256 + 256 + 1) * 4
    b += 4096 * 4 + 4096 + 4096  # canonical_id, is_word_start, pen_exempt
    return b


def test_nvfp4_pack_roundtrip() -> None:
    torch.manual_seed(0)
    w = torch.randn(256, 768) * 0.15
    packed, scales_fp8, s_tensor = quantize_nvfp4_pack(w)
    # Decode manually using E2M1 LUT
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    nibs = torch.stack([lo, hi], dim=-1).reshape(256, 768)
    mags = lut[(nibs & 7).long()]
    vals = torch.where((nibs & 8) != 0, -mags, mags)
    eff = scales_fp8.float().repeat_interleave(16, dim=1) * s_tensor
    recon = vals * eff
    ref = quantize_nvfp4_ste(w)
    max_err = float((recon - ref).abs().max().item())
    assert max_err == 0.0, f"NVFP4 pack/dequant mismatch: {max_err}"
    print(f"[PASS] NVFP4 pack <-> quantize_nvfp4_ste exact round-trip (max_err={max_err:.2e})")


def test_core_and_cartridge_export() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for variant, mode, magic in (
            ("student_ternary", "ternary", CORE_MAGIC_TERNARY),
            ("student_nvfp4", "nvfp4", CORE_MAGIC_NVFP4),
        ):
            cfg = make_config(variant)
            model = BirdshotModel(cfg)
            sd = model.state_dict()
            core_p = export_core(sd, cfg.__dict__, td_p / f"{mode}_core.bin")
            exp_sz = _expected_core_bytes(mode)
            act_sz = core_p.stat().st_size
            assert act_sz == exp_sz, f"{mode} core byte mismatch: got {act_sz}, expected {exp_sz}"
            assert detect_core_arm(core_p) == mode
            with open(core_p, "rb") as f:
                assert f.read(8) == magic
            print(f"[PASS] {mode:7s} core.bin exact layout: {act_sz:,} bytes ({act_sz / (1024**2):.2f} MiB)")

            if mode == "ternary":
                cart_p = export_cartridge(sd, td_p / "engram.bin")
                exp_cart = 8 + 4 + 12 * 4 + 4_194_304 * 64
                act_cart = cart_p.stat().st_size
                assert act_cart == exp_cart, f"Cartridge byte mismatch: got {act_cart}, expected {exp_cart}"
                with open(cart_p, "rb") as f:
                    assert f.read(8) == CARTRIDGE_MAGIC
                    ver = struct.unpack("<I", f.read(4))[0]
                    assert ver == 1
                print(f"[PASS] engram.bin exact layout: {act_cart:,} bytes ({act_cart / (1024**2):.2f} MiB)")


def test_shared_libs_load() -> None:
    import pytest

    for arm in ("ternary", "nvfp4"):
        try:
            lib, prefix = _load_library(arm)
        except FileNotFoundError as exc:
            pytest.skip(str(exc))
        for fn in ("create", "swap_engram", "generate", "destroy"):
            assert hasattr(lib, f"{prefix}_{fn}"), f"Missing symbol {prefix}_{fn}"
        if arm == "nvfp4":
            assert hasattr(lib, "birdshot_nvfp4_selftest_mma")
        print(f"[PASS] loaded libbirdshot_{arm}.so with all C API symbols")


if __name__ == "__main__":
    test_nvfp4_pack_roundtrip()
    test_core_and_cartridge_export()
    test_shared_libs_load()
    print("[ALL PASS] Phase 2 CPU unit tests succeeded!")
