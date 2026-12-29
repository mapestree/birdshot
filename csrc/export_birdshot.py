"""Export Birdshot PyTorch checkpoints into separate `core.bin` (~4–5 MiB) and hot-swappable
`engram_<name>.bin` (256.0 MiB exact) binary files for the v4 Blackwell CUDA engines.

Supports both quantization arms:
  - `ternary` -> magic `BSV4TERN` (int8 {-1, 0, +1} weights + f32 scale; CUDA loader packs 2-bit / MMA)
  - `nvfp4`   -> magic `BSV4FP4 ` (uint8 2xE2M1 packed nibbles + uint8 UE4M3 block-16 scales + f32 tensor scale)
  - Separate `engram.bin` -> magic `BSENG256` (eff_table_scales[12] + native int8[4,194,304, 64] = 256.0 MiB)

Usage:
    .venv/bin/python csrc/export_birdshot.py --ckpt checkpoints/stage1a_ternary/best.pt --out-dir var/exported/stage1a
"""

from __future__ import annotations

import argparse
import ctypes
import math
import struct
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.quant import quantize_nvfp4_pack  # noqa: E402
from src.tokenizer import build_pen_exempt_mask, load_engram_luts, load_tokenizer  # noqa: E402

CORE_MAGIC_TERNARY = b"BSV4TERN"
CORE_MAGIC_NVFP4 = b"BSV4FP4 "
CARTRIDGE_MAGIC = b"BSENG256"
FORMAT_VERSION = 1


def _raw_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    return ctypes.string_at(t.data_ptr(), t.numel() * t.element_size())


def _f32_bytes(t: torch.Tensor) -> bytes:
    return _raw_bytes(t.float())


def _u32_bytes(t: torch.Tensor) -> bytes:
    return _raw_bytes(t.to(torch.int32))


def _write_quant_matrix(f, w: torch.Tensor, quant_mode: str) -> None:
    w = w.detach().cpu().float()
    if quant_mode == "ternary":
        scale = float(w.abs().mean().clamp(min=1e-5).item())
        wq = (w / scale).round().clamp(-1.0, 1.0).to(torch.int8).contiguous()
        f.write(_raw_bytes(wq))
        f.write(struct.pack("<f", scale))
    elif quant_mode in ("nvfp4", "nvfp4_w4a16"):
        packed, scales_fp8, s_tensor = quantize_nvfp4_pack(w)
        # packed: [N, K//2] uint8; scales_fp8: [N, K//16] float8_e4m3fn (1 byte/scale); s_tensor: f32
        f.write(_raw_bytes(packed))
        f.write(_raw_bytes(scales_fp8.view(torch.uint8)))
        f.write(struct.pack("<f", s_tensor))
    else:
        raise ValueError(f"Unsupported export quant_mode: {quant_mode!r}")


def export_cartridge(sd: dict[str, torch.Tensor], out_path: Path) -> Path:
    """Export standalone 256.0 MiB INT8 Engram cartridge for <50 ms hot-swapping."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp")
    raw_scales = sd["engram.table_scales"].detach().cpu().float().clamp(min=1e-4)
    assert raw_scales.numel() == 12, f"Expected 12 table scales, got {raw_scales.numel()}"
    # Effective scale folds /127 (INT8 dequant) and /sqrt(6) (6 local heads, 6 long heads)
    inv_sqrt6 = 1.0 / math.sqrt(6.0)
    eff_scales = [float(raw_scales[i].item()) / 127.0 * inv_sqrt6 for i in range(12)]

    tbl = sd["engram.table.weight"].detach().cpu()
    if tbl.dtype != torch.int8:
        tbl = (tbl.float().clamp(-1.0, 1.0) * 127.0).round().clamp(-127.0, 127.0).to(torch.int8)
    assert tbl.ndim == 2 and tbl.shape[1] == 64 and tbl.shape[0] in (
        1_048_576, 4_194_304, 16_777_216, 33_554_432, 67_108_864,
    ), f"Unexpected Engram shape {tuple(tbl.shape)}"

    with open(tmp, "wb") as f:
        f.write(CARTRIDGE_MAGIC)
        f.write(struct.pack("<I", FORMAT_VERSION))
        f.write(struct.pack("<12f", *eff_scales))
        f.write(_raw_bytes(tbl))
    tmp.replace(out_path)
    return out_path


def export_core(
    sd: dict[str, torch.Tensor],
    cfg: dict,
    out_path: Path,
    tok_path: Path | None = None,
) -> Path:
    """Export compact Birdshot core binary (separate from the 256 MiB Engram cartridge)."""
    quant_mode = cfg["quant_mode"]
    dim = int(cfg["dim"])
    ffn_hidden = int(cfg["ffn_hidden"])
    assert quant_mode in ("ternary", "nvfp4", "nvfp4_w4a16"), f"Unsupported core quant_mode={quant_mode!r}"
    assert cfg["vocab_size"] == 4096 and dim % 64 == 0 and ffn_hidden % 64 == 0
    assert cfg["n_unique_blocks"] == 6 and cfg["max_loops"] == 3

    magic = CORE_MAGIC_TERNARY if quant_mode == "ternary" else CORE_MAGIC_NVFP4
    tok = load_tokenizer(tok_path)
    pen_exempt = torch.tensor(build_pen_exempt_mask(tok), dtype=torch.uint8)
    has_engram = bool(cfg.get("use_engram", True)) and ("engram.canonical_id" in sd)

    if has_engram:
        canon_id = sd["engram.canonical_id"].detach().cpu()
        word_start = sd["engram.is_word_start"].detach().cpu().to(torch.uint8)
    else:
        cid_list, ws_list = load_engram_luts()
        canon_id = torch.tensor(cid_list, dtype=torch.int32)
        word_start = torch.tensor(ws_list, dtype=torch.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp")
    with open(tmp, "wb") as f:
        f.write(magic)
        f.write(struct.pack("<I", FORMAT_VERSION))
        f.write(struct.pack("<I", 1 if has_engram else 0))

        # 1. tok_emb (fp32 [4096, 256]) + quantized tied lm_head [4096, 256]
        f.write(_f32_bytes(sd["tok_emb.weight"]))
        lm_w = sd["lm_head.weight"] if "lm_head.weight" in sd else sd["tok_emb.weight"]
        _write_quant_matrix(f, lm_w, quant_mode)

        # 2. final_norm [256], prelude_norm [256], loop_norm[3][256]
        f.write(_f32_bytes(sd["final_norm.weight"]))
        f.write(_f32_bytes(sd["prelude_norm.weight"]))
        for r in range(3):
            f.write(_f32_bytes(sd[f"loop_norm.{r}.weight"]))

        # 3. loop scalars: sigmoid(loop_beta[3]), loop_inj_alpha[3,256], loop_emb[3,256], loop_gamma[3,4,2,256]
        f.write(_f32_bytes(torch.sigmoid(sd["loop_beta"].float())))
        f.write(_f32_bytes(sd["loop_inj_alpha"]))
        f.write(_f32_bytes(sd["loop_emb"]))
        f.write(_f32_bytes(sd["loop_gamma"]))

        # 4. 6 Blocks (B0 prelude, B1..B4 looped core, B5 coda)
        for b in range(6):
            p = f"blocks.{b}"
            produces_kv = 1 if b in (0, 2) else 0
            f.write(struct.pack("<I", produces_kv))
            f.write(_f32_bytes(sd[f"{p}.attn_norm.weight"]))
            f.write(_f32_bytes(sd[f"{p}.ffn_norm.weight"]))
            # Canon conv1d [256, 1, 4] -> transposed [4, 256] for coalesced per-dim access
            ca = sd[f"{p}.canon_attn.conv.weight"].squeeze(1).t().contiguous()
            cf = sd[f"{p}.canon_ffn.conv.weight"].squeeze(1).t().contiguous()
            f.write(_f32_bytes(ca))
            f.write(_f32_bytes(cf))
            f.write(_f32_bytes(sd[f"{p}.attn.q_norm.weight"]))
            f.write(_f32_bytes(sd[f"{p}.attn.k_norm.weight"]))
            f.write(_f32_bytes(sd[f"{p}.attn.wo_norm.weight"]))
            v_lam = float(torch.sigmoid(sd[f"{p}.attn.v_res_lambda"].float()).item()) if f"{p}.attn.v_res_lambda" in sd else 0.5
            f.write(struct.pack("<f", v_lam))

            for wname in ("attn.wq.weight", "attn.wo.weight", "ffn.w_up.weight", "ffn.w_down.weight"):
                _write_quant_matrix(f, sd[f"{p}.{wname}"], quant_mode)
            f.write(_f32_bytes(sd[f"{p}.ffn.mid_norm.weight"]))
            if produces_kv:
                for wname in ("attn.wk.weight", "attn.wv.weight"):
                    _write_quant_matrix(f, sd[f"{p}.{wname}"], quant_mode)

        # 5. Engram injectors (sites 0 and 2): w_ek [256, 128], w_ev [256, 128], k_norm [256], q_norm [256], out_scale
        for site in (0, 2):
            p = f"engram.injectors.{site}"
            if has_engram and f"{p}.w_ek.weight" in sd:
                _write_quant_matrix(f, sd[f"{p}.w_ek.weight"], quant_mode)
                _write_quant_matrix(f, sd[f"{p}.w_ev.weight"], quant_mode)
                f.write(_f32_bytes(sd[f"{p}.k_norm.weight"]))
                f.write(_f32_bytes(sd[f"{p}.q_norm.weight"]))
                f.write(struct.pack("<f", float(sd[f"{p}.out_scale"].float().item())))
            else:
                z = torch.zeros((dim, 128))
                _write_quant_matrix(f, z, quant_mode)
                _write_quant_matrix(f, z, quant_mode)
                f.write(_f32_bytes(torch.ones(dim)))
                f.write(_f32_bytes(torch.ones(dim)))
                f.write(struct.pack("<f", 0.0))

        # 6. Metadata: canonical_id[4096] (u32), is_word_start[4096] (u8), pen_exempt[4096] (u8)
        f.write(_u32_bytes(canon_id))
        f.write(_raw_bytes(word_start))
        f.write(_raw_bytes(pen_exempt))

    tmp.replace(out_path)
    return out_path


def export_checkpoint(ckpt_path: Path, out_dir: Path, cartridge_name: str = "engram_default.bin") -> tuple[Path, Path | None]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("._orig_mod.", "."): v for k, v in ckpt["model"].items()}
    cfg = dict(ckpt["config"])
    core_path = export_core(sd, cfg, out_dir / "core.bin")
    cart_path = None
    if cfg.get("use_engram", True) and "engram.table.weight" in sd:
        cart_path = export_cartridge(sd, out_dir / cartridge_name)
    return core_path, cart_path


def main():
    parser = argparse.ArgumentParser(description="Export Birdshot checkpoint to v4 CUDA core.bin + engram cartridge")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cartridge-name", default="engram_default.bin")
    args = parser.parse_args()

    core_p, cart_p = export_checkpoint(args.ckpt, args.out_dir, args.cartridge_name)
    print(f"[export] core: {core_p} ({core_p.stat().st_size / (1024**2):.2f} MiB)")
    if cart_p is not None:
        print(f"[export] cartridge: {cart_p} ({cart_p.stat().st_size / (1024**2):.2f} MiB)")


if __name__ == "__main__":
    main()
