"""Phase 5 Stage 5.2 — Engram Cartridge Algebra & Sparsity-Protected Composition (H12).

Tests whether independently sculpted Engram deltas compose linearly on a 100% frozen 18.42M NVFP4
core WITHOUT retraining, and whether cross-domain interference shrinks monotonically as Engram
table capacity grows from 64 MiB -> 256 MiB -> 1 GiB:

For each size M in {64, 256, 1024} MiB:
  1. Load Stage 5.1's trained base cartridge W_0 (`checkpoints/phase5_engram_<M>m/engram_<M>m.bin`).
  2. Sculpt specialist A (Kiwix Wikipedia, 80M tok) -> W_wiki, delta_wiki = W_wiki - W_0.
  3. Sculpt specialist B (SFT / Code / Math, 80M tok) -> W_code, delta_code = W_code - W_0.
  4. Measure exact row collision overlap & cosine interference between delta_wiki and delta_code.
  5. Evaluate pure zero-retraining Cartridge Algebra on held-out FineWeb, Kiwix, and SFT/Code:
       - Base (W_0), Specialist Wiki (W_wiki), Specialist Code (W_code)
       - Linear Multi-Skill Addition: W_0 + alpha * delta_wiki + beta * delta_code
         for (alpha, beta) in [(1.0, 1.0), (0.85, 0.85), (0.7, 0.7), (0.5, 0.5)]
       - Unlearning / Subtraction: W_0 - gamma * delta_code for gamma in [0.5, 1.0]
       - Quantified Retention Ratio: fraction of BOTH specialists' NLL gains preserved simultaneously!
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from csrc.export_birdshot import CARTRIDGE_MAGIC, FORMAT_VERSION  # noqa: E402
from evals.eval_checkpoint import load_checkpoint_model  # noqa: E402
from evals.harness import eval_val_nll  # noqa: E402
from src.model import ENGRAM_TABLES_BY_MB  # noqa: E402
from src.tokenizer import PAD_ID  # noqa: E402


def load_cartridge_into_model(model, cart_path: Path, engram_mb: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Load an exported INT8 Engram cartridge into model.engram (as FP32 master weights in [-1, 1])."""
    tables = ENGRAM_TABLES_BY_MB[engram_mb]
    model.cfg.engram_tables = tables
    model.cfg.engram_dropout = 0.0
    offsets = []
    cur = 0
    for _, _, n_rows in tables:
        offsets.append(cur)
        cur += n_rows
    model.engram.total_rows = cur
    model.engram.table_offsets = torch.tensor(offsets, dtype=torch.long, device=device)

    with open(cart_path, "rb") as f:
        magic = f.read(8)
        assert magic == CARTRIDGE_MAGIC, f"Bad cartridge magic {magic!r}"
        ver = struct.unpack("<I", f.read(4))[0]
        assert ver == FORMAT_VERSION
        eff_scales = struct.unpack("<12f", f.read(48))
        raw_i8 = np.fromfile(f, dtype=np.int8)
    assert raw_i8.size == cur * 64, f"Expected {cur*64} int8 bytes, got {raw_i8.size}"

    w_fp32 = torch.from_numpy(raw_i8.reshape(cur, 64).astype(np.float32) / 127.0)
    raw_scales = torch.tensor([s * 127.0 * math.sqrt(6.0) for s in eff_scales], dtype=torch.float32)

    model.engram.table = nn.Embedding(cur, 64, sparse=True, device=device)
    with torch.no_grad():
        model.engram.table.weight.copy_(w_fp32.to(device))
        model.engram.table_scales.copy_(raw_scales.to(device))
    model.engram.table.weight.requires_grad_(True)
    model.engram.table_scales.requires_grad_(False)
    return w_fp32.clone(), raw_scales.clone()


def load_uint16_stream(paths: list[Path]) -> np.ndarray:
    arrs = [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
    return np.concatenate([np.asarray(a, dtype=np.uint16) for a in arrs]) if len(arrs) > 1 else arrs[0]


def sculpt_specialist(
    model,
    w0_cpu: torch.Tensor,
    token_stream: np.ndarray,
    tokens_budget: int = 80_000_000,
    batch_size: int = 32,
    ctx_len: int = 1024,
    lr: float = 3e-3,
    seed: int = 101,
    device: torch.device = torch.device("cuda:0"),
) -> torch.Tensor:
    """Sculpt ONLY the Engram table from W_0 on a target domain stream; return CPU delta (W - W_0)."""
    with torch.no_grad():
        model.engram.table.weight.copy_(w0_cpu.to(device))
    opt = torch.optim.SparseAdam([model.engram.table.weight], lr=lr, betas=(0.9, 0.99))
    rng = np.random.default_rng(seed)
    n_tok = len(token_stream)
    steps = max(1, tokens_budget // (batch_size * ctx_len))
    model.train()
    for step in range(steps):
        lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(steps, 1)))
        for pg in opt.param_groups:
            pg["lr"] = lr * lr_mult
        offs = rng.integers(0, n_tok - ctx_len - 1, size=batch_size)
        xs = np.stack([token_stream[o : o + ctx_len + 1] for o in offs]).astype(np.int64)
        bx = torch.from_numpy(xs[:, :-1]).to(device, non_blocking=True)
        by = torch.from_numpy(xs[:, 1:]).to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(bx, loops=2, targets=by, ignore_index=PAD_ID)
        loss.backward()
        opt.step()
        model.engram.clamp_table_()

    w_new_cpu = model.engram.table.weight.detach().cpu().clone()
    opt.state.clear()
    torch.cuda.empty_cache()
    return w_new_cpu - w0_cpu


@torch.no_grad()
def eval_three_domains(
    model,
    w_cpu: torch.Tensor,
    fw_val: Path,
    kw_val: Path,
    sft_val: Path,
    device: torch.device,
    max_tokens: int = 524_288,
) -> dict[str, dict[str, float]]:
    model.engram.table.weight.copy_(w_cpu.clamp(-1.0, 1.0).to(device))
    model.eval()
    fw = eval_val_nll(model, fw_val, ctx_len=1024, max_tokens=max_tokens, batch_size=16, loops_list=(2,), engram_modes=(True,), device=device)["runs"]["engram_on_R2"]
    kw = eval_val_nll(model, kw_val, ctx_len=1024, max_tokens=max_tokens, batch_size=16, loops_list=(2,), engram_modes=(True,), device=device)["runs"]["engram_on_R2"]
    sc = eval_val_nll(model, sft_val, ctx_len=1024, max_tokens=max_tokens, batch_size=16, loops_list=(2,), engram_modes=(True,), device=device)["runs"]["engram_on_R2"]
    return {
        "fineweb": {"nll": round(fw["nll"], 5), "ppl": round(fw["ppl"], 3)},
        "kiwix": {"nll": round(kw["nll"], 5), "ppl": round(kw["ppl"], 3)},
        "sft_code": {"nll": round(sc["nll"], 5), "ppl": round(sc["ppl"], 3)},
    }


def compute_interference_stats(d_a: torch.Tensor, d_b: torch.Tensor, eps: float = 1e-4) -> dict[str, float]:
    """Measure exact row overlap & cosine interference between two independently sculpted deltas."""
    n_a = d_a.norm(dim=-1)
    n_b = d_b.norm(dim=-1)
    act_a = n_a > eps
    act_b = n_b > eps
    both = act_a & act_b
    union = act_a | act_b
    n_both = int(both.sum().item())
    n_union = int(union.sum().item())
    jaccard = n_both / max(n_union, 1)
    pct_a_collided = n_both / max(int(act_a.sum().item()), 1)
    pct_b_collided = n_both / max(int(act_b.sum().item()), 1)
    if n_both > 0:
        va = d_a[both]
        vb = d_b[both]
        cos = F.cosine_similarity(va, vb, dim=-1)
        mean_cos = float(cos.mean().item())
        mean_abs_cos = float(cos.abs().mean().item())
    else:
        mean_cos, mean_abs_cos = 0.0, 0.0
    return {
        "active_rows_wiki": int(act_a.sum().item()),
        "active_rows_code": int(act_b.sum().item()),
        "colliding_rows": n_both,
        "jaccard_overlap_pct": round(100.0 * jaccard, 2),
        "wiki_rows_colliding_pct": round(100.0 * pct_a_collided, 2),
        "code_rows_colliding_pct": round(100.0 * pct_b_collided, 2),
        "shared_row_mean_cos": round(mean_cos, 4),
        "shared_row_mean_abs_cos": round(mean_abs_cos, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 5 Stage 5.2 — Engram Cartridge Algebra (64M vs 256M vs 1G)")
    parser.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/stage1e_nvfp4_l2_20m_256m/best.pt"))
    parser.add_argument("--sizes-mb", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--sculpt-tokens", type=int, default=80_000_000)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--out-json", type=Path, default=Path("var/evals/phase5_cartridge_algebra.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    model, _ = load_checkpoint_model(args.base_ckpt, device)
    for p in model.parameters():
        p.requires_grad_(False)

    fw_val = REPO_ROOT / "data" / "shards" / "fineweb_edu" / "val.bin"
    kw_val = REPO_ROOT / "data" / "shards" / "kiwix_wiki" / "val.bin"
    sft_val = REPO_ROOT / "data" / "sft" / "val_tokens.bin"

    kw_shards = sorted((REPO_ROOT / "data" / "shards" / "kiwix_wiki").glob("train_*.bin"))
    kw_stream = load_uint16_stream(kw_shards)
    sft_stream = np.memmap(REPO_ROOT / "data" / "sft" / "train_tokens.bin", dtype=np.uint16, mode="r")

    results_by_size: dict[str, Any] = {}
    for emb in args.sizes_mb:
        ts0 = time.perf_counter()
        cart_p = REPO_ROOT / "checkpoints" / f"phase5_engram_{emb}m" / f"engram_{emb}m.bin"
        assert cart_p.exists(), f"Missing Stage 5.1 cartridge: {cart_p}"
        print(f"\n=== [algebra] E={emb} MiB (base={cart_p}) ===", flush=True)
        w0_cpu, _ = load_cartridge_into_model(model, cart_p, emb, device)

        res_base = eval_three_domains(model, w0_cpu, fw_val, kw_val, sft_val, device)
        print(f"  base     : FW={res_base['fineweb']['ppl']:.2f} | Kiwix={res_base['kiwix']['ppl']:.2f} | SFT/Code={res_base['sft_code']['ppl']:.2f}", flush=True)

        d_wiki = sculpt_specialist(model, w0_cpu, kw_stream, tokens_budget=args.sculpt_tokens, lr=args.lr, seed=101, device=device)
        d_code = sculpt_specialist(model, w0_cpu, sft_stream, tokens_budget=args.sculpt_tokens, lr=args.lr, seed=202, device=device)

        interf = compute_interference_stats(d_wiki, d_code)
        print(f"  collision: {interf}", flush=True)

        res_wiki = eval_three_domains(model, w0_cpu + d_wiki, fw_val, kw_val, sft_val, device)
        res_code = eval_three_domains(model, w0_cpu + d_code, fw_val, kw_val, sft_val, device)
        print(f"  spec_wiki: FW={res_wiki['fineweb']['ppl']:.2f} | Kiwix={res_wiki['kiwix']['ppl']:.2f} | SFT/Code={res_wiki['sft_code']['ppl']:.2f}", flush=True)
        print(f"  spec_code: FW={res_code['fineweb']['ppl']:.2f} | Kiwix={res_code['kiwix']['ppl']:.2f} | SFT/Code={res_code['sft_code']['ppl']:.2f}", flush=True)

        gain_wiki_solo = res_base["kiwix"]["nll"] - res_wiki["kiwix"]["nll"]
        gain_code_solo = res_base["sft_code"]["nll"] - res_code["sft_code"]["nll"]

        merges = []
        for alpha, beta in [(1.0, 1.0), (0.85, 0.85), (0.7, 0.7), (0.5, 0.5)]:
            r_m = eval_three_domains(model, w0_cpu + alpha * d_wiki + beta * d_code, fw_val, kw_val, sft_val, device)
            gw = res_base["kiwix"]["nll"] - r_m["kiwix"]["nll"]
            gc = res_base["sft_code"]["nll"] - r_m["sft_code"]["nll"]
            ret_w = gw / max(gain_wiki_solo, 1e-6)
            ret_c = gc / max(gain_code_solo, 1e-6)
            row = {
                "alpha_wiki": alpha, "beta_code": beta, "metrics": r_m,
                "wiki_gain_retained_pct": round(100.0 * ret_w, 1),
                "code_gain_retained_pct": round(100.0 * ret_c, 1),
                "mean_gain_retained_pct": round(50.0 * (ret_w + ret_c), 1),
            }
            merges.append(row)
            print(
                f"  merge({alpha:.2f},{beta:.2f}): FW={r_m['fineweb']['ppl']:.2f} | Kiwix={r_m['kiwix']['ppl']:.2f} ({row['wiki_gain_retained_pct']:.1f}% ret) | "
                f"SFT/Code={r_m['sft_code']['ppl']:.2f} ({row['code_gain_retained_pct']:.1f}% ret)",
                flush=True,
            )

        unlearns = []
        for gamma in (0.5, 1.0):
            r_u = eval_three_domains(model, w0_cpu - gamma * d_code, fw_val, kw_val, sft_val, device)
            row = {
                "gamma_sub_code": gamma, "metrics": r_u,
                "delta_nll_sft_code": round(r_u["sft_code"]["nll"] - res_base["sft_code"]["nll"], 5),
                "delta_nll_kiwix": round(r_u["kiwix"]["nll"] - res_base["kiwix"]["nll"], 5),
                "delta_nll_fineweb": round(r_u["fineweb"]["nll"] - res_base["fineweb"]["nll"], 5),
            }
            unlearns.append(row)
            print(
                f"  sub_code(-{gamma:.1f}): SFT/Code={r_u['sft_code']['ppl']:.2f} ({row['delta_nll_sft_code']:+.4f} NLL) | "
                f"Kiwix={r_u['kiwix']['ppl']:.2f} ({row['delta_nll_kiwix']:+.4f}) | FW={r_u['fineweb']['ppl']:.2f} ({row['delta_nll_fineweb']:+.4f})",
                flush=True,
            )

        results_by_size[f"{emb}m"] = {
            "engram_mb": emb,
            "elapsed_s": round(time.perf_counter() - ts0, 2),
            "collision_stats": interf,
            "base": res_base,
            "specialist_wiki": res_wiki,
            "specialist_code": res_code,
            "solo_nll_gains": {"kiwix": round(gain_wiki_solo, 5), "sft_code": round(gain_code_solo, 5)},
            "linear_merges": merges,
            "unlearning_subtractions": unlearns,
        }
        del w0_cpu, d_wiki, d_code
        torch.cuda.empty_cache()

    report = {
        "core_ckpt": str(args.base_ckpt),
        "sculpt_tokens_per_domain": args.sculpt_tokens,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "by_size": results_by_size,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[algebra] DONE in {report['elapsed_s']:.1f}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
