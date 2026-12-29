"""Phase 3 App 3 — Hot-Swappable 256.0 MiB Domain Engram Cartridges on a Frozen 4.42M Core.

Freezes ALL 4.42M core weights of a trained Birdshot checkpoint (e.g. Stage 1B NVFP4) and sculpts
specialized 256.0 MiB INT8 Engram cartridges (`engram_kiwix.bin` on Kiwix Wikipedia and
`engram_sft_code.bin` on SFT/code/math) using only SparseAdam on the 256 MiB table + table_scales.

Then evaluates the IDENTICAL frozen 4.42M core with each cartridge (General vs Kiwix vs SFT/Code vs OFF)
and measures live `<50 ms` pinned-DMA hot-swap latency on the v4 Blackwell CUDA engine!
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from csrc.engine import BirdshotEngine  # noqa: E402
from csrc.export_birdshot import export_cartridge, export_core  # noqa: E402
from evals.eval_checkpoint import load_checkpoint_model  # noqa: E402
from evals.harness import eval_paraphrase_suite, eval_val_nll  # noqa: E402
from src.tokenizer import PAD_ID, load_tokenizer  # noqa: E402


def sculpt_cartridge(
    base_ckpt: Path,
    shard_dir: Path,
    out_cart_path: Path,
    train_tokens: int,
    batch_size: int = 32,
    ctx_len: int = 1024,
    engram_lr: float = 1e-2,
    reset_table: bool = False,
    device: torch.device = torch.device("cuda:0"),
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Freeze all 4.42M core weights and train ONLY the 256 MiB Engram table on a target domain."""
    model, _ = load_checkpoint_model(base_ckpt, device)
    assert model.engram is not None
    # Re-enable sparse embedding for fast SparseAdam sculpting
    old_w = model.engram.table.weight.detach().clone()
    model.engram.table = torch.nn.Embedding(
        model.engram.total_rows, model.engram.engram_dim, sparse=True,
    ).to(device)
    with torch.no_grad():
        if reset_table:
            torch.nn.init.normal_(model.engram.table.weight, mean=0.0, std=0.05)
            model.engram.table.weight.clamp_(-1.0, 1.0)
        else:
            model.engram.table.weight.copy_(old_w)

    # Freeze EVERYTHING except engram.table.weight and engram.table_scales
    for p in model.parameters():
        p.requires_grad_(False)
    model.engram.table.weight.requires_grad_(True)
    model.engram.table_scales.requires_grad_(True)

    opt_sparse = torch.optim.SparseAdam([model.engram.table.weight], lr=engram_lr)
    opt_scales = torch.optim.AdamW([model.engram.table_scales], lr=3e-3, weight_decay=0.0)

    # Build contiguous stream from train_*.bin (excluding mask files) or train_tokens.bin
    shards = [p for p in sorted(shard_dir.glob("train_*.bin")) if "mask" not in p.name]
    if not shards:
        single = shard_dir / "train_tokens.bin"
        if not single.exists():
            single = shard_dir / "train.bin"
        assert single.exists(), f"No train shard found in {shard_dir}"
        shards = [single]
    memmaps = [np.memmap(p, dtype=np.uint16, mode="r") for p in shards]
    total_avail = sum(len(m) for m in memmaps)

    steps = max(1, train_tokens // (batch_size * ctx_len))
    rng = np.random.default_rng(20261228)
    model.train()
    t0 = time.perf_counter()
    loss_start = None
    loss_end = None

    for step in range(1, steps + 1):
        # Sample random contiguous slices from target domain
        xs = np.empty((batch_size, ctx_len + 1), dtype=np.int64)
        for i in range(batch_size):
            mm = memmaps[int(rng.integers(0, len(memmaps)))]
            off = int(rng.integers(0, len(mm) - ctx_len - 1))
            xs[i] = mm[off : off + ctx_len + 1]
        bx = torch.from_numpy(xs[:, :-1]).to(device, non_blocking=True)
        by = torch.from_numpy(xs[:, 1:]).to(device, non_blocking=True)

        opt_sparse.zero_grad(set_to_none=True)
        opt_scales.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(bx, loops=2, targets=by, ignore_index=PAD_ID)
        loss.backward()
        opt_sparse.step()
        opt_scales.step()
        model.engram.clamp_table_()

        lv = float(loss.item())
        if loss_start is None:
            loss_start = lv
        loss_end = lv
        if step % max(1, steps // 10) == 0 or step == steps:
            dt = time.perf_counter() - t0
            tok_s = (step * batch_size * ctx_len) / max(dt, 1e-6)
            print(
                f"[sculpt {out_cart_path.stem}] step {step:4d}/{steps} | ce={lv:.4f} (ppl={math.exp(min(lv,20)):.2f}) | {tok_s/1e3:.1f}K tok/s",
                flush=True,
            )

    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    export_cartridge(sd, out_cart_path)
    stats = {
        "cartridge": str(out_cart_path),
        "shard_dir": str(shard_dir),
        "avail_tokens": int(total_avail),
        "sculpt_tokens": int(steps * batch_size * ctx_len),
        "steps": steps,
        "reset_table": reset_table,
        "loss_start": round(loss_start or 0.0, 4),
        "loss_end": round(loss_end or 0.0, 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return sd, stats


@torch.no_grad()
def eval_sft_val_nll(model, sft_val_path: Path, device: torch.device, max_tokens: int = 524_288, engram_on: bool = True) -> dict[str, float]:
    """Evaluate NLL on data/sft/val.bin (paired tokens + assistant mask if present)."""
    arr = np.memmap(sft_val_path, dtype=np.uint16, mode="r")
    n_seqs = min(max_tokens // 1024, len(arr) // 1024)
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    bs = 16
    for i in range(0, n_seqs, bs):
        end = min(i + bs, n_seqs)
        chunk = np.asarray(arr[i * 1024 : end * 1024], dtype=np.int64).reshape(end - i, 1024)
        bx = torch.from_numpy(chunk[:, :-1]).to(device)
        by = torch.from_numpy(chunk[:, 1:]).to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model(bx, loops=2, engram_knockout=not engram_on)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), by.reshape(-1), ignore_index=PAD_ID, reduction="sum")
        valid = int((by != PAD_ID).sum().item())
        tot_loss += float(loss.item())
        tot_tok += valid
    nll = tot_loss / max(tot_tok, 1)
    return {"nll": round(nll, 5), "ppl": round(math.exp(min(nll, 20.0)), 3)}


def load_cartridge_bin_to_sd(cart_path: Path) -> dict[str, torch.Tensor]:
    """Load an exported BSENG256 cartridge .bin back into PyTorch engram tensors."""
    with open(cart_path, "rb") as f:
        magic = f.read(8)
        assert magic == b"BSENG256", f"Invalid magic {magic!r} in {cart_path}"
        ver = struct.unpack("<I", f.read(4))[0]
        assert ver == 1
        eff_scales = struct.unpack("<12f", f.read(48))
        raw_i8 = np.fromfile(f, dtype=np.int8, count=4_194_304 * 64).reshape(4_194_304, 64)
    raw_scales = torch.tensor([s * 127.0 * math.sqrt(6.0) for s in eff_scales], dtype=torch.float32)
    tbl = torch.from_numpy(raw_i8.copy()).float() / 127.0
    return {"engram.table.weight": tbl, "engram.table_scales": raw_scales}


def main():
    parser = argparse.ArgumentParser(description="Phase 3 App 3 — Frozen-Core Domain Cartridge Sculpting & Hot-Swap")
    parser.add_argument("--base-ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("var/cartridges"))
    parser.add_argument("--out-json", type=Path, default=Path("var/evals/app3_cartridges.json"))
    parser.add_argument("--kiwix-tokens", type=int, default=150_000_000)
    parser.add_argument("--sft-tokens", type=int, default=150_000_000)
    parser.add_argument("--eval-only", action="store_true", help="Reuse already sculpted .bin cartridges in --out-dir")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()

    # Export frozen core + general baseline cartridge
    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    base_sd = {k.replace("._orig_mod.", "."): v for k, v in ckpt["model"].items()}
    core_path = export_core(base_sd, dict(ckpt["config"]), args.out_dir / "frozen_core.bin")
    general_cart = export_cartridge(base_sd, args.out_dir / "engram_general.bin")

    kiwix_cart = args.out_dir / "engram_kiwix.bin"
    sft_cart = args.out_dir / "engram_sft_code.bin"
    if args.eval_only and kiwix_cart.exists() and sft_cart.exists():
        kiwix_sd = load_cartridge_bin_to_sd(kiwix_cart)
        sft_sd = load_cartridge_bin_to_sd(sft_cart)
        kiwix_stats = {"cartridge": str(kiwix_cart), "sculpt_tokens": args.kiwix_tokens, "reused_from_disk": True}
        sft_stats = {"cartridge": str(sft_cart), "sculpt_tokens": args.sft_tokens, "reused_from_disk": True}
    else:
        # 1. Sculpt pure Kiwix Wikipedia cartridge (from scratch on frozen 4.42M core!)
        kiwix_sd, kiwix_stats = sculpt_cartridge(
            args.base_ckpt, REPO_ROOT / "data/shards/kiwix_wiki", kiwix_cart,
            train_tokens=args.kiwix_tokens, reset_table=True, device=device,
        )
        # 2. Sculpt pure SFT/Code/Math cartridge (from scratch on frozen 4.42M core!)
        sft_sd, sft_stats = sculpt_cartridge(
            args.base_ckpt, REPO_ROOT / "data/sft", sft_cart,
            train_tokens=args.sft_tokens, reset_table=True, device=device,
        )

    # 3. Cross-domain evaluation matrix on the IDENTICAL frozen 4.42M core
    model, meta = load_checkpoint_model(args.base_ckpt, device)
    fw_val = REPO_ROOT / "data/shards/fineweb_edu/val.bin"
    kw_val = REPO_ROOT / "data/shards/kiwix_wiki/val.bin"
    sft_val = REPO_ROOT / "data/sft/val_tokens.bin"

    matrix: dict[str, Any] = {}
    configs = [
        ("engram_off", None, False),
        ("general", base_sd, True),
        ("kiwix_only", kiwix_sd, True),
        ("sft_code_only", sft_sd, True),
    ]
    for name, sd, eng_on in configs:
        if sd is not None:
            with torch.no_grad():
                model.engram.table.weight.copy_(sd["engram.table.weight"].to(device))
                model.engram.table_scales.copy_(sd["engram.table_scales"].to(device))
        fw = eval_val_nll(model, fw_val, device=device, max_tokens=1_000_000, loops_list=(2,), engram_modes=(eng_on,))
        kw = eval_val_nll(model, kw_val, device=device, max_tokens=1_000_000, loops_list=(2,), engram_modes=(eng_on,))
        rk = "engram_on_R2" if eng_on else "engram_off_R2"
        sf = eval_sft_val_nll(model, sft_val, device=device, engram_on=eng_on)
        para = eval_paraphrase_suite(model, tok, device=device, loops=2, engram_on=eng_on, mode="nll")
        matrix[name] = {
            "fineweb_ppl": fw["runs"][rk]["ppl"],
            "fineweb_nll": fw["runs"][rk]["nll"],
            "kiwix_ppl": kw["runs"][rk]["ppl"],
            "kiwix_nll": kw["runs"][rk]["nll"],
            "sft_code_ppl": sf["ppl"],
            "sft_code_nll": sf["nll"],
            "paraphrase_bpb": para["mean_bpb_overall"],
        }
        print(
            f"[app3 matrix] {name:14s} | FineWeb={matrix[name]['fineweb_ppl']:6.2f} | "
            f"Kiwix={matrix[name]['kiwix_ppl']:6.2f} | SFT/Code={matrix[name]['sft_code_ppl']:6.2f} | "
            f"Para={matrix[name]['paraphrase_bpb']:.3f} BPB",
            flush=True,
        )

    del model
    torch.cuda.empty_cache()

    # 4. Live v4 CUDA <50 ms hot-swap verification across all 3 cartridges on one engine instance
    swap_times: list[float] = []
    live_outputs: dict[str, str] = {}
    probe_prompt = "The theory of general relativity was published by"
    probe_ids = [tok.encode(probe_prompt).ids]
    with BirdshotEngine(core_path, general_cart, max_batch=32, device_id=0) as eng:
        for name, cpath in (("general", general_cart), ("kiwix_only", kiwix_cart), ("sft_code_only", sft_cart), ("general_2", general_cart), ("kiwix_2", kiwix_cart)):
            ms = eng.swap_engram(cpath)
            swap_times.append(ms)
            if name in ("general", "kiwix_only", "sft_code_only"):
                outs, _ = eng.generate(probe_ids, max_new_tokens=32, loops=2, engram_on=True, stop_token=-1, temperature=0.0, use_tc=False)
                live_outputs[name] = tok.decode(outs[0], skip_special_tokens=True)

    report = {
        "base_ckpt": str(args.base_ckpt),
        "core_meta": meta,
        "sculpting": {"kiwix": kiwix_stats, "sft_code": sft_stats},
        "domain_matrix": matrix,
        "hotswap_benchmark": {
            "trials_ms": [round(t, 3) for t in swap_times],
            "median_ms": round(statistics.median(swap_times), 3),
            "min_ms": round(min(swap_times), 3),
            "max_ms": round(max(swap_times), 3),
            "meets_h6_50ms": statistics.median(swap_times) < 50.0,
        },
        "live_swap_probe": {"prompt": probe_prompt, "outputs": live_outputs},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[app3] median hot-swap={report['hotswap_benchmark']['median_ms']:.2f} ms | saved -> {args.out_json}")


if __name__ == "__main__":
    main()
