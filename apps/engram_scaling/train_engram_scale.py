"""Phase 5 Stage 5.1 — Extreme Decoupled Memory Scaling (64 MiB -> 4 GiB) on Frozen 18.42M NVFP4 Core.

Tests Hypothesis H11: freezes 100% of `stage1e_nvfp4_l2_20m_256m/best.pt` (18.42M NVFP4 core +
Engram injectors), resets ONLY the Engram table to identical random Gaussian noise (std=0.08),
and trains 5 exact power-of-2 table sizes over the identical 1.5B zero-repeat token stream
(70% FineWeb-Edu + 30% Kiwix Wikipedia = 1.05B FW + 450M Kiwix):
  64 MiB (67M) | 256 MiB (268M) | 1 GiB (1.07B) | 2 GiB (2.15B) | 4 GiB (4.30B params!)

Supports BOTH:
  - Standard 2-GPU DDP (`torchrun --nproc_per_node=2`) for 64M / 256M / 1G
  - Exact FP32 50/50 2-GPU Head-Sharded Table Parallelism (`--sharded-2gpu`) for 2G / 4G:
      GPU 0: frozen 18.42M core + heads (0,1,2,3,4,5,9) = exact 50.0% of rows (26.5 GB @ 4 GiB)
      GPU 1: heads (6,7,8,10,11)                        = exact 50.0% of rows (24.5 GB @ 4 GiB)
    Zero precision loss, zero CPU offload, bit-for-bit identical math to single-GPU Engram!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import signal
import struct
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from csrc.export_birdshot import CARTRIDGE_MAGIC, FORMAT_VERSION  # noqa: E402
from evals.eval_checkpoint import load_checkpoint_model  # noqa: E402
from evals.harness import eval_paraphrase_suite, eval_val_nll, eval_zero_shot_mc  # noqa: E402
from src.dataloader import BirdshotBatchSampler  # noqa: E402
from src.model import (  # noqa: E402
    ENGRAM_TABLES_BY_MB,
    BirdshotConfig,
    BirdshotModel,
    EngramMemory,
)
from src.quant import quantize_unit_int8_ste  # noqa: E402
from src.tokenizer import PAD_ID, load_tokenizer  # noqa: E402
from src.train import (  # noqa: E402
    cleanup_distributed,
    compile_model_blocks,
    cosine_lr_mult,
    setup_distributed,
    sync_sparse_grad_ddp,
)

# Exact 50% / 50% row-balanced split across the 12 Engram hash heads (8 units / 8 units of 16 total)
HEADS_GPU0: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 9)
HEADS_GPU1: tuple[int, ...] = (6, 7, 8, 10, 11)

_STOP_REQUESTED = False


def _handle_stop(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"[engram-scale] signal {signum} received — saving and exiting cleanly", flush=True)


class ShardedEngramAdapter(nn.Module):
    """Drop-in replacement for model.engram that shards the 12 hash heads 50/50 across cuda:0 & cuda:1."""

    def __init__(
        self,
        base_engram: EngramMemory,
        engram_tables: tuple[tuple[str, tuple[int, ...], int], ...],
        dev0: torch.device,
        dev1: torch.device,
        init_std: float = 0.08,
        seed: int = 1337,
    ):
        super().__init__()
        self.cfg = base_engram.cfg
        self.cfg.engram_tables = engram_tables
        self.cfg.engram_dropout = 0.0
        self.engram_dim = base_engram.engram_dim
        self.out_dim = base_engram.out_dim
        self.n_tables = len(engram_tables)
        self.local_idx = base_engram.local_idx
        self.long_idx = base_engram.long_idx
        self.dev0 = dev0
        self.dev1 = dev1

        # Keep frozen injectors, LUTs, and trainable table_scales on dev0
        self.injectors = base_engram.injectors.to(dev0)
        for p in self.injectors.parameters():
            p.requires_grad_(False)
        self.table_scales = nn.Parameter(base_engram.table_scales.detach().clone().to(dev0))
        self.register_buffer("canonical_id", base_engram.canonical_id.detach().clone().to(dev0))
        self.register_buffer("is_word_start", base_engram.is_word_start.detach().clone().to(dev0))

        # Partition 12 heads 50/50 by exact row count
        self.heads_0 = HEADS_GPU0
        self.heads_1 = HEADS_GPU1
        off0, off1 = {}, {}
        r0 = 0
        for h in self.heads_0:
            off0[h] = r0
            r0 += engram_tables[h][2]
        r1 = 0
        for h in self.heads_1:
            off1[h] = r1
            r1 += engram_tables[h][2]
        self.total_rows_0 = r0
        self.total_rows_1 = r1
        self.total_rows = r0 + r1
        self.local_offsets_0 = [off0[h] for h in self.heads_0]
        self.local_offsets_1 = [off1[h] for h in self.heads_1]
        assert r0 == r1, f"Expected exact 50/50 split, got {r0} vs {r1}"

        # Allocate exact FP32 sparse tables on dev0 and dev1 with deterministic init
        g0 = torch.Generator(device=dev0).manual_seed(seed)
        g1 = torch.Generator(device=dev1).manual_seed(seed + 1)
        self.table_0 = nn.Embedding(r0, self.engram_dim, sparse=True, device=dev0)
        self.table_1 = nn.Embedding(r1, self.engram_dim, sparse=True, device=dev1)
        with torch.no_grad():
            self.table_0.weight.normal_(mean=0.0, std=init_std, generator=g0).clamp_(-1.0, 1.0)
            self.table_1.weight.normal_(mean=0.0, std=init_std, generator=g1).clamp_(-1.0, 1.0)

        # Keep table_offsets (0-based per-head hash helper) for reuse of compute_all_hashes
        self.register_buffer("zero_offsets", torch.zeros(self.n_tables, dtype=torch.long, device=dev0), persistent=False)
        self._helper = base_engram  # only used for _compute_anchor_ring & compute_all_hashes logic
        self._helper.table_offsets = self.zero_offsets
        self._helper.canonical_id = self.canonical_id
        self._helper.is_word_start = self.is_word_start
        self._helper.cfg = self.cfg

        # Touch bitmaps (1 byte per row on respective GPU -> 64 MB total at 4 GiB!)
        self.touched_0 = torch.zeros(r0, dtype=torch.bool, device=dev0)
        self.touched_1 = torch.zeros(r1, dtype=torch.bool, device=dev1)

    @torch.no_grad()
    def clamp_table_(self) -> None:
        self.table_0.weight.clamp_(-1.0, 1.0)
        self.table_1.weight.clamp_(-1.0, 1.0)

    def inject(self, block_idx: int, h: torch.Tensor, e_t: torch.Tensor) -> torch.Tensor:
        return self.injectors[str(block_idx)](h, e_t)

    def lookup(
        self,
        idx: torch.Tensor,
        target_dtype: torch.dtype,
        knockout: bool = False,
        knockout_mask: torch.Tensor | None = None,
        freeze_table: bool = False,
    ) -> torch.Tensor:
        B, T = idx.shape
        if knockout:
            return torch.zeros((B, T, self.out_dim), dtype=target_dtype, device=self.dev0)

        # Compute per-head 0-based local hash indices [B, T, 12] on dev0
        per_head = self._helper.compute_all_hashes(idx)

        idx0_list = [per_head[:, :, h] + self.local_offsets_0[i] for i, h in enumerate(self.heads_0)]
        idx1_list = [per_head[:, :, h] + self.local_offsets_1[i] for i, h in enumerate(self.heads_1)]
        rows0 = torch.stack(idx0_list, dim=-1)                       # [B, T, 7] on dev0
        rows1 = torch.stack(idx1_list, dim=-1).to(self.dev1)         # [B, T, 5] on dev1

        if self.training:
            with torch.no_grad():
                self.touched_0[rows0.reshape(-1)] = True
                self.touched_1[rows1.reshape(-1)] = True

        if freeze_table:
            with torch.no_grad():
                emb0 = F.embedding(rows0, self.table_0.weight)
                emb1 = F.embedding(rows1, self.table_1.weight).to(self.dev0)
        else:
            emb0 = self.table_0(rows0)
            emb1 = self.table_1(rows1).to(self.dev0)

        # Reassemble into canonical 12-head order [B, T, 12, 64] on dev0
        slots: list[torch.Tensor | None] = [None] * self.n_tables
        for i, h in enumerate(self.heads_0):
            slots[h] = emb0[:, :, i, :]
        for i, h in enumerate(self.heads_1):
            slots[h] = emb1[:, :, i, :]
        raw = torch.stack(slots, dim=2)  # [B, T, 12, 64]

        raw = quantize_unit_int8_ste(raw)
        t_scales = self.table_scales.clamp(min=1e-4).view(1, 1, self.n_tables, 1)
        raw = (raw * t_scales).to(target_dtype)

        e_local = raw[:, :, self.local_idx, :].sum(dim=2) * (1.0 / math.sqrt(len(self.local_idx)))
        e_long = raw[:, :, self.long_idx, :].sum(dim=2) * (1.0 / math.sqrt(len(self.long_idx)))
        return torch.cat([e_local, e_long], dim=-1)


@torch.no_grad()
def export_engram_int8_streaming(engram_mod: nn.Module, out_path: Path, chunk_rows: int = 1_048_576) -> dict[str, Any]:
    """Stream INT8 Engram cartridge directly to disk in canonical T00..T11 order + compute exact entropy/norm stats."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp")

    raw_scales = engram_mod.table_scales.detach().cpu().float().clamp(min=1e-4)
    inv_sqrt6 = 1.0 / math.sqrt(6.0)
    eff_scales = [float(raw_scales[i].item()) / 127.0 * inv_sqrt6 for i in range(12)]

    # Histogram over all 255 INT8 values (-127..+127) for exact empirical entropy!
    hist = np.zeros(256, dtype=np.int64)
    row_norms_sample: list[np.ndarray] = []
    total_rows_written = 0
    touched_rows = 0

    def _stream_slice(f, weight_tensor: torch.Tensor, start: int, count: int, touched_mask: torch.Tensor | None):
        nonlocal total_rows_written, touched_rows
        for off in range(0, count, chunk_rows):
            n = min(chunk_rows, count - off)
            sl = weight_tensor[start + off : start + off + n].detach().float()
            q = (sl.clamp(-1.0, 1.0) * 127.0).round().clamp(-127.0, 127.0).to(torch.int8).cpu().contiguous()
            arr = q.numpy()
            f.write(arr.tobytes())
            # Update INT8 histogram (shift +128 -> 0..255)
            hist_chunk = np.bincount((arr.astype(np.int16) + 128).ravel(), minlength=256)
            hist[:] += hist_chunk
            # Sample row norms (every 64th row keeps memory tiny even at 67M rows!)
            rn = sl[::64].norm(dim=-1).cpu().numpy()
            row_norms_sample.append(rn)
            if touched_mask is not None:
                touched_rows += int(touched_mask[start + off : start + off + n].sum().item())
            total_rows_written += n

    with open(tmp, "wb") as f:
        f.write(CARTRIDGE_MAGIC)
        f.write(struct.pack("<I", FORMAT_VERSION))
        f.write(struct.pack("<12f", *eff_scales))

        if isinstance(engram_mod, ShardedEngramAdapter):
            h0_map = {h: engram_mod.local_offsets_0[i] for i, h in enumerate(engram_mod.heads_0)}
            h1_map = {h: engram_mod.local_offsets_1[i] for i, h in enumerate(engram_mod.heads_1)}
            for h, (_, _, n_rows) in enumerate(engram_mod.cfg.engram_tables):
                if h in h0_map:
                    _stream_slice(f, engram_mod.table_0.weight, h0_map[h], n_rows, engram_mod.touched_0)
                else:
                    _stream_slice(f, engram_mod.table_1.weight, h1_map[h], n_rows, engram_mod.touched_1)
        else:
            tm = getattr(engram_mod, "touched_mask", None)
            _stream_slice(f, engram_mod.table.weight, 0, engram_mod.total_rows, tm)

    tmp.replace(out_path)

    total_vals = int(hist.sum())
    probs = hist[hist > 0] / float(max(total_vals, 1))
    entropy_bits = float(-(probs * np.log2(probs)).sum())
    all_rn = np.concatenate(row_norms_sample)
    return {
        "cartridge_path": str(out_path),
        "file_mib": round(out_path.stat().st_size / (1024**2), 2),
        "total_rows": total_rows_written,
        "touched_rows": touched_rows,
        "touched_pct": round(100.0 * touched_rows / max(total_rows_written, 1), 2),
        "int8_entropy_bits_per_elem": round(entropy_bits, 4),
        "row_l2_norm_mean": round(float(all_rn.mean()), 4),
        "row_l2_norm_p50": round(float(np.median(all_rn)), 4),
        "row_l2_norm_p99": round(float(np.quantile(all_rn, 0.99)), 4),
        "table_scales": [round(float(x), 4) for x in raw_scales.tolist()],
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 5 Frozen-Core Extreme Engram Scaling (64 MiB -> 4 GiB)")
    parser.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/stage1e_nvfp4_l2_20m_256m/best.pt"))
    parser.add_argument("--engram-mb", type=int, required=True, choices=[64, 256, 1024, 2048, 4096])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=1_500_000_000)
    parser.add_argument("--global-batch-tokens", type=int, default=524_288)
    parser.add_argument("--micro-batch-size", type=int, default=32)
    parser.add_argument("--ctx-len", type=int, default=1024)
    parser.add_argument("--fineweb-dir", type=Path, default=REPO_ROOT / "data" / "shards" / "fineweb_edu")
    parser.add_argument("--kiwix-dir", type=Path, default=REPO_ROOT / "data" / "shards" / "kiwix_wiki")
    parser.add_argument("--kiwix-mix", type=float, default=0.30)
    parser.add_argument("--engram-lr", type=float, default=5e-3)
    parser.add_argument("--scales-lr", type=float, default=1e-3)
    parser.add_argument("--warmup-frac", type=float, default=0.03)
    parser.add_argument("--min-lr-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=7777)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--eval-tokens", type=int, default=524_288)
    parser.add_argument("--sharded-2gpu", action="store_true", help="Exact FP32 50/50 2-GPU table sharding (for 2G/4G)")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    signal.signal(signal.SIGUSR1, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    t_all0 = time.perf_counter()
    if args.sharded_2gpu:
        rank, world_size = 0, 1
        assert torch.cuda.device_count() >= 2, f"--sharded-2gpu requires >=2 GPUs, found {torch.cuda.device_count()}"
        dev0 = torch.device("cuda:0")
        dev1 = torch.device("cuda:1")
        device = dev0
    else:
        rank, world_size, local_rank, device = setup_distributed()
        dev0, dev1 = device, device
    is_main = rank == 0

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    global_batch_seqs = args.global_batch_tokens // args.ctx_len
    seqs_per_micro_all = args.micro_batch_size * world_size
    assert global_batch_seqs % seqs_per_micro_all == 0
    grad_accum = global_batch_seqs // seqs_per_micro_all
    total_steps = math.ceil(args.tokens / args.global_batch_tokens)
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(round(total_steps * args.warmup_frac)))

    # 1. Load 100% frozen Stage 1E (18.42M NVFP4) core
    model, base_meta = load_checkpoint_model(args.base_ckpt, device)
    assert model.engram is not None
    for p in model.parameters():
        p.requires_grad_(False)

    engram_tables = ENGRAM_TABLES_BY_MB[args.engram_mb]
    if args.sharded_2gpu:
        sharded = ShardedEngramAdapter(model.engram, engram_tables, dev0, dev1, init_std=0.08, seed=1337)
        # Release old 256 MiB table memory immediately
        model.engram = sharded
        torch.cuda.empty_cache()
        opt_e0 = torch.optim.SparseAdam([sharded.table_0.weight], lr=args.engram_lr, betas=(0.9, 0.99))
        opt_e1 = torch.optim.SparseAdam([sharded.table_1.weight], lr=args.engram_lr, betas=(0.9, 0.99))
        opt_sc = torch.optim.AdamW([sharded.table_scales], lr=args.scales_lr, weight_decay=0.0)
        optimizers = {"e0": (opt_e0, args.engram_lr), "e1": (opt_e1, args.engram_lr), "sc": (opt_sc, args.scales_lr)}
    else:
        # Replace single-GPU Engram table with target size (fresh Gaussian std=0.08, identical seed across ranks!)
        model.cfg.engram_tables = engram_tables
        model.cfg.engram_dropout = 0.0
        old_scales = model.engram.table_scales.detach().clone()
        old_cid = model.engram.canonical_id.detach().clone()
        old_ws = model.engram.is_word_start.detach().clone()
        offsets = []
        cur = 0
        for _, _, n_rows in engram_tables:
            offsets.append(cur)
            cur += n_rows
        model.engram.total_rows = cur
        model.engram.table_offsets = torch.tensor(offsets, dtype=torch.long, device=device)
        model.engram.table = nn.Embedding(cur, model.engram.engram_dim, sparse=True, device=device)
        g = torch.Generator(device=device).manual_seed(1337)
        with torch.no_grad():
            model.engram.table.weight.normal_(mean=0.0, std=0.08, generator=g).clamp_(-1.0, 1.0)
            model.engram.table_scales.copy_(old_scales)
            model.engram.canonical_id.copy_(old_cid)
            model.engram.is_word_start.copy_(old_ws)
        model.engram.table.weight.requires_grad_(True)
        model.engram.table_scales.requires_grad_(True)
        model.engram.touched_mask = torch.zeros(cur, dtype=torch.bool, device=device)
        torch.cuda.empty_cache()

        # Hook touch tracking into lookup cleanly
        orig_compute = model.engram.compute_all_hashes
        def _tracked_hashes(idx_t: torch.Tensor) -> torch.Tensor:
            rows = orig_compute(idx_t)
            if model.engram.training:
                with torch.no_grad():
                    model.engram.touched_mask[rows.reshape(-1)] = True
            return rows
        model.engram.compute_all_hashes = _tracked_hashes  # type: ignore[assignment]

        opt_e = torch.optim.SparseAdam([model.engram.table.weight], lr=args.engram_lr, betas=(0.9, 0.99))
        opt_sc = torch.optim.AdamW([model.engram.table_scales], lr=args.scales_lr, weight_decay=0.0)
        optimizers = {"e": (opt_e, args.engram_lr), "sc": (opt_sc, args.scales_lr)}

    if not args.no_compile:
        compile_model_blocks(model)

    if is_main:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        (args.run_dir / "config.json").write_text(json.dumps({
            "engram_mb": args.engram_mb,
            "total_rows": model.engram.total_rows,
            "engram_params": model.engram.total_rows * 64,
            "base_ckpt": str(args.base_ckpt),
            "sharded_2gpu": args.sharded_2gpu,
            "world_size": world_size,
            "tokens": args.tokens,
            "kiwix_mix": args.kiwix_mix,
            "engram_lr": args.engram_lr,
        }, indent=2))
        print(
            f"[engram-scale] E={args.engram_mb} MiB ({model.engram.total_rows:,} rows = {model.engram.total_rows*64/1e6:.1f}M params) | "
            f"mode={'sharded-2gpu' if args.sharded_2gpu else f'ddp-{world_size}gpu'} | "
            f"steps={total_steps:,} ({args.tokens/1e9:.2f}B tok, kiwix_mix={args.kiwix_mix}) | mb={args.micro_batch_size} ga={grad_accum}",
            flush=True,
        )

    metrics_path = args.run_dir / "metrics.jsonl"
    if is_main and metrics_path.exists():
        metrics_path.unlink()

    sampler = BirdshotBatchSampler(
        fineweb_dir=args.fineweb_dir,
        ctx_len=args.ctx_len,
        kiwix_dir=args.kiwix_dir,
        kiwix_mix=args.kiwix_mix,
        seed=args.seed,
    )

    best_val_nll = float("inf")
    tokens_seen = 0
    t_log = time.perf_counter()
    log_tokens = 0
    log_ce_sum = 0.0
    log_steps = 0

    def run_val(step_num: int) -> float:
        nonlocal best_val_nll
        model.eval()
        fw_res = eval_val_nll(
            model, args.fineweb_dir / "val.bin", ctx_len=args.ctx_len, max_tokens=args.eval_tokens,
            batch_size=args.micro_batch_size, loops_list=(2,), engram_modes=(True, False), device=device,
        )
        kw_res = eval_val_nll(
            model, args.kiwix_dir / "val.bin", ctx_len=args.ctx_len, max_tokens=min(args.eval_tokens, 262_144),
            batch_size=args.micro_batch_size, loops_list=(2,), engram_modes=(True, False), device=device,
        )
        model.train()
        nll_fw = fw_res["runs"]["engram_on_R2"]["nll"]
        if nll_fw < best_val_nll:
            best_val_nll = nll_fw
        rec = {
            "event": "val",
            "step": step_num,
            "tokens_seen": tokens_seen,
            "fineweb_val": fw_res["runs"],
            "kiwix_val": kw_res["runs"],
            "best_val_nll": best_val_nll,
        }
        with open(metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[val step={step_num:4d} ({tokens_seen/1e9:.2f}B)] "
            f"FW ON={fw_res['runs']['engram_on_R2']['ppl']:.2f} (OFF {fw_res['runs']['engram_off_R2']['ppl']:.2f}) | "
            f"Kiwix ON={kw_res['runs']['engram_on_R2']['ppl']:.2f} (OFF {kw_res['runs']['engram_off_R2']['ppl']:.2f})",
            flush=True,
        )
        return nll_fw

    model.train()
    for step in range(total_steps):
        lr_mult = cosine_lr_mult(step, total_steps, warmup_steps, args.min_lr_ratio)
        for opt, base_lr in optimizers.values():
            for pg in opt.param_groups:
                pg["lr"] = base_lr * lr_mult
            opt.zero_grad(set_to_none=True)

        step_ce = 0.0
        for micro in range(grad_accum):
            xb, yb = sampler.fetch_microbatch(
                global_step=step,
                micro_step=micro,
                micro_batch_size=args.micro_batch_size,
                global_batch_seqs=global_batch_seqs,
                rank=rank,
                world_size=world_size,
            )
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, ce_loss = model(xb, loops=2, targets=yb, ignore_index=PAD_ID)
            (ce_loss / grad_accum).backward()
            step_ce += float(ce_loss.item()) / grad_accum
            # Periodically coalesce sparse COO grads to bound peak VRAM during high grad_accum
            if (micro + 1) % 8 == 0 and (micro + 1) < grad_accum:
                if args.sharded_2gpu:
                    if model.engram.table_0.weight.grad is not None:
                        model.engram.table_0.weight.grad = model.engram.table_0.weight.grad.coalesce()
                    if model.engram.table_1.weight.grad is not None:
                        model.engram.table_1.weight.grad = model.engram.table_1.weight.grad.coalesce()
                elif model.engram.table.weight.grad is not None:
                    model.engram.table.weight.grad = model.engram.table.weight.grad.coalesce()

        # Sync sparse Engram grads & tiny 12-elem table_scales across DDP ranks
        if world_size > 1:
            sync_sparse_grad_ddp(model.engram.table.weight, world_size)
            if model.engram.table_scales.grad is not None:
                dist.all_reduce(model.engram.table_scales.grad, op=dist.ReduceOp.AVG)

        for opt, _ in optimizers.values():
            opt.step()
        model.engram.clamp_table_()

        tokens_seen += args.global_batch_tokens
        log_tokens += args.global_batch_tokens
        log_ce_sum += step_ce
        log_steps += 1
        next_step = step + 1

        if is_main and (next_step % args.log_every == 0 or next_step == 1 or next_step == total_steps):
            dt = time.perf_counter() - t_log
            tok_s = log_tokens / max(dt, 1e-6)
            avg_ce = log_ce_sum / max(1, log_steps)
            vram0 = torch.cuda.max_memory_allocated(dev0) / 1e9
            vram1 = torch.cuda.max_memory_allocated(dev1) / 1e9 if args.sharded_2gpu else 0.0
            rec = {
                "event": "train",
                "step": next_step,
                "total_steps": total_steps,
                "tokens_seen": tokens_seen,
                "ce": round(avg_ce, 5),
                "ppl": round(math.exp(min(avg_ce, 20.0)), 3),
                "kl": 0.0,
                "grad_norm": 0.0,
                "lr_mult": round(lr_mult, 4),
                "loops": 2,
                "tok_s": round(tok_s, 1),
                "vram_gb": round(max(vram0, vram1), 2),
            }
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            v_str = f"vram={vram0:.1f}/{vram1:.1f}GB" if args.sharded_2gpu else f"vram={vram0:.1f}GB"
            print(
                f"[step {next_step:4d}/{total_steps}] tok={tokens_seen/1e9:.3f}B | ce={avg_ce:.4f} (ppl={rec['ppl']:.2f}) "
                f"lr={lr_mult:.3f} | {tok_s/1e3:.1f}K tok/s | {v_str}",
                flush=True,
            )
            t_log = time.perf_counter()
            log_tokens = 0
            log_ce_sum = 0.0
            log_steps = 0

        if next_step % args.eval_every == 0 or next_step == total_steps:
            if is_main:
                run_val(next_step)
            if world_size > 1:
                dist.barrier()

        if _STOP_REQUESTED:
            if is_main:
                print(f"[engram-scale] stopping early at step={next_step}", flush=True)
            break

    # Sync touched mask across DDP ranks so utilization stats reflect full 1.5B stream!
    if world_size > 1:
        t_u8 = model.engram.touched_mask.to(torch.uint8)
        dist.all_reduce(t_u8, op=dist.ReduceOp.MAX)
        model.engram.touched_mask = t_u8.bool()

    train_s = time.perf_counter() - t_all0

    # =========================================================================
    # Final Export (INT8 Cartridge + Telemetry) + Full Evaluation Suite (rank 0)
    # =========================================================================
    if is_main:
        cart_path = args.run_dir / f"engram_{args.engram_mb}m.bin"
        print(f"[engram-scale] Streaming INT8 cartridge -> {cart_path} + computing slot utilization & entropy...", flush=True)
        cart_stats = export_engram_int8_streaming(model.engram, cart_path)
        print(f"[engram-scale] Cartridge stats: {cart_stats}", flush=True)

        # Free optimizer states before full eval
        for opt, _ in optimizers.values():
            opt.state.clear()
        torch.cuda.empty_cache()

        # Unwrap torch.compile before variable-length B=1 MC/paraphrase evals to avoid Dynamo recompiles
        for i in range(len(model.blocks)):
            model.blocks[i] = getattr(model.blocks[i], "_orig_mod", model.blocks[i])

        model.eval()
        tok = load_tokenizer()
        print("[engram-scale] Running full evaluation (FineWeb 2M, Kiwix 1M, SciQ/ARC-E/ARC-C/PIQA, Paraphrase)...", flush=True)
        fw_full = eval_val_nll(
            model, args.fineweb_dir / "val.bin", ctx_len=args.ctx_len, max_tokens=2_000_000,
            batch_size=16, loops_list=(1, 2, 3), engram_modes=(True, False), device=device,
        )
        kw_full = eval_val_nll(
            model, args.kiwix_dir / "val.bin", ctx_len=args.ctx_len, max_tokens=1_000_000,
            batch_size=16, loops_list=(2,), engram_modes=(True, False), device=device,
        )
        mc_on = eval_zero_shot_mc(
            model, tok, benchmarks=("sciq", "arc_easy", "arc_challenge", "piqa"), loops=2, engram_on=True, device=device,
        )
        para_on = eval_paraphrase_suite(model, tok, mode="nll", loops=2, engram_on=True, device=device)

        report = {
            "meta": {
                "engram_mb": args.engram_mb,
                "engram_rows": model.engram.total_rows,
                "engram_params": model.engram.total_rows * 64,
                "core_ckpt": str(args.base_ckpt),
                "core_active_params": base_meta["params"]["active_total"],
                "memory_to_core_param_ratio": round((model.engram.total_rows * 64) / base_meta["params"]["active_total"], 1),
                "tokens_seen": tokens_seen,
                "kiwix_mix": args.kiwix_mix,
                "train_elapsed_s": round(train_s, 2),
                "total_elapsed_s": round(time.perf_counter() - t_all0, 2),
                "sharded_2gpu": args.sharded_2gpu,
            },
            "cartridge_stats": cart_stats,
            "fineweb_val": fw_full,
            "kiwix_val": kw_full,
            "mc_engram_on": mc_on,
            "paraphrase_nll_on": para_on,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2))
        fw2 = fw_full["runs"]["engram_on_R2"]
        kw2 = kw_full["runs"]["engram_on_R2"]
        print(
            f"[engram-scale DONE E={args.engram_mb} MiB] FW={fw2['ppl']:.2f} PPL | Kiwix={kw2['ppl']:.2f} PPL | "
            f"SciQ={mc_on['sciq']['acc_norm']*100:.1f}% ARC-E={mc_on['arc_easy']['acc_norm']*100:.1f}% "
            f"PIQA={mc_on['piqa']['acc_norm']*100:.1f}% | Para={para_on['mean_bpb_overall']:.3f} BPB | "
            f"touched={cart_stats['touched_pct']:.1f}% H={cart_stats['int8_entropy_bits_per_elem']:.2f}b | saved {args.out_json}",
            flush=True,
        )

    if not args.sharded_2gpu:
        cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
