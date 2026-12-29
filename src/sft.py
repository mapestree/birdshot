"""Stage 2 High-SNR SFT trainer for Birdshot students (assistant-masked CE + Engram knockout).

Supports configurable `--gpus 1..4` with constant global batch size via grad_accum,
atomic USR1 checkpoints, and resume.

Usage:
    # Single-GPU launch:
      --name bs-sft-ternary -- .venv/bin/python src/sft.py \
      --init-ckpt checkpoints/stage1a_ternary/best.pt --run-dir checkpoints/stage2_sft_ternary
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.model import BirdshotConfig, BirdshotModel  # noqa: E402
from src.optim_muon import Muon, split_params_for_optimizers  # noqa: E402
from src.train import (  # noqa: E402
    cleanup_distributed,
    compile_model_blocks,
    cosine_lr_mult,
    save_checkpoint_atomic,
    set_optimizer_lrs,
    setup_distributed,
    sync_sparse_grad_ddp,
)

_STOP_REQUESTED = False


def _handle_stop(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"[sft] received signal {signum} — saving checkpoint and exiting", flush=True)


class SftDataset:
    def __init__(self, tok_path: Path, mask_path: Path, ctx_len: int):
        self.tok = np.memmap(str(tok_path), dtype=np.uint16, mode="r")
        self.msk = np.memmap(str(mask_path), dtype=np.uint8, mode="r")
        assert len(self.tok) == len(self.msk)
        self.ctx_len = ctx_len
        self.n_seqs = len(self.tok) // ctx_len
        assert self.n_seqs > 0

    def fetch_microbatch(
        self,
        global_step: int,
        micro_step: int,
        micro_batch_size: int,
        global_batch_seqs: int,
        rank: int,
        world_size: int,
        seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base = global_step * global_batch_seqs
        start_local = micro_step * micro_batch_size
        xs = np.empty((micro_batch_size, self.ctx_len - 1), dtype=np.int64)
        ys = np.empty((micro_batch_size, self.ctx_len - 1), dtype=np.int64)
        ms = np.empty((micro_batch_size, self.ctx_len - 1), dtype=np.bool_)
        for i in range(micro_batch_size):
            g = (start_local + i) * world_size + rank
            sid = (base + g + seed * 131) % self.n_seqs
            off = sid * self.ctx_len
            seq = self.tok[off : off + self.ctx_len].astype(np.int64)
            msk = self.msk[off : off + self.ctx_len]
            xs[i] = seq[:-1]
            ys[i] = seq[1:]
            ms[i] = msk[1:] != 0
        return torch.from_numpy(xs), torch.from_numpy(ys), torch.from_numpy(ms)


@torch.no_grad()
def eval_sft_val(model: BirdshotModel, val_ds: SftDataset, batch_size: int, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_tok = 0
    n_batches = min(val_ds.n_seqs // batch_size, 64)
    for b in range(n_batches):
        xb, yb, mb = val_ds.fetch_microbatch(0, b, batch_size, n_batches * batch_size, 0, 1, seed=0)
        xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
        targets = torch.where(mb, yb, torch.full_like(yb, -100))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = model(xb, loops=model.cfg.default_loops)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="sum")
        n_valid = int(mb.sum().item())
        total_loss += float(loss.item())
        total_tok += n_valid
    model.train()
    return total_loss / max(1, total_tok)


def main():
    parser = argparse.ArgumentParser(description="Stage 2 High-SNR SFT trainer for Birdshot")
    parser.add_argument("--init-ckpt", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--sft-dir", type=Path, default=REPO_ROOT / "data" / "sft")
    parser.add_argument("--tokens", type=int, default=250_000_000)
    parser.add_argument("--global-batch-tokens", type=int, default=131_072)
    parser.add_argument("--micro-batch-size", type=int, default=32)
    parser.add_argument("--muon-lr", type=float, default=4e-3)
    parser.add_argument("--adam-lr", type=float, default=8e-4)
    parser.add_argument("--engram-lr", type=float, default=5e-4)
    parser.add_argument("--freeze-engram", action="store_true")
    parser.add_argument("--engram-knockout-prob", type=float, default=0.15)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--save-every-min", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    signal.signal(signal.SIGUSR1, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    rank, world_size, local_rank, device = setup_distributed()
    is_main = rank == 0
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    ckpt_src = (args.run_dir / "latest.pt") if (args.resume and (args.run_dir / "latest.pt").exists()) else args.init_ckpt
    ckpt = torch.load(ckpt_src, map_location="cpu", weights_only=False)
    cfg_d = dict(ckpt["config"])
    cfg_d["engram_tables"] = tuple((k, tuple(lags), int(n)) for k, lags, n in cfg_d["engram_tables"])
    cfg_d["engram_inject_blocks"] = tuple(int(b) for b in cfg_d["engram_inject_blocks"])
    cfg = BirdshotConfig(**cfg_d)
    raw_model = BirdshotModel(cfg).to(device)
    raw_model.load_state_dict({k.replace("._orig_mod.", "."): v for k, v in ckpt["model"].items()})

    if raw_model.engram is not None and args.freeze_engram:
        raw_model.engram.table.weight.requires_grad_(False)

    resumed = (ckpt_src == args.run_dir / "latest.pt")
    start_step = int(ckpt["step"]) if resumed else 0
    tokens_seen = int(ckpt["tokens_seen"]) if resumed else 0
    best_val = float(ckpt.get("best_val_nll", float("inf"))) if resumed else float("inf")

    if not args.no_compile and device.type == "cuda":
        compile_model_blocks(raw_model)

    if world_size > 1:
        if raw_model.engram is not None and raw_model.engram.table.weight.requires_grad:
            DDP._set_params_and_buffers_to_ignore_for_model(raw_model, ["engram.table.weight"])
        model: torch.nn.Module = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=True)
    else:
        model = raw_model

    muon_p, adam_decay_p, adam_nodecay_p, engram_p = split_params_for_optimizers(raw_model)
    optimizers: dict[str, tuple[torch.optim.Optimizer, float]] = {}
    if muon_p:
        optimizers["muon"] = (Muon(muon_p, lr=args.muon_lr, momentum=0.95, nesterov=True, weight_decay=0.01), args.muon_lr)
    adam_groups = []
    if adam_decay_p:
        adam_groups.append({"params": adam_decay_p, "weight_decay": 0.01})
    if adam_nodecay_p:
        adam_groups.append({"params": adam_nodecay_p, "weight_decay": 0.0})
    if adam_groups:
        optimizers["adamw"] = (torch.optim.AdamW(adam_groups, lr=args.adam_lr, betas=(0.9, 0.95), fused=(device.type == "cuda")), args.adam_lr)
    if engram_p:
        optimizers["engram"] = (torch.optim.SparseAdam(engram_p, lr=args.engram_lr, betas=(0.9, 0.99)), args.engram_lr)
    if resumed and "optimizers" in ckpt:
        for k, (opt, _) in optimizers.items():
            if k in ckpt["optimizers"]:
                opt.load_state_dict(ckpt["optimizers"][k])
    del ckpt

    dense_params = muon_p + adam_decay_p + adam_nodecay_p
    train_ds = SftDataset(args.sft_dir / "train_tokens.bin", args.sft_dir / "train_mask.bin", cfg.ctx_len)
    val_ds = SftDataset(args.sft_dir / "val_tokens.bin", args.sft_dir / "val_mask.bin", cfg.ctx_len)

    global_batch_seqs = args.global_batch_tokens // cfg.ctx_len
    assert global_batch_seqs % (args.micro_batch_size * world_size) == 0
    grad_accum = global_batch_seqs // (args.micro_batch_size * world_size)
    total_steps = math.ceil(args.tokens / args.global_batch_tokens)
    warmup_steps = max(1, int(round(total_steps * 0.05)))

    if is_main:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[sft] init={args.init_ckpt} world_size={world_size} total_steps={total_steps} "
            f"mb={args.micro_batch_size} grad_accum={grad_accum} resumed={resumed}",
            flush=True,
        )

    last_save_t = time.time()
    t_log = time.perf_counter()
    log_loss = 0.0
    log_n = 0
    log_tok = 0

    model.train()
    for step in range(start_step, total_steps):
        lr_mult = cosine_lr_mult(step, total_steps, warmup_steps, min_ratio=0.05)
        set_optimizer_lrs(optimizers, lr_mult)
        for opt, _ in optimizers.values():
            opt.zero_grad(set_to_none=True)

        step_loops = 2 if not raw_model.is_looped else (1 if (step % 5 == 0) else (3 if (step % 5 == 4) else 2))
        step_loss = 0.0

        for micro in range(grad_accum):
            xb, yb, mb = train_ds.fetch_microbatch(
                step, micro, args.micro_batch_size, global_batch_seqs, rank, world_size, args.seed,
            )
            xb, yb, mb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True), mb.to(device, non_blocking=True)
            targets = torch.where(mb, yb, torch.full_like(yb, -100))
            ko_mask = (torch.rand((xb.size(0),), device=device) < args.engram_knockout_prob) if (raw_model.engram is not None and args.engram_knockout_prob > 0) else None

            sync_ctx = model.no_sync() if (world_size > 1 and micro < grad_accum - 1) else contextlib.nullcontext()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits, _ = model(
                        xb, loops=step_loops if raw_model.is_looped else 1,
                        engram_knockout_mask=ko_mask, freeze_engram_table=args.freeze_engram,
                    )
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
                (loss / grad_accum).backward()
            step_loss += float(loss.item()) / grad_accum

        if raw_model.engram is not None and raw_model.engram.table.weight.requires_grad:
            sync_sparse_grad_ddp(raw_model.engram.table.weight, world_size)
        torch.nn.utils.clip_grad_norm_(dense_params, 1.0)
        for opt, _ in optimizers.values():
            opt.step()
        if raw_model.engram is not None and raw_model.engram.table.weight.requires_grad:
            raw_model.engram.clamp_table_()

        tokens_seen += args.global_batch_tokens
        log_loss += step_loss
        log_n += 1
        log_tok += args.global_batch_tokens
        next_step = step + 1

        if is_main and (next_step % args.log_every == 0 or next_step == 1 or next_step == total_steps):
            dt = time.perf_counter() - t_log
            avg_l = log_loss / max(1, log_n)
            print(
                f"[sft {next_step:4d}/{total_steps}] tok={tokens_seen/1e6:.1f}M | asst_ce={avg_l:.4f} "
                f"(ppl={math.exp(min(avg_l, 20.0)):.2f}) lr={lr_mult:.3f} | {log_tok/max(dt,1e-6)/1e3:.1f}K tok/s",
                flush=True,
            )
            t_log = time.perf_counter()
            log_loss = 0.0
            log_n = 0
            log_tok = 0

        if next_step % args.eval_every == 0 or next_step == total_steps:
            if is_main:
                val_l = eval_sft_val(raw_model, val_ds, args.micro_batch_size, device)
                print(f"[sft val step={next_step}] asst_val_nll={val_l:.4f} (ppl={math.exp(min(val_l, 20.0)):.2f})", flush=True)
                if val_l < best_val:
                    best_val = val_l
                    save_checkpoint_atomic(
                        args.run_dir, "best", next_step, tokens_seen, raw_model, optimizers,
                        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, best_val,
                    )
            if world_size > 1:
                dist.barrier()

        now = time.time()
        should_save = (now - last_save_t) >= args.save_every_min * 60.0 or _STOP_REQUESTED or next_step == total_steps
        if should_save:
            if is_main:
                tag = "final" if next_step == total_steps else f"step_{next_step:06d}"
                save_checkpoint_atomic(
                    args.run_dir, tag, next_step, tokens_seen, raw_model, optimizers,
                    {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, best_val,
                )
            last_save_t = now
            if world_size > 1:
                dist.barrier()
            if _STOP_REQUESTED:
                break

    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
