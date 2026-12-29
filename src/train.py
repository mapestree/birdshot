"""Unified Birdshot pretraining & distillation trainer (Stage 0 / Stage 1A / 1B / 1C).

Features:
- Configurable `--gpus 1..4` via torchrun DDP when world_size > 1.
- Constant global batch size across GPU counts via exact `grad_accum_steps` & step-indexed sharding.
- Muon on 2D block weights + AdamW on embeddings/norms/scalars + SparseAdam on 256 MiB Engram
  (with coalesced sparse gradient all-gather across DDP ranks).
- Optional Stage-0 -> Stage-1 Engram transplant + KL/CE knowledge distillation + 15% Engram knockout.
- Atomic checkpoints (tmp -> rename) every `--save-every-min` minutes and on SIGUSR1/SIGTERM.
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
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.harness import eval_val_nll  # noqa: E402
from src.dataloader import BirdshotBatchSampler  # noqa: E402
from src.model import BirdshotConfig, BirdshotModel, make_config  # noqa: E402
from src.optim_muon import Muon, split_params_for_optimizers  # noqa: E402
from src.tokenizer import DEFAULT_TOKENIZER_DIR, load_engram_luts  # noqa: E402


# Global preemption flag toggled by SIGUSR1 / SIGTERM
_STOP_REQUESTED = False


def _handle_stop_signal(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"[train] received signal {signum} — will save atomic checkpoint and exit cleanly", flush=True)


def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        return rank, world_size, local_rank, device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def sync_sparse_grad_ddp(param: torch.nn.Parameter, world_size: int) -> None:
    """Average sparse COO gradients across DDP ranks via NCCL all_gather on non-zero rows."""
    if world_size <= 1 or param.grad is None:
        return
    g = param.grad.coalesce()
    idx = g.indices().squeeze(0)  # [nnz] int64
    vals = g.values()             # [nnz, D] float32
    nnz = torch.tensor([idx.numel()], dtype=torch.long, device=idx.device)
    nnz_all = [torch.zeros_like(nnz) for _ in range(world_size)]
    dist.all_gather(nnz_all, nnz)
    max_nnz = int(max(int(x.item()) for x in nnz_all))
    if max_nnz == 0:
        return

    pad_idx = torch.zeros((max_nnz,), dtype=idx.dtype, device=idx.device)
    pad_vals = torch.zeros((max_nnz, vals.size(1)), dtype=vals.dtype, device=vals.device)
    if idx.numel() > 0:
        pad_idx[: idx.numel()] = idx
        pad_vals[: idx.numel()] = vals

    idx_list = [torch.zeros_like(pad_idx) for _ in range(world_size)]
    vals_list = [torch.zeros_like(pad_vals) for _ in range(world_size)]
    dist.all_gather(idx_list, pad_idx)
    dist.all_gather(vals_list, pad_vals)

    cat_idx = torch.cat([idx_list[r][: int(nnz_all[r].item())] for r in range(world_size)], dim=0)
    cat_vals = torch.cat([vals_list[r][: int(nnz_all[r].item())] for r in range(world_size)], dim=0) / float(world_size)
    with torch.sparse.check_sparse_tensor_invariants(False):
        param.grad = torch.sparse_coo_tensor(cat_idx.unsqueeze(0), cat_vals, size=param.shape, device=param.device).coalesce()


def cosine_lr_mult(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def set_optimizer_lrs(
    optimizers: dict[str, tuple[torch.optim.Optimizer, float]],
    lr_mult: float,
) -> None:
    for opt, base_lr in optimizers.values():
        for pg in opt.param_groups:
            pg["lr"] = base_lr * lr_mult


def clean_state_dict(model: BirdshotModel) -> dict[str, torch.Tensor]:
    """Strip torch.compile `_orig_mod.` prefixes so checkpoints are always portable."""
    return {k.replace("._orig_mod.", "."): v for k, v in model.state_dict().items()}


def compile_model_blocks(model: BirdshotModel) -> None:
    """Compile dense transformer blocks (keeping sparse Engram lookup eager)."""
    torch._dynamo.config.cache_size_limit = 64
    for i in range(len(model.blocks)):
        model.blocks[i] = torch.compile(model.blocks[i])


def save_checkpoint_atomic(
    run_dir: Path,
    tag: str,
    step: int,
    tokens_seen: int,
    raw_model: BirdshotModel,
    optimizers: dict[str, tuple[torch.optim.Optimizer, float]],
    args_dict: dict[str, Any],
    best_val_nll: float,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / f"{tag}.pt"
    tmp_path = run_dir / f".{tag}.pt.tmp"
    payload = {
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_nll": best_val_nll,
        "config": asdict(raw_model.cfg),
        "args": args_dict,
        "model": clean_state_dict(raw_model),
        "optimizers": {k: opt.state_dict() for k, (opt, _) in optimizers.items()},
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(ckpt_path)

    if tag != "latest":
        latest = run_dir / "latest.pt"
        latest_tmp = run_dir / ".latest.pt.tmp"
        if latest_tmp.exists() or latest_tmp.is_symlink():
            latest_tmp.unlink()
        os.symlink(ckpt_path.name, latest_tmp)
        latest_tmp.replace(latest)
    return ckpt_path


def load_teacher_model(ckpt_path: Path, device: torch.device) -> BirdshotModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_d = dict(ckpt["config"])
    cfg_d["engram_tables"] = tuple((k, tuple(lags), int(n)) for k, lags, n in cfg_d["engram_tables"])
    cfg_d["engram_inject_blocks"] = tuple(int(b) for b in cfg_d["engram_inject_blocks"])
    cfg_d["engram_sparse"] = False
    cfg_d["ffn_dropout"] = 0.0
    cfg_d["dropout"] = 0.0
    cfg = BirdshotConfig(**cfg_d)
    teacher = BirdshotModel(cfg)
    teacher.load_state_dict(ckpt["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    # Cast frozen teacher to bf16 to keep VRAM under ~0.7 GB (including 256M Engram in bf16)
    teacher = teacher.to(device=device, dtype=torch.bfloat16)
    return teacher


def main():
    parser = argparse.ArgumentParser(description="Birdshot Stage 0 / Stage 1 trainer")
    parser.add_argument("--variant", required=True, choices=[
        "teacher_60m_engram",
        "student_ternary",
        "student_nvfp4",
        "student_nvfp4_w4a16",
        "student_ternary_no_engram",
        "student_nvfp4_no_engram",
        "student_ternary_bitmatched",
        "student_nvfp4_l2_20m_256m",
        "student_nvfp4_l2_20m_64m",
        "student_nvfp4_l2_30m_256m",
        "student_nvfp4_l2_52m_256m",
    ])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--tokens", type=int, required=True, help="Total training tokens")
    parser.add_argument("--global-batch-tokens", type=int, default=524_288, help="Constant global batch tokens across 1..4 GPUs")
    parser.add_argument("--micro-batch-size", type=int, default=16, help="Per-GPU micro-batch sequences")
    parser.add_argument("--ctx-len", type=int, default=1024)
    parser.add_argument("--fineweb-dir", type=Path, default=REPO_ROOT / "data" / "shards" / "fineweb_edu")
    parser.add_argument("--kiwix-dir", type=Path, default=REPO_ROOT / "data" / "shards" / "kiwix_wiki")
    parser.add_argument("--kiwix-mix", type=float, default=0.15, help="Fraction of batches drawn from Kiwix Wikipedia")
    parser.add_argument("--luts-path", type=Path, default=DEFAULT_TOKENIZER_DIR / "engram_luts.json")
    parser.add_argument("--seed", type=int, default=1337)

    # Optimizers & schedule
    parser.add_argument("--muon-lr", type=float, default=0.015)
    parser.add_argument("--adam-lr", type=float, default=3e-3)
    parser.add_argument("--engram-lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-frac", type=float, default=0.03)
    parser.add_argument("--min-lr-ratio", type=float, default=0.10)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    # Distillation, Engram transplant & LoopLM options
    parser.add_argument("--teacher-ckpt", type=Path, default=None, help="Stage-0 teacher ckpt for KL distillation & Engram transplant")
    parser.add_argument("--transplant-engram", action="store_true", help="Copy 256 MiB Engram table from --teacher-ckpt on fresh start")
    parser.add_argument("--freeze-engram", action="store_true", help="Freeze 256 MiB Engram table weights during training")
    parser.add_argument("--kd-alpha", type=float, default=0.5, help="Weight on KL distillation loss when --teacher-ckpt is set")
    parser.add_argument("--kd-temp", type=float, default=1.5)
    parser.add_argument("--engram-knockout-prob", type=float, default=0.0, help="Per-sample Engram knockout probability (0.15 for Stage 1)")
    parser.add_argument("--aux-loop-weight", type=float, default=0.05, help="Aux CE weight on intermediate LoopLM exits")

    # Eval, logging & checkpointing
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-tokens", type=int, default=524_288)
    parser.add_argument("--save-every-min", type=float, default=12.0)
    parser.add_argument("--resume", action="store_true", help="Auto-resume from <run-dir>/latest.pt if present")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile on dense transformer blocks")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on steps (for smoke tests)")
    args = parser.parse_args()

    signal.signal(signal.SIGUSR1, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)

    rank, world_size, local_rank, device = setup_distributed()
    is_main = rank == 0

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    assert args.global_batch_tokens % args.ctx_len == 0
    global_batch_seqs = args.global_batch_tokens // args.ctx_len
    seqs_per_micro_all_ranks = args.micro_batch_size * world_size
    assert global_batch_seqs % seqs_per_micro_all_ranks == 0, (
        f"global_batch_seqs={global_batch_seqs} must be divisible by micro_batch*world_size={seqs_per_micro_all_ranks}"
    )
    grad_accum = global_batch_seqs // seqs_per_micro_all_ranks
    total_steps = math.ceil(args.tokens / args.global_batch_tokens)
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(round(total_steps * args.warmup_frac)))

    cfg = make_config(args.variant)
    cfg.ctx_len = args.ctx_len
    raw_model = BirdshotModel(cfg).to(device)
    if raw_model.engram is not None:
        cid, ws = load_engram_luts(args.luts_path)
        raw_model.engram.load_lut_arrays(cid, ws)
        if args.freeze_engram:
            raw_model.engram.table.weight.requires_grad_(False)

    if is_main:
        pb = raw_model.param_breakdown()
        print(
            f"[train] variant={args.variant} world_size={world_size} global_batch_tok={args.global_batch_tokens:,} "
            f"(seqs={global_batch_seqs}, mb={args.micro_batch_size}, grad_accum={grad_accum}) "
            f"total_steps={total_steps:,} warmup={warmup_steps}",
            flush=True,
        )
        print(f"[train] params={pb}", flush=True)

    # Optional resume or Engram transplant from Stage-0 teacher
    start_step = 0
    tokens_seen = 0
    best_val_nll = float("inf")
    latest_path = args.run_dir / "latest.pt"
    resumed_ckpt = None
    if args.resume and latest_path.exists():
        resumed_ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(resumed_ckpt["model"])
        start_step = int(resumed_ckpt["step"])
        tokens_seen = int(resumed_ckpt["tokens_seen"])
        best_val_nll = float(resumed_ckpt.get("best_val_nll", float("inf")))
        if is_main:
            print(f"[train] RESUMED from {latest_path} at step={start_step} tokens={tokens_seen:,}", flush=True)
    elif args.transplant_engram and args.teacher_ckpt is not None and raw_model.engram is not None:
        t_ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
        raw_model.transplant_engram_from(t_ckpt["model"])
        del t_ckpt
        if is_main:
            print(f"[train] transplanted sculpted 256 MiB Engram table from {args.teacher_ckpt}", flush=True)

    # Load frozen Stage-0 teacher if distilling
    teacher = load_teacher_model(args.teacher_ckpt, device) if args.teacher_ckpt is not None else None
    if teacher is not None:
        if not args.no_compile and device.type == "cuda":
            compile_model_blocks(teacher)
        if is_main:
            print(f"[train] loaded frozen Stage-0 teacher from {args.teacher_ckpt} (kd_alpha={args.kd_alpha}, T={args.kd_temp})", flush=True)

    # Compile dense transformer blocks AFTER state_dict loading/transplanting (keeps sparse Engram eager)
    if not args.no_compile and device.type == "cuda":
        compile_model_blocks(raw_model)
        if is_main:
            print(f"[train] compiled {len(raw_model.blocks)} transformer blocks via torch.compile", flush=True)

    # Setup DDP (ignoring sparse engram.table.weight, synced manually via coalesced all_gather)
    if world_size > 1:
        if raw_model.engram is not None and raw_model.engram.table.weight.requires_grad:
            DDP._set_params_and_buffers_to_ignore_for_model(raw_model, ["engram.table.weight"])
        # find_unused_parameters=True is required for LoopLM dynamic R in {1, 2, 3}
        model: torch.nn.Module = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=True)
    else:
        model = raw_model

    muon_p, adam_decay_p, adam_nodecay_p, engram_p = split_params_for_optimizers(raw_model)
    optimizers: dict[str, tuple[torch.optim.Optimizer, float]] = {}
    if muon_p:
        optimizers["muon"] = (
            Muon(muon_p, lr=args.muon_lr, momentum=0.95, nesterov=True, weight_decay=args.weight_decay),
            args.muon_lr,
        )
    adam_groups = []
    if adam_decay_p:
        adam_groups.append({"params": adam_decay_p, "weight_decay": args.weight_decay})
    if adam_nodecay_p:
        adam_groups.append({"params": adam_nodecay_p, "weight_decay": 0.0})
    if adam_groups:
        optimizers["adamw"] = (
            torch.optim.AdamW(adam_groups, lr=args.adam_lr, betas=(0.9, 0.95), fused=(device.type == "cuda")),
            args.adam_lr,
        )
    if engram_p:
        optimizers["engram"] = (
            torch.optim.SparseAdam(engram_p, lr=args.engram_lr, betas=(0.9, 0.99)),
            args.engram_lr,
        )

    if resumed_ckpt is not None and "optimizers" in resumed_ckpt:
        for k, (opt, _) in optimizers.items():
            if k in resumed_ckpt["optimizers"]:
                opt.load_state_dict(resumed_ckpt["optimizers"][k])
        del resumed_ckpt

    dense_params = muon_p + adam_decay_p + adam_nodecay_p
    sampler = BirdshotBatchSampler(
        fineweb_dir=args.fineweb_dir,
        ctx_len=args.ctx_len,
        kiwix_dir=args.kiwix_dir if args.kiwix_mix > 0 else None,
        kiwix_mix=args.kiwix_mix,
        seed=args.seed,
    )

    if is_main:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        (args.run_dir / "config.json").write_text(json.dumps({
            "variant": args.variant,
            "config": asdict(raw_model.cfg),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        }, indent=2))
    metrics_path = args.run_dir / "metrics.jsonl"

    last_save_t = time.time()
    t_log = time.perf_counter()
    log_tokens = 0
    log_ce_sum = 0.0
    log_kl_sum = 0.0
    log_steps = 0

    def run_validation(step_num: int) -> dict[str, Any]:
        nonlocal best_val_nll
        raw_model.eval()
        fw_val = args.fineweb_dir / "val.bin"
        kw_val = args.kiwix_dir / "val.bin"
        loops_eval = (1, 2, 3) if raw_model.is_looped else (1,)
        engram_eval = (True, False) if raw_model.engram is not None else (False,)
        fw_res = eval_val_nll(
            raw_model, fw_val, ctx_len=args.ctx_len, max_tokens=args.eval_tokens,
            batch_size=args.micro_batch_size, loops_list=loops_eval, engram_modes=engram_eval, device=device,
        )
        kw_res = None
        if kw_val.exists():
            kw_res = eval_val_nll(
                raw_model, kw_val, ctx_len=args.ctx_len, max_tokens=min(args.eval_tokens, 262_144),
                batch_size=args.micro_batch_size, loops_list=(raw_model.cfg.default_loops,), engram_modes=engram_eval, device=device,
            )
        raw_model.train()
        primary_key = f"engram_{'on' if raw_model.engram is not None else 'off'}_R{raw_model.cfg.default_loops}"
        val_nll = fw_res["runs"][primary_key]["nll"]
        is_best = val_nll < best_val_nll
        if is_best:
            best_val_nll = val_nll
        rec = {
            "event": "val",
            "step": step_num,
            "tokens_seen": tokens_seen,
            "fineweb_val": fw_res["runs"],
            "kiwix_val": kw_res["runs"] if kw_res else None,
            "best_val_nll": best_val_nll,
        }
        with open(metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[val step={step_num}] fineweb={fw_res['runs']} kiwix={kw_res['runs'] if kw_res else None}", flush=True)
        return {"val_nll": val_nll, "is_best": is_best, "rec": rec}

    model.train()

    for step in range(start_step, total_steps):
        lr_mult = cosine_lr_mult(step, total_steps, warmup_steps, args.min_lr_ratio)
        set_optimizer_lrs(optimizers, lr_mult)
        for opt, _ in optimizers.values():
            opt.zero_grad(set_to_none=True)

        # Deterministic per-step loop count R (identical across ranks & resume!)
        if raw_model.is_looped:
            u = ((step * 2654435761 + args.seed * 17) & 0xFFFF) / 65536.0
            step_loops = 1 if u < 0.15 else (2 if u < 0.75 else 3)
        else:
            step_loops = 1

        step_ce = 0.0
        step_kl = 0.0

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

            ko_mask = None
            if raw_model.engram is not None and args.engram_knockout_prob > 0.0:
                ko_mask = torch.rand((xb.size(0),), device=device) < args.engram_knockout_prob

            sync_ctx = model.no_sync() if (world_size > 1 and micro < grad_accum - 1) else contextlib.nullcontext()
            with sync_ctx:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    if raw_model.is_looped and step_loops > 1 and args.aux_loop_weight > 0.0:
                        logits, ce_loss, all_loop_logits = model(
                            xb,
                            loops=step_loops,
                            return_all_loops=True,
                            targets=yb,
                            engram_knockout_mask=ko_mask,
                            freeze_engram_table=args.freeze_engram,
                        )
                        aux_ce = sum(
                            F.cross_entropy(l.reshape(-1, l.size(-1)), yb.reshape(-1))
                            for l in all_loop_logits[:-1]
                        ) / len(all_loop_logits[:-1])
                        loss = ce_loss + args.aux_loop_weight * aux_ce
                    else:
                        logits, ce_loss = model(
                            xb,
                            loops=step_loops,
                            targets=yb,
                            engram_knockout_mask=ko_mask,
                            freeze_engram_table=args.freeze_engram,
                        )
                        loss = ce_loss

                    kl_val = 0.0
                    if teacher is not None and args.kd_alpha > 0.0:
                        with torch.no_grad():
                            t_logits, _ = teacher(xb, engram_knockout_mask=ko_mask)
                        T = args.kd_temp
                        V = logits.size(-1)
                        s_logp = F.log_softmax(logits.float().reshape(-1, V) / T, dim=-1)
                        t_prob = F.softmax(t_logits.float().reshape(-1, V) / T, dim=-1)
                        kl_loss = F.kl_div(s_logp, t_prob, reduction="batchmean", log_target=False) * (T * T)
                        kl_val = float(kl_loss.item())
                        loss = (1.0 - args.kd_alpha) * loss + args.kd_alpha * kl_loss

                (loss / grad_accum).backward()
            step_ce += float(ce_loss.item()) / grad_accum
            step_kl += kl_val / grad_accum

        # Sync sparse Engram grads across DDP ranks if needed
        if raw_model.engram is not None and raw_model.engram.table.weight.requires_grad:
            sync_sparse_grad_ddp(raw_model.engram.table.weight, world_size)

        if args.grad_clip > 0.0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(dense_params, args.grad_clip).item())
        else:
            grad_norm = 0.0

        for opt, _ in optimizers.values():
            opt.step()
        if raw_model.engram is not None and raw_model.engram.table.weight.requires_grad:
            raw_model.engram.clamp_table_()

        tokens_seen += args.global_batch_tokens
        log_tokens += args.global_batch_tokens
        log_ce_sum += step_ce
        log_kl_sum += step_kl
        log_steps += 1

        next_step = step + 1
        if is_main and (next_step % args.log_every == 0 or next_step == 1 or next_step == total_steps):
            dt = time.perf_counter() - t_log
            tok_s = log_tokens / max(dt, 1e-6)
            avg_ce = log_ce_sum / max(1, log_steps)
            avg_kl = log_kl_sum / max(1, log_steps)
            vram_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
            rec = {
                "event": "train",
                "step": next_step,
                "total_steps": total_steps,
                "tokens_seen": tokens_seen,
                "ce": round(avg_ce, 5),
                "ppl": round(math.exp(min(avg_ce, 20.0)), 3),
                "kl": round(avg_kl, 5),
                "grad_norm": round(grad_norm, 4),
                "lr_mult": round(lr_mult, 4),
                "loops": step_loops,
                "tok_s": round(tok_s, 1),
                "vram_gb": round(vram_gb, 2),
            }
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[step {next_step:5d}/{total_steps}] tok={tokens_seen/1e9:.3f}B | ce={avg_ce:.4f} (ppl={rec['ppl']:.2f}) "
                f"kl={avg_kl:.4f} gnorm={grad_norm:.2f} lr={lr_mult:.3f} R={step_loops} | {tok_s/1e3:.1f}K tok/s | vram={vram_gb:.2f}GB",
                flush=True,
            )
            t_log = time.perf_counter()
            log_tokens = 0
            log_ce_sum = 0.0
            log_kl_sum = 0.0
            log_steps = 0

        if next_step % args.eval_every == 0 or next_step == total_steps:
            if is_main:
                vres = run_validation(next_step)
                if vres["is_best"]:
                    save_checkpoint_atomic(
                        args.run_dir, "best", next_step, tokens_seen, raw_model, optimizers,
                        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, best_val_nll,
                    )
            if world_size > 1:
                dist.barrier()

        now = time.time()
        should_save = (now - last_save_t) >= args.save_every_min * 60.0 or _STOP_REQUESTED or next_step == total_steps
        if world_size > 1:
            flag = torch.tensor([1 if should_save else 0, 1 if _STOP_REQUESTED else 0], dtype=torch.int32, device=device)
            dist.broadcast(flag, src=0)
            should_save = bool(flag[0].item())
            stop_now = bool(flag[1].item())
        else:
            stop_now = _STOP_REQUESTED

        if should_save:
            if is_main:
                tag = "final" if next_step == total_steps else f"step_{next_step:06d}"
                p = save_checkpoint_atomic(
                    args.run_dir, tag, next_step, tokens_seen, raw_model, optimizers,
                    {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, best_val_nll,
                )
                # Keep only latest 2 rolling step_* checkpoints to save disk
                step_ckpts = sorted(args.run_dir.glob("step_*.pt"))
                for old in step_ckpts[:-2]:
                    old.unlink(missing_ok=True)
                print(f"[ckpt] saved {p} (tokens={tokens_seen:,}, best_val_nll={best_val_nll:.4f})", flush=True)
            last_save_t = now
            if world_size > 1:
                dist.barrier()
            if stop_now:
                if is_main:
                    print(f"[train] clean preemption exit at step={next_step}", flush=True)
                break

    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
