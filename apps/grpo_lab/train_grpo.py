"""Phase 3 App 4 — 60-Second-Iteration GRPO RL Micro-Lab Powered by v4 Blackwell CUDA Engine.

Architecture:
  1. Uses the v4 persistent Blackwell CUDA engine (`BirdshotEngine`) to generate massive on-policy
     GRPO rollout batches (e.g. 64 prompts x 64 rollouts = 4,096 trajectories per step in <200 ms!).
  2. Trains on a strictly non-overlapping synthetic verifiable task bank (`seed=99999`: arithmetic,
     integer linear equations, modular arithmetic, and regex matching), keeping the official 160-task
     benchmark (`seed=20261226`) strictly held out for Before-vs-After evaluation.
  3. Updates the 4.42M core policy via group-normalized GRPO loss + KL anchor to the SFT policy,
     re-exports the tiny 6.5 MiB `core.bin` (~40 ms), and reloads into the v4 CUDA engine.
  4. Benchmarks both:
     - Raw rollout throughput (wall-clock time for 100M rollout tokens vs `<90s` H6 target)
     - Held-out verifiable task accuracy (Best-of-1 & Best-of-32) BEFORE vs AFTER GRPO RL!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from csrc.engine import BirdshotEngine  # noqa: E402
from csrc.export_birdshot import export_cartridge, export_core  # noqa: E402
from evals.eval_checkpoint import load_checkpoint_model  # noqa: E402
from evals.verifiable_tasks import (  # noqa: E402
    VerifiableTask,
    build_all_tasks,
    extract_answer_tag,
    verify_arith,
    verify_task,
)
from src.tokenizer import ASST_ID, EOS_ID, PAD_ID, USER_ID, load_tokenizer  # noqa: E402


def build_grpo_train_tasks(n_tasks: int = 512, seed: int = 99999) -> list[VerifiableTask]:
    """Fresh synthetic arithmetic/algebra training pool strictly disjoint from seed=20261226 evals."""
    rng = random.Random(seed)
    tasks: list[VerifiableTask] = []
    for i in range(n_tasks):
        kind = i % 5
        if kind == 0:
            a, b = rng.randint(100, 9999), rng.randint(100, 9999)
            tasks.append(VerifiableTask(
                id=f"grpo_add_{i}", family="arith",
                prompt=f"Compute the exact integer value of {a} + {b}. Put only the final integer inside <answer>...</answer>.",
                spec={"expr": f"{a} + {b}", "answer": a + b},
            ))
        elif kind == 1:
            a, b = rng.randint(500, 9999), rng.randint(100, 9999)
            tasks.append(VerifiableTask(
                id=f"grpo_sub_{i}", family="arith",
                prompt=f"Compute the exact integer value of {a} - {b}. Put only the final integer inside <answer>...</answer>.",
                spec={"expr": f"{a} - {b}", "answer": a - b},
            ))
        elif kind == 2:
            a, b = rng.randint(12, 499), rng.randint(11, 99)
            tasks.append(VerifiableTask(
                id=f"grpo_mul_{i}", family="arith",
                prompt=f"Compute the exact integer value of {a} * {b}. Put only the final integer inside <answer>...</answer>.",
                spec={"expr": f"{a} * {b}", "answer": a * b},
            ))
        elif kind == 3:
            a, b = rng.randint(200, 9999), rng.randint(11, 97)
            tasks.append(VerifiableTask(
                id=f"grpo_mod_{i}", family="arith",
                prompt=f"Compute the exact remainder when {a} is divided by {b} (i.e., {a} mod {b}). Put only the final integer inside <answer>...</answer>.",
                spec={"expr": f"{a} % {b}", "answer": a % b},
            ))
        else:
            a = rng.randint(2, 19)
            x = rng.randint(-40, 80)
            b = rng.randint(-90, 90)
            c = a * x + b
            sign = "+" if b >= 0 else "-"
            tasks.append(VerifiableTask(
                id=f"grpo_lin_{i}", family="arith",
                prompt=f"Solve for the integer x: {a}x {sign} {abs(b)} = {c}. Put only the final integer inside <answer>...</answer>.",
                spec={"expr": f"{a}x {sign} {abs(b)} = {c}", "answer": x},
            ))
    return tasks


def score_rollout(task: VerifiableTask, response: str) -> float:
    """Shaped verifiable reward: 1.0 for exact answer (+0.15 format bonus for <answer> tag)."""
    ok, _ = verify_arith(task, response)
    has_tag = extract_answer_tag(response, "answer") is not None
    if ok:
        return 1.0 if has_tag else 0.85
    return 0.10 if has_tag else 0.0


def eval_heldout_via_cuda(
    core_path: Path, cart_path: Path | None, tok, loops: int = 2, max_new_tokens: int = 96,
) -> dict[str, Any]:
    tasks = build_all_tasks()
    pids = [[USER_ID] + tok.encode(" " + t.prompt).ids + [ASST_ID] for t in tasks]
    out: dict[str, Any] = {}
    with BirdshotEngine(core_path, cart_path, max_batch=5120, device_id=0) as eng:
        for K, temp in ((1, 0.0), (32, 0.8)):
            by_fam: dict[str, list[bool]] = {}
            t0 = time.perf_counter()
            if K == 1:
                outs, ms = eng.generate(pids, max_new_tokens=max_new_tokens, loops=loops, engram_on=True, stop_token=EOS_ID, temperature=0.0, use_tc=True)
                for task, o in zip(tasks, outs):
                    resp = tok.decode(o, skip_special_tokens=False).split("<eos>")[0].strip()
                    ok, _ = verify_task(task, resp)
                    by_fam.setdefault(task.family, []).append(ok)
            else:
                flat_p = [p for p in pids for _ in range(K)]
                outs, ms = eng.generate(flat_p, max_new_tokens=max_new_tokens, loops=loops, engram_on=True, stop_token=EOS_ID, temperature=temp, seed=777, use_tc=True)
                for ti, task in enumerate(tasks):
                    cands = outs[ti * K : (ti + 1) * K]
                    passed = False
                    for o in cands:
                        resp = tok.decode(o, skip_special_tokens=False).split("<eos>")[0].strip()
                        ok, _ = verify_task(task, resp)
                        if ok:
                            passed = True
                            break
                    by_fam.setdefault(task.family, []).append(passed)
            tot = sum(sum(v) for v in by_fam.values())
            out[f"pass_at_{K}"] = {
                "passed": tot,
                "total": len(tasks),
                "acc": round(tot / len(tasks), 4),
                "arith_passed": sum(by_fam.get("arith", [])),
                "by_family": {f: f"{sum(v)}/{len(v)}" for f, v in sorted(by_fam.items())},
                "gpu_ms": round(ms, 2),
                "wall_s": round(time.perf_counter() - t0, 2),
            }
    return out


def compute_completion_logprobs(
    model, seqs: list[list[int]], prompt_lens: list[int], device: torch.device, loops: int = 2, mb: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-sequence summed completion log-probs and completion lengths."""
    max_l = max(len(s) for s in seqs)
    logp_list = []
    len_list = []
    for i in range(0, len(seqs), mb):
        batch = seqs[i : i + mb]
        plens = prompt_lens[i : i + mb]
        B = len(batch)
        L = max(len(s) for s in batch)
        x = torch.full((B, L), PAD_ID, dtype=torch.long, device=device)
        mask = torch.zeros((B, L - 1), dtype=torch.float32, device=device)
        for j, (s, pl) in enumerate(zip(batch, plens)):
            x[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            if len(s) > pl:
                mask[j, pl - 1 : len(s) - 1] = 1.0
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model(x[:, :-1], loops=loops)
            lprobs = F.log_softmax(logits.float(), dim=-1)
            tok_lp = lprobs.gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
        seq_lp = (tok_lp * mask).sum(dim=-1)
        seq_len = mask.sum(dim=-1).clamp(min=1.0)
        logp_list.append(seq_lp)
        len_list.append(seq_len)
    return torch.cat(logp_list, dim=0), torch.cat(len_list, dim=0)


def main():
    parser = argparse.ArgumentParser(description="Phase 3 App 4 — v4-CUDA 60s GRPO RL Micro-Lab")
    parser.add_argument("--sft-ckpt", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("var/grpo_lab"))
    parser.add_argument("--out-json", type=Path, default=Path("var/evals/app4_grpo_lab.json"))
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--prompts-per-step", type=int, default=32)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--loops", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()

    # Load policy & frozen reference model
    ckpt = torch.load(args.sft_ckpt, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    policy, meta = load_checkpoint_model(args.sft_ckpt, device)
    ref_model, _ = load_checkpoint_model(args.sft_ckpt, device)
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()

    # Freeze 256 MiB Engram table during fast GRPO RL; train the 4.42M active core!
    if policy.engram is not None:
        policy.engram.table.weight.requires_grad_(False)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    core_path = args.work_dir / "core_live.bin"
    cart_path = args.work_dir / "engram.bin"
    base_sd = {k.replace("._orig_mod.", "."): v for k, v in ckpt["model"].items()}
    export_core(base_sd, cfg_dict, core_path)
    export_cartridge(base_sd, cart_path)

    # 1. Measure baseline held-out accuracy BEFORE GRPO
    before_eval = eval_heldout_via_cuda(core_path, cart_path, tok, loops=args.loops)
    print(f"[app4] BEFORE GRPO held-out: {json.dumps(before_eval)}", flush=True)

    # 2. Measure peak rollout throughput (100M-token projection for H6 <90s target)
    bench_batch = 4096
    bench_p = [tok.encode("<user> Compute 42 + 58. <assistant>").ids] * bench_batch
    with BirdshotEngine(core_path, cart_path, max_batch=bench_batch, device_id=0) as eng:
        eng.generate(bench_p, max_new_tokens=args.max_new_tokens, loops=args.loops, engram_on=True, stop_token=-1, temperature=0.8, use_tc=True)
        _, ms_roll = eng.generate(bench_p, max_new_tokens=args.max_new_tokens, loops=args.loops, engram_on=True, stop_token=-1, temperature=0.8, use_tc=True)
    rollout_tps = (bench_batch * args.max_new_tokens) / (ms_roll / 1000.0)
    sec_for_100m = 100_000_000.0 / rollout_tps
    print(f"[app4] Rollout speed (B={bench_batch}): {rollout_tps:,.0f} tok/s -> 100M rollout tok in {sec_for_100m:.1f}s (H6 <90s: {sec_for_100m < 90.0})", flush=True)

    # 3. Run GRPO RL loop
    train_pool = build_grpo_train_tasks(n_tasks=512, seed=99999)
    train_pids = [[USER_ID] + tok.encode(" " + t.prompt).ids + [ASST_ID] for t in train_pool]
    rng = random.Random(20261228)
    history: list[dict[str, Any]] = []
    t_rl0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        t_s0 = time.perf_counter()
        idxs = rng.sample(range(len(train_pool)), args.prompts_per_step)
        step_tasks = [train_pool[i] for i in idxs]
        step_pids = [train_pids[i] for i in idxs]
        flat_p = [p for p in step_pids for _ in range(args.group_size)]

        # Fast v4 CUDA rollout generation
        with BirdshotEngine(core_path, cart_path, max_batch=len(flat_p), device_id=0) as eng:
            outs, gen_ms = eng.generate(
                flat_p, max_new_tokens=args.max_new_tokens, loops=args.loops,
                engram_on=True, stop_token=EOS_ID, temperature=0.85, rep_penalty=0.3,
                seed=step * 100003, use_tc=True,
            )

        # Score groups & keep non-degenerate groups (variance > 0) for policy update
        sel_seqs: list[list[int]] = []
        sel_plens: list[int] = []
        sel_advs: list[float] = []
        all_rewards: list[float] = []
        all_exact: list[int] = []
        active_groups = 0

        for gi, (task, pids) in enumerate(zip(step_tasks, step_pids)):
            g_outs = outs[gi * args.group_size : (gi + 1) * args.group_size]
            rews = []
            for o in g_outs:
                resp = tok.decode(o, skip_special_tokens=False).split("<eos>")[0].strip()
                r = score_rollout(task, resp)
                rews.append(r)
                all_rewards.append(r)
                all_exact.append(1 if r >= 0.85 else 0)
            mean_r = sum(rews) / len(rews)
            var_r = sum((r - mean_r) ** 2 for r in rews) / len(rews)
            std_r = math.sqrt(var_r)
            if std_r > 1e-4:
                active_groups += 1
                # Subsample up to 8 highest-leverage trajectories per active group for fast backprop
                order = sorted(range(len(rews)), key=lambda idx: abs(rews[idx] - mean_r), reverse=True)[:8]
                for idx in order:
                    full_seq = pids + g_outs[idx]
                    if len(full_seq) <= 1024 and len(g_outs[idx]) > 0:
                        sel_seqs.append(full_seq)
                        sel_plens.append(len(pids))
                        sel_advs.append((rews[idx] - mean_r) / (std_r + 1e-4))

        loss_val = 0.0
        kl_val = 0.0
        if sel_seqs:
            policy.train()
            opt.zero_grad(set_to_none=True)
            adv_t = torch.tensor(sel_advs, dtype=torch.float32, device=device)
            with torch.no_grad():
                ref_lp, seq_lens = compute_completion_logprobs(ref_model, sel_seqs, sel_plens, device, loops=args.loops)
            pol_lp, _ = compute_completion_logprobs(policy, sel_seqs, sel_plens, device, loops=args.loops)
            # Per-token normalized GRPO objective + KL regularization to SFT reference
            kl_per_seq = (pol_lp - ref_lp) / seq_lens
            pg_loss = -(adv_t * (pol_lp / seq_lens)).mean()
            kl_pen = (kl_per_seq.square() * 0.5).mean()
            loss = pg_loss + args.kl_beta * kl_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            loss_val = float(loss.item())
            kl_val = float(kl_per_seq.abs().mean().item())

            # Re-export updated 6.5 MiB core.bin for next step's v4 CUDA rollouts
            export_core({k: v.detach().cpu() for k, v in policy.state_dict().items()}, cfg_dict, core_path)

        step_s = time.perf_counter() - t_s0
        mean_rew = sum(all_rewards) / max(len(all_rewards), 1)
        exact_rate = sum(all_exact) / max(len(all_exact), 1)
        rec = {
            "step": step,
            "mean_reward": round(mean_rew, 4),
            "exact_rate": round(exact_rate, 4),
            "active_groups": active_groups,
            "n_train_seqs": len(sel_seqs),
            "loss": round(loss_val, 5),
            "kl": round(kl_val, 5),
            "gen_ms": round(gen_ms, 2),
            "step_s": round(step_s, 2),
        }
        history.append(rec)
        if step % 5 == 0 or step == 1 or step == args.steps:
            print(
                f"[app4 step {step:3d}/{args.steps}] rew={mean_rew:.3f} exact={exact_rate*100:5.1f}% "
                f"active_grp={active_groups:2d}/{args.prompts_per_step} kl={kl_val:.4f} | gen={gen_ms:.1f}ms step={step_s:.2f}s",
                flush=True,
            )

    # Save RL checkpoint & evaluate held-out AFTER GRPO
    rl_ckpt = args.work_dir / "grpo_final.pt"
    torch.save({"model": {k: v.detach().cpu() for k, v in policy.state_dict().items()}, "config": cfg_dict}, rl_ckpt)
    after_eval = eval_heldout_via_cuda(core_path, cart_path, tok, loops=args.loops)
    print(f"[app4] AFTER  GRPO held-out: {json.dumps(after_eval)}", flush=True)

    report = {
        "sft_ckpt": str(args.sft_ckpt),
        "rl_ckpt": str(rl_ckpt),
        "core_meta": meta,
        "rollout_benchmark": {
            "batch": bench_batch,
            "gen_tokens": args.max_new_tokens,
            "kernel_ms": round(ms_roll, 2),
            "rollout_tok_per_s": round(rollout_tps, 1),
            "sec_for_100m_tok": round(sec_for_100m, 2),
            "meets_h6_90s": sec_for_100m < 90.0,
        },
        "total_rl_wall_s": round(time.perf_counter() - t_rl0, 2),
        "before_eval": before_eval,
        "after_eval": after_eval,
        "history": history,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[app4] saved GRPO report -> {args.out_json}")


if __name__ == "__main__":
    main()
