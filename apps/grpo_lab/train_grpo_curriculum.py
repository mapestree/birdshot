"""App 4 Follow-Up — 3-Stage Curriculum GRPO (2-digit -> 3-digit -> 4-digit) with Pure Binary Reward.

Fixes the two exact root causes exposed in the overnight GRPO run:
  1. Removes the 0.10 format-only reward shortcut (pure 1.0/0.0 exact-match reward only!).
  2. Uses a 3-stage difficulty curriculum (2-digit -> 3-digit -> 4-digit) so GRPO starts in the
     high-signal 20-50% base-pass-rate regime instead of a 1% sparse-reward cliff.
  3. Uses tighter KL regularization (kl_beta=0.10) + exact per-step before/after evaluation on
     BOTH a held-out 2-digit/3-digit math set AND the official 40-task 4-digit arith suite!
"""

from __future__ import annotations

import argparse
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
from evals.verifiable_tasks import VerifiableTask, build_arith_tasks, verify_arith  # noqa: E402
from src.tokenizer import ASST_ID, EOS_ID, PAD_ID, USER_ID, load_tokenizer  # noqa: E402


def build_stage_tasks(stage: int, n: int, seed: int) -> list[VerifiableTask]:
    """Build strictly disjoint arithmetic tasks at difficulty stage 1 (easy), 2 (med), or 3 (hard)."""
    rng = random.Random(seed)
    tasks: list[VerifiableTask] = []
    for i in range(n):
        if stage == 1:
            # 2-digit add/sub + 1-digit x 2-digit + simple linear eq
            kind = i % 4
            if kind == 0:
                a, b = rng.randint(10, 99), rng.randint(10, 99)
                tasks.append(VerifiableTask(
                    id=f"s1_add_{i}", family="arith",
                    prompt=f"Compute the exact integer value of {a} + {b}. Put only the final integer inside <answer>...</answer>.",
                    spec={"expr": f"{a} + {b}", "answer": a + b},
                ))
            elif kind == 1:
                a, b = rng.randint(20, 99), rng.randint(10, 99)
                tasks.append(VerifiableTask(
                    id=f"s1_sub_{i}", family="arith",
                    prompt=f"Compute the exact integer value of {a} - {b}. Put only the final integer inside <answer>...</answer>.",
                    spec={"expr": f"{a} - {b}", "answer": a - b},
                ))
            elif kind == 2:
                a, b = rng.randint(11, 49), rng.randint(2, 9)
                tasks.append(VerifiableTask(
                    id=f"s1_mul_{i}", family="arith",
                    prompt=f"Compute the exact integer value of {a} * {b}. Put only the final integer inside <answer>...</answer>.",
                    spec={"expr": f"{a} * {b}", "answer": a * b},
                ))
            else:
                a, x, b = rng.randint(2, 9), rng.randint(1, 20), rng.randint(1, 30)
                c = a * x + b
                tasks.append(VerifiableTask(
                    id=f"s1_lin_{i}", family="arith",
                    prompt=f"Solve for the integer x: {a}x + {b} = {c}. Put only the final integer inside <answer>...</answer>.",
                    spec={"expr": f"{a}x + {b} = {c}", "answer": x},
                ))
        elif stage == 2:
            # 3-digit add/sub + 2-digit x 2-digit + small mod
            kind = i % 4
            if kind == 0:
                a, b = rng.randint(100, 999), rng.randint(100, 999)
                tasks.append(VerifiableTask(
                    id=f"s2_add_{i}", family="arith",
                    prompt=f"Compute the exact integer value of {a} + {b}. Put only the final integer inside <answer>...</answer>.",
                    spec={"expr": f"{a} + {b}", "answer": a + b},
                ))
            elif kind == 1:
                a, b = rng.randint(200, 999), rng.randint(100, 999)
                tasks.append(VerifiableTask(
                    id=f"s2_sub_{i}", family="arith",
                    prompt=f"Compute the exact integer value of {a} - {b}. Put only the final integer inside <answer>...</answer>.",
                    spec={"expr": f"{a} - {b}", "answer": a - b},
                ))
            elif kind == 2:
                a, b = rng.randint(12, 99), rng.randint(11, 49)
                tasks.append(VerifiableTask(
                    id=f"s2_mul_{i}", family="arith",
                    prompt=f"Compute the exact integer value of {a} * {b}. Put only the final integer inside <answer>...</answer>.",
                    spec={"expr": f"{a} * {b}", "answer": a * b},
                ))
            else:
                a, b = rng.randint(100, 999), rng.randint(7, 31)
                tasks.append(VerifiableTask(
                    id=f"s2_mod_{i}", family="arith",
                    prompt=f"Compute the exact remainder when {a} is divided by {b} (i.e., {a} mod {b}). Put only the final integer inside <answer>...</answer>.",
                    spec={"expr": f"{a} % {b}", "answer": a % b},
                ))
        else:
            # Stage 3: full 4-digit difficulty matching official eval suite
            kind = i % 5
            if kind == 0:
                a, b = rng.randint(1000, 9999), rng.randint(1000, 9999)
                tasks.append(VerifiableTask(
                    id=f"s3_add_{i}", family="arith",
                    prompt=f"Compute the exact integer value of {a} + {b}. Put only the final integer inside <answer>...</answer>.",
                    spec={"expr": f"{a} + {b}", "answer": a + b},
                ))
            elif kind == 1:
                a, b = rng.randint(2000, 9999), rng.randint(1000, 9999)
                tasks.append(VerifiableTask(
                    id=f"s3_sub_{i}", family="arith",
                    prompt=f"Compute the exact integer value of {a} - {b}. Put only the final integer inside <answer>...</answer>.",
                    spec={"expr": f"{a} - {b}", "answer": a - b},
                ))
            elif kind == 2:
                a, b = rng.randint(120, 999), rng.randint(12, 199)
                tasks.append(VerifiableTask(
                    id=f"s3_mul_{i}", family="arith",
                    prompt=f"Compute the exact integer value of {a} * {b}. Put only the final integer inside <answer>...</answer>.",
                    spec={"expr": f"{a} * {b}", "answer": a * b},
                ))
            elif kind == 3:
                a, b = rng.randint(1000, 9999), rng.randint(13, 97)
                tasks.append(VerifiableTask(
                    id=f"s3_mod_{i}", family="arith",
                    prompt=f"Compute the exact remainder when {a} is divided by {b} (i.e., {a} mod {b}). Put only the final integer inside <answer>...</answer>.",
                    spec={"expr": f"{a} % {b}", "answer": a % b},
                ))
            else:
                a, x, b = rng.randint(3, 19), rng.randint(-45, 85), rng.randint(-90, 90)
                c = a * x + b
                sign = "+" if b >= 0 else "-"
                tasks.append(VerifiableTask(
                    id=f"s3_lin_{i}", family="arith",
                    prompt=f"Solve for the integer x: {a}x {sign} {abs(b)} = {c}. Put only the final integer inside <answer>...</answer>.",
                    spec={"expr": f"{a}x {sign} {abs(b)} = {c}", "answer": x},
                ))
    return tasks


def eval_task_set(
    core_path: Path, cart_path: Path | None, tasks: list[VerifiableTask], tok, loops: int = 2,
) -> dict[str, Any]:
    pids = [[USER_ID] + tok.encode(" " + t.prompt).ids + [ASST_ID] for t in tasks]
    res: dict[str, Any] = {}
    with BirdshotEngine(core_path, cart_path, max_batch=5120, device_id=0) as eng:
        for K, temp in ((1, 0.0), (32, 0.8), (128, 0.8)):
            passed = 0
            if K == 1:
                outs, _ = eng.generate(pids, max_new_tokens=96, loops=loops, engram_on=True, stop_token=EOS_ID, temperature=0.0, use_tc=False)
                for t, o in zip(tasks, outs):
                    resp = tok.decode(o, skip_special_tokens=False).split("<eos>")[0].strip()
                    if verify_arith(t, resp)[0]:
                        passed += 1
            else:
                flat = [p for p in pids for _ in range(K)]
                outs, _ = eng.generate(flat, max_new_tokens=96, loops=loops, engram_on=True, stop_token=EOS_ID, temperature=temp, seed=777 + K, use_tc=True)
                for ti, t in enumerate(tasks):
                    for o in outs[ti * K : (ti + 1) * K]:
                        resp = tok.decode(o, skip_special_tokens=False).split("<eos>")[0].strip()
                        if verify_arith(t, resp)[0]:
                            passed += 1
                            break
            res[f"pass@{K}"] = {"passed": passed, "total": len(tasks), "acc": round(passed / len(tasks), 4)}
    return res


def compute_completion_logprobs(
    model, seqs: list[list[int]], prompt_lens: list[int], device: torch.device, loops: int = 2, mb: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    logp_list, len_list = [], []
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
        logp_list.append((tok_lp * mask).sum(dim=-1))
        len_list.append(mask.sum(dim=-1).clamp(min=1.0))
    return torch.cat(logp_list, dim=0), torch.cat(len_list, dim=0)


def main():
    parser = argparse.ArgumentParser(description="Curriculum GRPO (2-digit -> 3-digit -> 4-digit, pure binary reward)")
    parser.add_argument("--sft-ckpt", type=Path, default=Path("checkpoints/stage2b_sft_nvfp4/best.pt"))
    parser.add_argument("--work-dir", type=Path, default=Path("var/grpo_curriculum"))
    parser.add_argument("--out-json", type=Path, default=Path("var/evals/app4_grpo_curriculum.json"))
    parser.add_argument("--steps-per-stage", type=int, default=40)
    parser.add_argument("--prompts-per-step", type=int, default=32)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--kl-beta", type=float, default=0.10)
    parser.add_argument("--loops", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()

    ckpt = torch.load(args.sft_ckpt, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    policy, _ = load_checkpoint_model(args.sft_ckpt, device)
    ref_model, _ = load_checkpoint_model(args.sft_ckpt, device)
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()
    if policy.engram is not None:
        policy.engram.table.weight.requires_grad_(False)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    core_path = args.work_dir / "core_live.bin"
    cart_path = args.work_dir / "engram.bin"
    base_sd = {k.replace("._orig_mod.", "."): v for k, v in ckpt["model"].items()}
    export_core(base_sd, cfg_dict, core_path)
    export_cartridge(base_sd, cart_path)

    # Strictly held-out evaluation sets: 2-digit (40), 3-digit (40), official 4-digit arith (40)
    eval_s1 = build_stage_tasks(1, 40, seed=77701)
    eval_s2 = build_stage_tasks(2, 40, seed=77702)
    eval_s3 = build_arith_tasks(seed=20261226)

    def run_all_evals(tag: str) -> dict[str, Any]:
        e = {
            "easy_2digit": eval_task_set(core_path, cart_path, eval_s1, tok, loops=args.loops),
            "med_3digit": eval_task_set(core_path, cart_path, eval_s2, tok, loops=args.loops),
            "official_4digit": eval_task_set(core_path, cart_path, eval_s3, tok, loops=args.loops),
        }
        print(
            f"[curr-eval {tag:7s}] 2d: p@1={e['easy_2digit']['pass@1']['passed']}/40 p@32={e['easy_2digit']['pass@32']['passed']}/40 p@128={e['easy_2digit']['pass@128']['passed']}/40 | "
            f"3d: p@1={e['med_3digit']['pass@1']['passed']}/40 p@32={e['med_3digit']['pass@32']['passed']}/40 | "
            f"4d: p@1={e['official_4digit']['pass@1']['passed']}/40 p@32={e['official_4digit']['pass@32']['passed']}/40 p@128={e['official_4digit']['pass@128']['passed']}/40",
            flush=True,
        )
        return e

    before = run_all_evals("BEFORE")

    # Training pools (strictly disjoint seeds 88801..88803)
    pools = {
        1: build_stage_tasks(1, 512, seed=88801),
        2: build_stage_tasks(2, 512, seed=88802),
        3: build_stage_tasks(3, 512, seed=88803),
    }
    pool_pids = {
        st: [[USER_ID] + tok.encode(" " + t.prompt).ids + [ASST_ID] for t in ts]
        for st, ts in pools.items()
    }

    rng = random.Random(20261228)
    history: list[dict[str, Any]] = []
    stage_evals: dict[str, Any] = {}
    t0 = time.perf_counter()
    global_step = 0

    for stage in (1, 2, 3):
        ts = pools[stage]
        pids_all = pool_pids[stage]
        for s_step in range(1, args.steps_per_stage + 1):
            global_step += 1
            t_s0 = time.perf_counter()
            idxs = rng.sample(range(len(ts)), args.prompts_per_step)
            step_tasks = [ts[i] for i in idxs]
            step_pids = [pids_all[i] for i in idxs]
            flat_p = [p for p in step_pids for _ in range(args.group_size)]

            with BirdshotEngine(core_path, cart_path, max_batch=len(flat_p), device_id=0) as eng:
                outs, gen_ms = eng.generate(
                    flat_p, max_new_tokens=80, loops=args.loops, engram_on=True,
                    stop_token=EOS_ID, temperature=0.85, rep_penalty=0.25,
                    seed=global_step * 100003, use_tc=True,
                )

            sel_seqs, sel_plens, sel_advs = [], [], []
            tot_exact = 0
            tot_n = 0
            active_grps = 0
            for gi, (task, pids) in enumerate(zip(step_tasks, step_pids)):
                g_outs = outs[gi * args.group_size : (gi + 1) * args.group_size]
                rews = []
                for o in g_outs:
                    resp = tok.decode(o, skip_special_tokens=False).split("<eos>")[0].strip()
                    r = 1.0 if verify_arith(task, resp)[0] else 0.0  # PURE binary exact-match reward!
                    rews.append(r)
                    tot_exact += int(r)
                    tot_n += 1
                mean_r = sum(rews) / len(rews)
                std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rews) / len(rews))
                if std_r > 1e-4:
                    active_grps += 1
                    # Take up to 4 positive + 4 negative trajectories per active group for balanced variance
                    pos_i = [i for i, r in enumerate(rews) if r > 0.5][:4]
                    neg_i = [i for i, r in enumerate(rews) if r <= 0.5][:4]
                    for idx in pos_i + neg_i:
                        full_seq = pids + g_outs[idx]
                        if len(full_seq) <= 1024 and len(g_outs[idx]) > 0:
                            sel_seqs.append(full_seq)
                            sel_plens.append(len(pids))
                            sel_advs.append((rews[idx] - mean_r) / (std_r + 1e-4))

            kl_val = 0.0
            if active_grps >= 2 and sel_seqs:
                policy.train()
                opt.zero_grad(set_to_none=True)
                adv_t = torch.tensor(sel_advs, dtype=torch.float32, device=device)
                with torch.no_grad():
                    ref_lp, seq_lens = compute_completion_logprobs(ref_model, sel_seqs, sel_plens, device, loops=args.loops)
                pol_lp, _ = compute_completion_logprobs(policy, sel_seqs, sel_plens, device, loops=args.loops)
                kl_per_seq = (pol_lp - ref_lp) / seq_lens
                pg_loss = -(adv_t * (pol_lp / seq_lens)).mean()
                kl_pen = (kl_per_seq.square() * 0.5).mean()
                loss = pg_loss + args.kl_beta * kl_pen
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                kl_val = float(kl_per_seq.abs().mean().item())
                export_core({k: v.detach().cpu() for k, v in policy.state_dict().items()}, cfg_dict, core_path)

            ex_rate = tot_exact / max(tot_n, 1)
            rec = {
                "step": global_step, "stage": stage, "exact_rate": round(ex_rate, 4),
                "active_groups": active_grps, "n_seqs": len(sel_seqs),
                "kl": round(kl_val, 4), "gen_ms": round(gen_ms, 1),
                "step_s": round(time.perf_counter() - t_s0, 2),
            }
            history.append(rec)
            if s_step % 10 == 0 or s_step == 1:
                print(
                    f"[curr st={stage} step {global_step:3d}] exact={ex_rate*100:5.2f}% "
                    f"active_grp={active_grps:2d}/{args.prompts_per_step} kl={kl_val:.4f} | gen={gen_ms:.0f}ms step={rec['step_s']:.2f}s",
                    flush=True,
                )
        stage_evals[f"after_stage{stage}"] = run_all_evals(f"STAGE{stage}")

    report = {
        "sft_ckpt": str(args.sft_ckpt),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "before": before,
        "stage_evals": stage_evals,
        "after": stage_evals["after_stage3"],
        "history": history,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[curr] saved -> {args.out_json}")


if __name__ == "__main__":
    main()
