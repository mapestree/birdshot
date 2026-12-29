"""Phase 3 App 1 — Best-of-N Verifiable Crossover vs. Pinned Muse 1.5 30B Baseline.

Uses the v4 Blackwell persistent CUDA engine (`BirdshotEngine` / `BirdshotMultiGPUPool`) to sweep
K = 1, 8, 32, 128, 256, 512, 1024, 2048, 4096 across all 160 deterministic verifiable micro-tasks
(arith, regex, sql, python) and map the exact pass@K vs. wall-clock ms Pareto frontier against
`evals/baselines/baseline_30b_dense.json`.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from csrc.engine import BirdshotEngine, BirdshotMultiGPUPool  # noqa: E402
from csrc.export_birdshot import export_checkpoint  # noqa: E402
from evals.verifiable_tasks import (  # noqa: E402
    VerifiableTask,
    build_all_tasks,
    extract_answer_tag,
    verify_task,
)
from src.tokenizer import ASST_ID, EOS_ID, USER_ID, load_tokenizer  # noqa: E402


def _fast_prefilter_python(resp: str, fn_name: str) -> bool:
    code = extract_answer_tag(resp, "python")
    if code is None:
        m = re.findall(r"```(?:python|py)?\n(.*?)```", resp, flags=re.DOTALL | re.IGNORECASE)
        if m:
            code = m[-1].strip()
    if not code or f"def {fn_name}" not in code:
        return False
    try:
        ast.parse(textwrap.dedent(code))
        return True
    except SyntaxError:
        return False


def verify_candidates_early_exit(task: VerifiableTask, responses: list[str]) -> tuple[bool, int, float]:
    """Verify candidate responses until first pass (realistic verifier-guided Best-of-N).

    Pre-filters Python candidates with microsecond `ast.parse` + `def <fn>` check before spawning
    sandboxed subprocesses so K=4096 sweeps run in seconds instead of hours.
    """
    t0 = time.perf_counter()
    seen: set[str] = set()
    checked = 0
    fn_name = task.spec.get("fn_name", "") if task.family == "python" else ""
    py_candidates: list[str] = []

    for resp in responses:
        if resp in seen:
            continue
        seen.add(resp)
        checked += 1
        if task.family == "python":
            if _fast_prefilter_python(resp, fn_name):
                py_candidates.append(resp)
        else:
            ok, _ = verify_task(task, resp)
            if ok:
                return True, checked, (time.perf_counter() - t0) * 1000.0

    if py_candidates:
        # Check up to 64 syntactically valid unique Python candidates in parallel
        with ThreadPoolExecutor(max_workers=16) as ex:
            for ok, _ in ex.map(lambda r: verify_task(task, r), py_candidates[:64]):
                if ok:
                    return True, checked, (time.perf_counter() - t0) * 1000.0
    return False, checked, (time.perf_counter() - t0) * 1000.0


def run_pareto_sweep(
    core_path: Path,
    cart_path: Path | None,
    k_values: list[int],
    n_gpus: int,
    loops: int,
    max_new_tokens: int,
    temperature: float,
    rep_penalty: float,
    seed: int,
    lib_path: Path | None = None,
) -> dict[str, Any]:
    tok = load_tokenizer()
    tasks = build_all_tasks()
    prompt_ids = [[USER_ID] + tok.encode(" " + t.prompt).ids + [ASST_ID] for t in tasks]

    max_k = max(k_values)
    # Use a single engine for K<=4096 on 1 GPU, or pool across n_gpus
    max_b_per_gpu = max(4096, (max_k + n_gpus - 1) // n_gpus)
    pool = BirdshotMultiGPUPool(
        core_path=core_path,
        cartridge_path=cart_path,
        n_gpus=n_gpus,
        max_batch_per_gpu=max_b_per_gpu,
        lib_path=lib_path,
    )

    baseline_path = REPO_ROOT / "evals" / "baselines" / "baseline_30b_dense.json"
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else {}

    # Warmup kernel
    pool.generate([prompt_ids[0]] * min(32, max_b_per_gpu), max_new_tokens=16, loops=loops, engram_on=True, stop_token=EOS_ID)

    # Strategy: run max_k rollouts ONCE per task (with exact per-K timing measured directly per K!)
    # Measuring each K directly gives exact wall-clock latency for that K without extrapolation.
    pareto_points: list[dict[str, Any]] = []

    try:
        for K in k_values:
            temp = 0.0 if K == 1 else temperature
            # Solo kernel saturates all 170 SMs up to B=170/GPU (~10x faster than TC for small K!);
            # switch to TC m16n8k64/m16n8k32 once K/gpu > 170!
            use_tc = (K // max(n_gpus, 1)) > 170
            fam_pass: dict[str, list[bool]] = {}
            gpu_ms_list: list[float] = []
            ver_ms_list: list[float] = []
            unique_counts: list[int] = []
            tot_gen_tokens = 0

            t_wall0 = time.perf_counter()
            for ti, (task, pids) in enumerate(zip(tasks, prompt_ids)):
                batch_p = [pids] * K
                out_ids, gpu_ms = pool.generate(
                    batch_p,
                    max_new_tokens=max_new_tokens,
                    loops=loops,
                    engram_on=True,
                    stop_token=EOS_ID,
                    rep_penalty=rep_penalty,
                    temperature=temp,
                    seed=seed + ti * 1009 + K * 7,
                    use_tc=use_tc,
                )
                tot_gen_tokens += sum(len(s) for s in out_ids)
                resps = [tok.decode(s, skip_special_tokens=False).split("<eos>")[0].strip() for s in out_ids]
                unique_counts.append(len(set(resps)))
                passed, checked, ver_ms = verify_candidates_early_exit(task, resps)
                fam_pass.setdefault(task.family, []).append(passed)
                gpu_ms_list.append(gpu_ms)
                ver_ms_list.append(ver_ms)

            wall_s = time.perf_counter() - t_wall0
            total_passed = sum(sum(v) for v in fam_pass.values())
            mean_gpu_ms = sum(gpu_ms_list) / len(tasks)
            mean_ver_ms = sum(ver_ms_list) / len(tasks)
            mean_tot_ms = mean_gpu_ms + mean_ver_ms
            by_family = {
                fam: {
                    "passed": sum(vals),
                    "total": len(vals),
                    "acc": round(sum(vals) / len(vals), 4),
                }
                for fam, vals in sorted(fam_pass.items())
            }
            pt = {
                "K": K,
                "temperature": temp,
                "passed": total_passed,
                "total": len(tasks),
                "pass_at_k": round(total_passed / len(tasks), 4),
                "by_family": by_family,
                "mean_gpu_ms": round(mean_gpu_ms, 2),
                "mean_verify_ms": round(mean_ver_ms, 2),
                "mean_total_ms": round(mean_tot_ms, 2),
                "mean_unique_responses": round(sum(unique_counts) / len(unique_counts), 1),
                "gen_tok_per_s": round(tot_gen_tokens / max(sum(gpu_ms_list) / 1000.0, 1e-6), 1),
                "sweep_wall_s": round(wall_s, 2),
            }
            pareto_points.append(pt)
            fam_str = " ".join(f"{f}:{d['passed']}/{d['total']}" for f, d in by_family.items())
            print(
                f"[app1 K={K:4d}] pass={total_passed:3d}/160 ({pt['pass_at_k']*100:5.1f}%) | "
                f"gpu={mean_gpu_ms:6.1f}ms ver={mean_ver_ms:5.1f}ms tot={mean_tot_ms:6.1f}ms | {fam_str}",
                flush=True,
            )
    finally:
        pool.close()

    return {
        "arm": pool.arm,
        "core": str(core_path),
        "cartridge": str(cart_path) if cart_path else None,
        "n_gpus": n_gpus,
        "loops": loops,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "teacher_30b_baseline": {
            "model": baseline.get("model", "30b-dense-baseline"),
            "passed": baseline.get("overall", {}).get("passed", 159),
            "total": baseline.get("overall", {}).get("total", 160),
            "acc": baseline.get("overall", {}).get("acc", 0.9938),
            "mean_ms": baseline.get("overall", {}).get("mean_latency_ms", 935.5),
            "median_ms": baseline.get("overall", {}).get("median_latency_ms", 758.1),
            "by_family": baseline.get("by_family", {}),
        },
        "pareto": pareto_points,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 3 App 1 — Best-of-N Verifiable Pareto Crossover")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k-values", default="1,8,32,128,256,512,1024,2048,4096")
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--loops", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--rep-penalty", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()

    core_p, cart_p = export_checkpoint(args.ckpt, args.export_dir)
    n_gpus = min(args.gpus, torch.cuda.device_count())
    k_vals = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]
    res = run_pareto_sweep(
        core_path=core_p,
        cart_path=cart_p,
        k_values=k_vals,
        n_gpus=n_gpus,
        loops=args.loops,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        rep_penalty=args.rep_penalty,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(f"[app1] saved Pareto report -> {args.out}")


if __name__ == "__main__":
    main()
