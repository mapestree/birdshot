"""Phase 2 verification & speed-ladder benchmark for Birdshot v4 Blackwell CUDA engines.

Verifies:
  1. (NVFP4 arm) Hardware sm_120a m16n8k64 block-scaled MMA self-test (`birdshot_nvfp4_selftest_mma`).
  2. Strict token parity: PyTorch reference vs CUDA Solo kernel vs CUDA Batched TC kernel
     across ENGRAM=ON/OFF and Loop depths R=1,2,3 (plus temperature sampling diversity check).
  3. <50 ms pinned-DMA Engram cartridge hot-swap latency.
  4. Single-GPU speed ladder B = 1, 32, 128, 170, 512, 1024, 4096, 8192[, 16384] (Solo & TC)
     scored against H4 pre-registered targets (>=3,000 tok/s solo, >=1.0M tok/s batched).
  5. Optional multi-GPU linear scaling when `--gpus > 1`.

Usage:
    # Single-GPU launch:
        .venv/bin/python csrc/bench_v4.py --ckpt checkpoints/stage1a_ternary/best.pt \
        --out-dir var/exported/stage1a_ternary --json-out var/evals/phase2_ternary_bench.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from csrc.engine import BirdshotEngine, BirdshotMultiGPUPool, detect_core_arm, nvfp4_selftest_mma  # noqa: E402
from csrc.export_birdshot import export_checkpoint  # noqa: E402
from src.model import BirdshotConfig, BirdshotModel  # noqa: E402
from src.tokenizer import EOS_ID, load_tokenizer  # noqa: E402

PARITY_PROMPTS = [
    "The capital of France is",
    "In quantum mechanics, the Heisenberg uncertainty principle states that",
    "Compute 47 + 85 step by step:\n",
    "SELECT name, COUNT(*) FROM orders GROUP BY",
]


def _load_pytorch_model(ckpt_path: Path, device: torch.device) -> BirdshotModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    if "engram_tables" in cfg_dict:
        cfg_dict["engram_tables"] = tuple((k, tuple(lags), int(n)) for k, lags, n in cfg_dict["engram_tables"])
    if "engram_inject_blocks" in cfg_dict:
        cfg_dict["engram_inject_blocks"] = tuple(int(b) for b in cfg_dict["engram_inject_blocks"])
    cfg = BirdshotConfig(**cfg_dict)
    model = BirdshotModel(cfg)
    sd = {k.replace("._orig_mod.", "."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def run_parity_suite(
    eng: BirdshotEngine,
    pt_model: BirdshotModel | None,
    tokenizer,
    device: torch.device,
    gen_tokens: int = 32,
) -> dict:
    prompt_ids = [tokenizer.encode(p).ids for p in PARITY_PROMPTS]
    results = {}
    all_solo_tc_exact = True

    for engram_on in (True, False):
        for R in (1, 2, 3):
            key = f"engram_{'on' if engram_on else 'off'}_R{R}"
            solo_out, solo_ms = eng.generate(
                prompt_ids, max_new_tokens=gen_tokens, loops=R,
                engram_on=engram_on, stop_token=-1, temperature=0.0, use_tc=False,
            )
            tc_out, tc_ms = eng.generate(
                prompt_ids, max_new_tokens=gen_tokens, loops=R,
                engram_on=engram_on, stop_token=-1, temperature=0.0, use_tc=True,
            )
            solo_tc_toks = sum(
                sum(1 for a, b in zip(s, t) if a == b)
                for s, t in zip(solo_out, tc_out)
            )
            tot_toks = sum(len(s) for s in solo_out)
            solo_tc_match = solo_tc_toks / max(tot_toks, 1)
            if solo_tc_toks != tot_toks:
                all_solo_tc_exact = False

            entry = {
                "solo_vs_tc_exact": solo_tc_toks == tot_toks,
                "solo_vs_tc_rate": round(solo_tc_match, 6),
                "solo_ms": round(solo_ms, 3),
                "tc_ms": round(tc_ms, 3),
            }

            if pt_model is not None:
                pt_matches = 0
                pt_first_diffs = []
                for p_ids, s_ids in zip(prompt_ids, solo_out):
                    idx = torch.tensor([p_ids], dtype=torch.long, device=device)
                    pt_full = pt_model.generate(
                        idx, max_new_tokens=gen_tokens, temperature=0.0, loops=R,
                        stop_token=-1, engram_knockout=not engram_on,
                    )[0, len(p_ids) :].tolist()
                    m = sum(1 for a, b in zip(pt_full, s_ids) if a == b)
                    pt_matches += m
                    first_diff = next((i for i, (a, b) in enumerate(zip(pt_full, s_ids)) if a != b), -1)
                    pt_first_diffs.append(first_diff)
                entry["pt_vs_solo_rate"] = round(pt_matches / max(tot_toks, 1), 6)
                entry["pt_first_diffs"] = pt_first_diffs

            results[key] = entry
            print(
                f"[parity] {key}: solo==tc {solo_tc_toks}/{tot_toks} ({solo_tc_match*100:.2f}%)"
                + (f" | pt==solo {entry['pt_vs_solo_rate']*100:.2f}%" if "pt_vs_solo_rate" in entry else "")
            )

    # Temperature sampling sanity check (Best-of-N / GRPO diversity)
    replicated = [prompt_ids[0]] * 16
    samp_out, _ = eng.generate(
        replicated, max_new_tokens=16, loops=2, engram_on=True,
        stop_token=-1, temperature=0.8, seed=42, use_tc=True,
    )
    unique_samples = len({tuple(seq) for seq in samp_out})
    results["temp_sampling_unique_of_16"] = unique_samples
    results["all_solo_tc_exact"] = all_solo_tc_exact
    print(f"[parity] temperature=0.8 diversity: {unique_samples}/16 unique rollouts")
    return results


def run_hotswap_bench(eng: BirdshotEngine, cart_path: Path, trials: int = 5) -> dict:
    times = [eng.swap_engram(cart_path) for _ in range(trials)]
    res = {
        "trials_ms": [round(t, 3) for t in times],
        "min_ms": round(min(times), 3),
        "median_ms": round(statistics.median(times), 3),
        "max_ms": round(max(times), 3),
        "meets_h4_50ms": statistics.median(times) < 50.0,
    }
    print(f"[hotswap] 256 MiB cartridge DMA: median={res['median_ms']:.2f} ms (min={res['min_ms']:.2f}, max={res['max_ms']:.2f}) | <50ms: {res['meets_h4_50ms']}")
    return res


def run_speed_ladder(
    eng: BirdshotEngine,
    prompt_ids: list[int],
    max_batch: int,
    gen_tokens: int,
    loops: int,
    trials: int = 3,
) -> dict:
    solo_batches = [b for b in (1, 32, 128, 170) if b <= max_batch]
    tc_batches = [b for b in (32, 128, 170, 512, 1024, 4096, 8192, 16384) if b <= max_batch]

    ladder = {"solo": {}, "tc": {}}
    for mode, batches, use_tc in (("solo", solo_batches, False), ("tc", tc_batches, True)):
        for b in batches:
            batch_prompts = [prompt_ids] * b
            # Warmup
            eng.generate(batch_prompts, max_new_tokens=gen_tokens, loops=loops, engram_on=True, stop_token=-1, use_tc=use_tc)
            ms_list = []
            for _ in range(trials):
                _, ms = eng.generate(
                    batch_prompts, max_new_tokens=gen_tokens, loops=loops,
                    engram_on=True, stop_token=-1, use_tc=use_tc,
                )
                ms_list.append(ms)
            med_ms = statistics.median(ms_list)
            toks = b * gen_tokens
            tps = toks / (med_ms / 1000.0)
            ladder[mode][str(b)] = {
                "batch": b,
                "gen_tokens": gen_tokens,
                "median_ms": round(med_ms, 3),
                "tok_per_s": round(tps, 1),
                "ms_per_tok_per_seq": round(med_ms / gen_tokens, 4),
            }
            print(f"[bench-{mode:4s}] B={b:5d} | {med_ms:8.2f} ms | {tps:11,.1f} tok/s | {med_ms/gen_tokens:.4f} ms/tok")

    solo_b1 = ladder["solo"].get("1", {}).get("tok_per_s", 0.0)
    peak_tc = max((v["tok_per_s"] for v in ladder["tc"].values()), default=0.0)
    ladder["summary"] = {
        "solo_b1_tok_per_s": solo_b1,
        "peak_tc_1gpu_tok_per_s": peak_tc,
        "meets_h4_solo_3k": solo_b1 >= 3000.0,
        "meets_h4_batched_1m": peak_tc >= 1_000_000.0,
    }
    print(
        f"[summary] 1-GPU Solo B=1: {solo_b1:,.1f} tok/s (H4 >=3K: {ladder['summary']['meets_h4_solo_3k']}) | "
        f"Peak TC: {peak_tc:,.1f} tok/s (H4 >=1M: {ladder['summary']['meets_h4_batched_1m']})"
    )
    return ladder


def main():
    parser = argparse.ArgumentParser(description="Birdshot v4 Blackwell CUDA parity & speed benchmark")
    parser.add_argument("--ckpt", type=Path, default=None, help="PyTorch checkpoint to export & verify against")
    parser.add_argument("--core", type=Path, default=None, help="Pre-exported core.bin")
    parser.add_argument("--cartridge", type=Path, default=None, help="Pre-exported engram cartridge .bin")
    parser.add_argument("--out-dir", type=Path, default=Path("var/exported/bench"))
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--max-batch", type=int, default=8192)
    parser.add_argument("--gen-tokens", type=int, default=80)
    parser.add_argument("--loops", type=int, default=2)
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if args.ckpt is not None:
        core_path, cart_path = export_checkpoint(args.ckpt, args.out_dir)
    else:
        assert args.core is not None, "Provide either --ckpt or --core"
        core_path = args.core
        cart_path = args.cartridge

    arm = detect_core_arm(core_path)
    n_avail = torch.cuda.device_count()
    n_gpus = min(args.gpus, n_avail)
    assert n_gpus >= 1, "No CUDA GPUs visible (ensure CUDA GPU is visible)"
    print(f"[bench_v4] arm={arm} | core={core_path} | cartridge={cart_path} | gpus={n_gpus}/{n_avail} | {torch.cuda.get_device_name(0)}")

    report: dict = {
        "arm": arm,
        "gpu_name": torch.cuda.get_device_name(0),
        "n_gpus": n_gpus,
        "loops": args.loops,
        "gen_tokens": args.gen_tokens,
    }

    if arm == "nvfp4":
        ok = nvfp4_selftest_mma(device_id=0, verbose=True)
        report["nvfp4_mma_selftest_pass"] = ok
        if not ok:
            print("[bench_v4] ERROR: Blackwell NVFP4 m16n8k64 MMA self-test failed! Inspect hardware probe output above.")
            if args.json_out:
                args.json_out.parent.mkdir(parents=True, exist_ok=True)
                args.json_out.write_text(json.dumps(report, indent=2))
            sys.exit(2)

    tok = load_tokenizer()
    bench_prompt = tok.encode(PARITY_PROMPTS[0]).ids

    with BirdshotEngine(core_path, cart_path, max_batch=args.max_batch, device_id=0) as eng:
        if not args.skip_parity:
            pt_model = _load_pytorch_model(args.ckpt, torch.device("cuda:0")) if args.ckpt else None
            report["parity"] = run_parity_suite(eng, pt_model, tok, torch.device("cuda:0"))
            del pt_model
            torch.cuda.empty_cache()

        if cart_path is not None and cart_path.exists():
            report["hotswap"] = run_hotswap_bench(eng, cart_path)

        report["ladder_1gpu"] = run_speed_ladder(
            eng, bench_prompt, max_batch=args.max_batch, gen_tokens=args.gen_tokens, loops=args.loops,
        )

    if n_gpus > 1:
        total_b = args.max_batch * n_gpus
        print(f"[bench_v4] Multi-GPU scaling test: {n_gpus} GPUs x B={args.max_batch} = {total_b} seqs")
        with BirdshotMultiGPUPool(core_path, cart_path, n_gpus=n_gpus, max_batch_per_gpu=args.max_batch) as pool:
            batch_prompts = [bench_prompt] * total_b
            pool.generate(batch_prompts, max_new_tokens=args.gen_tokens, loops=args.loops, engram_on=True, stop_token=-1, use_tc=True)
            ms_list = []
            for _ in range(3):
                _, wall_ms = pool.generate(
                    batch_prompts, max_new_tokens=args.gen_tokens, loops=args.loops,
                    engram_on=True, stop_token=-1, use_tc=True,
                )
                ms_list.append(wall_ms)
            med_ms = statistics.median(ms_list)
            agg_tps = (total_b * args.gen_tokens) / (med_ms / 1000.0)
            single_tps = report["ladder_1gpu"]["tc"][str(args.max_batch)]["tok_per_s"]
            report["multi_gpu"] = {
                "n_gpus": n_gpus,
                "total_batch": total_b,
                "median_wall_ms": round(med_ms, 3),
                "aggregate_tok_per_s": round(agg_tps, 1),
                "scaling_efficiency": round(agg_tps / (single_tps * n_gpus), 4),
            }
            print(f"[bench-{n_gpus}gpu] B={total_b} | {med_ms:.2f} ms | {agg_tps:,.1f} tok/s ({report['multi_gpu']['scaling_efficiency']*100:.1f}% linear)")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2))
        print(f"[bench_v4] saved report -> {args.json_out}")


if __name__ == "__main__":
    main()
