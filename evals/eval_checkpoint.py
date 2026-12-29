"""Evaluate any Birdshot checkpoint across val NLL, zero-shot MC, paraphrase suite, and verifiable tasks.

Usage:
    # Single-GPU launch:
      .venv/bin/python evals/eval_checkpoint.py --ckpt checkpoints/stage0_teacher_60m/best.pt --out var/evals/stage0.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.harness import eval_paraphrase_suite, eval_val_nll, eval_zero_shot_mc  # noqa: E402
from evals.verifiable_tasks import build_all_tasks, verify_task  # noqa: E402
from src.model import BirdshotConfig, BirdshotModel  # noqa: E402
from src.tokenizer import ASST_ID, USER_ID, build_pen_exempt_mask, load_tokenizer  # noqa: E402


def load_checkpoint_model(ckpt_path: Path, device: torch.device) -> tuple[BirdshotModel, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_d = dict(ckpt["config"])
    cfg_d["engram_tables"] = tuple((k, tuple(lags), int(n)) for k, lags, n in cfg_d["engram_tables"])
    cfg_d["engram_inject_blocks"] = tuple(int(b) for b in cfg_d["engram_inject_blocks"])
    cfg_d["engram_sparse"] = False
    cfg_d["ffn_dropout"] = 0.0
    cfg_d["dropout"] = 0.0
    cfg = BirdshotConfig(**cfg_d)
    model = BirdshotModel(cfg)
    sd = {k.replace("._orig_mod.", "."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(sd)
    model.to(device).eval()
    meta = {
        "ckpt": str(ckpt_path),
        "step": ckpt.get("step"),
        "tokens_seen": ckpt.get("tokens_seen"),
        "best_val_nll": ckpt.get("best_val_nll"),
        "label": cfg.label,
        "quant_mode": cfg.quant_mode,
        "use_engram": cfg.use_engram,
        "params": model.param_breakdown(),
    }
    return model, meta


@torch.no_grad()
def eval_verifiable_generative(
    model: BirdshotModel,
    tok,
    device: torch.device,
    loops: int,
    engram_on: bool,
    max_new_tokens: int = 192,
    temperature: float = 0.0,
    top_k: int = 20,
    k: int = 1,
) -> dict[str, Any]:
    tasks = build_all_tasks()
    pen_exempt = torch.tensor(build_pen_exempt_mask(tok), dtype=torch.bool, device=device)
    by_fam: dict[str, list[bool]] = {}
    t0 = time.perf_counter()
    for task in tasks:
        ids = [USER_ID] + tok.encode(" " + task.prompt).ids + [ASST_ID]
        x = torch.tensor([ids] * k, dtype=torch.long, device=device)
        g = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=temperature if k > 1 else 0.0,
            top_k=top_k,
            loops=loops,
            engram_knockout=not engram_on,
            rep_penalty=1.15,
            pen_exempt=pen_exempt,
        )
        passed = False
        for b in range(k):
            resp = tok.decode(g[b, len(ids) :].tolist(), skip_special_tokens=False).split("<eos>")[0].strip()
            ok, _ = verify_task(task, resp)
            if ok:
                passed = True
                break
        by_fam.setdefault(task.family, []).append(passed)
    elapsed = time.perf_counter() - t0
    all_ok = [x for xs in by_fam.values() for x in xs]
    return {
        "k": k,
        "loops": loops,
        "engram_on": engram_on,
        "total": len(all_ok),
        "passed": sum(all_ok),
        "pass_at_k": round(sum(all_ok) / max(1, len(all_ok)), 4),
        "by_family": {
            fam: {"n": len(xs), "passed": sum(xs), "pass_at_k": round(sum(xs) / max(1, len(xs)), 4)}
            for fam, xs in sorted(by_fam.items())
        },
        "elapsed_s": round(elapsed, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate a Birdshot checkpoint")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fineweb-val", type=Path, default=REPO_ROOT / "data" / "shards" / "fineweb_edu" / "val.bin")
    parser.add_argument("--kiwix-val", type=Path, default=REPO_ROOT / "data" / "shards" / "kiwix_wiki" / "val.bin")
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--mc-benchmarks", nargs="*", default=["sciq", "arc_easy", "arc_challenge", "piqa"])
    parser.add_argument("--mc-max-examples", type=int, default=None)
    parser.add_argument("--run-generate", action="store_true", help="Also run generative paraphrase & verifiable suites (post-SFT)")
    parser.add_argument("--loops", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer()
    model, meta = load_checkpoint_model(args.ckpt, device)
    loops_default = args.loops if args.loops is not None else model.cfg.default_loops
    loops_list = (1, 2, 3) if model.is_looped else (1,)
    engram_modes = (True, False) if model.engram is not None else (False,)

    report: dict[str, Any] = {"meta": meta}

    print(f"[eval] val NLL on {args.fineweb_val} ({args.val_tokens:,} tok)...", flush=True)
    report["fineweb_val"] = eval_val_nll(
        model, args.fineweb_val, ctx_len=model.cfg.ctx_len, max_tokens=args.val_tokens,
        batch_size=16, loops_list=loops_list, engram_modes=engram_modes, device=device,
    )
    if args.kiwix_val.exists():
        print(f"[eval] val NLL on {args.kiwix_val}...", flush=True)
        report["kiwix_val"] = eval_val_nll(
            model, args.kiwix_val, ctx_len=model.cfg.ctx_len, max_tokens=min(args.val_tokens, 1_000_000),
            batch_size=16, loops_list=(loops_default,), engram_modes=engram_modes, device=device,
        )

    if args.mc_benchmarks:
        print(f"[eval] zero-shot MC {args.mc_benchmarks}...", flush=True)
        report["mc_engram_on"] = eval_zero_shot_mc(
            model, tok, benchmarks=tuple(args.mc_benchmarks), ctx_len=model.cfg.ctx_len,
            loops=loops_default, engram_on=bool(model.engram is not None),
            max_examples=args.mc_max_examples, device=device,
        )
        if model.engram is not None:
            report["mc_engram_off"] = eval_zero_shot_mc(
                model, tok, benchmarks=tuple(args.mc_benchmarks), ctx_len=model.cfg.ctx_len,
                loops=loops_default, engram_on=False,
                max_examples=args.mc_max_examples, device=device,
            )

    print("[eval] paraphrase suite (NLL mode)...", flush=True)
    report["paraphrase_nll_on"] = eval_paraphrase_suite(
        model, tok, mode="nll", ctx_len=model.cfg.ctx_len, loops=loops_default,
        engram_on=bool(model.engram is not None), device=device,
    )
    if model.engram is not None:
        report["paraphrase_nll_off"] = eval_paraphrase_suite(
            model, tok, mode="nll", ctx_len=model.cfg.ctx_len, loops=loops_default,
            engram_on=False, device=device,
        )

    if args.run_generate:
        print("[eval] paraphrase suite (generative mode)...", flush=True)
        report["paraphrase_gen_on"] = eval_paraphrase_suite(
            model, tok, mode="generate", ctx_len=model.cfg.ctx_len, loops=loops_default,
            engram_on=bool(model.engram is not None), device=device,
        )
        if model.engram is not None:
            report["paraphrase_gen_off"] = eval_paraphrase_suite(
                model, tok, mode="generate", ctx_len=model.cfg.ctx_len, loops=loops_default,
                engram_on=False, device=device,
            )
        print("[eval] verifiable 160-task suite (Best-of-1)...", flush=True)
        report["verifiable_bo1"] = eval_verifiable_generative(
            model, tok, device=device, loops=loops_default, engram_on=bool(model.engram is not None), k=1,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f".{args.out.name}.tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(args.out)
    print(f"[eval] saved report to {args.out}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
