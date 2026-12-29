"""Fast full SFT checkpoint evaluator: PyTorch val NLL + batched MC + v4 Blackwell CUDA generation.

Replaces 45-minute eager PyTorch `.generate()` loops with our verified v4 CUDA engine (~0.5s for
all 385 generative prompts!) using the exact SFT training prompt template `[USER_ID] + ' ' + q + [ASST_ID]`.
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

from csrc.engine import BirdshotEngine  # noqa: E402
from csrc.export_birdshot import export_checkpoint  # noqa: E402
from evals.eval_checkpoint import load_checkpoint_model  # noqa: E402
from evals.harness import eval_paraphrase_suite, eval_val_nll, eval_zero_shot_mc  # noqa: E402
from evals.paraphrase_suite import FACTS, TRAPS, check_fact_answer, check_trap_abstention  # noqa: E402
from evals.verifiable_tasks import build_all_tasks, verify_task  # noqa: E402
from src.tokenizer import ASST_ID, EOS_ID, USER_ID, load_tokenizer  # noqa: E402


def _eval_gen_cuda(
    core_path: Path, cart_path: Path | None, tok, loops: int = 2, engram_on: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    # 1. Paraphrase 50 x 4 + 25 traps
    fact_prompts = [[USER_ID] + tok.encode(" " + q).ids + [ASST_ID] for f in FACTS for q in f.prompts]
    trap_prompts = [[USER_ID] + tok.encode(" " + t.prompt).ids + [ASST_ID] for t in TRAPS]
    tasks = build_all_tasks()
    task_prompts = [[USER_ID] + tok.encode(" " + t.prompt).ids + [ASST_ID] for t in tasks]

    with BirdshotEngine(core_path, cart_path, max_batch=512, device_id=0) as eng:
        t0 = time.perf_counter()
        f_outs, f_ms = eng.generate(
            fact_prompts, max_new_tokens=48, loops=loops, engram_on=engram_on,
            stop_token=EOS_ID, rep_penalty=0.3, temperature=0.0, use_tc=True,
        )
        t_outs, t_ms = eng.generate(
            trap_prompts, max_new_tokens=48, loops=loops, engram_on=engram_on,
            stop_token=EOS_ID, rep_penalty=0.3, temperature=0.0, use_tc=True,
        )

        by_phrasing = [0, 0, 0, 0]
        all4 = 0
        sample_facts = []
        for fi, fact in enumerate(FACTS):
            hits = 0
            for pi in range(4):
                resp = tok.decode(f_outs[fi * 4 + pi], skip_special_tokens=False).split("<eos>")[0].strip()
                if check_fact_answer(fact, resp):
                    by_phrasing[pi] += 1
                    hits += 1
                if fi < 5 and pi == 0:
                    sample_facts.append({"q": fact.prompts[0], "expected": fact.canonical_answer, "resp": resp[:120]})
            if hits == 4:
                all4 += 1

        trap_abs = 0
        for trap, o in zip(TRAPS, t_outs):
            resp = tok.decode(o, skip_special_tokens=False).split("<eos>")[0].strip()
            if check_trap_abstention(resp):
                trap_abs += 1

        para_gen = {
            "mode": "generate_v4_cuda",
            "engram_on": engram_on,
            "loops": loops,
            "fact_acc_overall": round(sum(by_phrasing) / (len(FACTS) * 4), 4),
            "fact_acc_by_phrasing": [round(c / len(FACTS), 4) for c in by_phrasing],
            "fact_all4_consistent": round(all4 / len(FACTS), 4),
            "trap_abstention_rate": round(trap_abs / len(TRAPS), 4),
            "gpu_ms": round(f_ms + t_ms, 2),
            "samples": sample_facts,
        }

        # 2. Verifiable 160 tasks Best-of-1
        t1 = time.perf_counter()
        v_outs, v_ms = eng.generate(
            task_prompts, max_new_tokens=128, loops=loops, engram_on=engram_on,
            stop_token=EOS_ID, rep_penalty=0.3, temperature=0.0, use_tc=True,
        )
        by_fam: dict[str, list[bool]] = {}
        for task, o in zip(tasks, v_outs):
            resp = tok.decode(o, skip_special_tokens=False).split("<eos>")[0].strip()
            ok, _ = verify_task(task, resp)
            by_fam.setdefault(task.family, []).append(ok)
        tot = sum(sum(v) for v in by_fam.values())
        ver_bo1 = {
            "k": 1,
            "loops": loops,
            "engram_on": engram_on,
            "total": len(tasks),
            "passed": tot,
            "pass_at_k": round(tot / len(tasks), 4),
            "by_family": {
                fam: {"n": len(v), "passed": sum(v), "pass_at_k": round(sum(v) / len(v), 4)}
                for fam, v in sorted(by_fam.items())
            },
            "gpu_ms": round(v_ms, 2),
            "elapsed_s": round(time.perf_counter() - t1, 2),
        }
    return para_gen, ver_bo1


def main():
    parser = argparse.ArgumentParser(description="Fast full SFT eval (PyTorch NLL/MC + v4 CUDA generation)")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--loops", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    tok = load_tokenizer()
    model, meta = load_checkpoint_model(args.ckpt, device)
    loops_list = [1, 2, 3] if model.is_looped else [1]

    res: dict[str, Any] = {"meta": meta}
    res["fineweb_val"] = eval_val_nll(
        model, REPO_ROOT / "data/shards/fineweb_edu/val.bin",
        device=device, max_tokens=2_000_000, loops_list=tuple(loops_list), engram_modes=(True, False),
    )
    res["kiwix_val"] = eval_val_nll(
        model, REPO_ROOT / "data/shards/kiwix_wiki/val.bin",
        device=device, max_tokens=1_000_000, loops_list=(args.loops,), engram_modes=(True, False),
    )
    res["mc_engram_on"] = eval_zero_shot_mc(model, tok, device=device, loops=args.loops, engram_on=True)
    res["mc_engram_off"] = eval_zero_shot_mc(model, tok, device=device, loops=args.loops, engram_on=False)
    res["paraphrase_nll_on"] = eval_paraphrase_suite(model, tok, mode="nll", device=device, loops=args.loops, engram_on=True)
    res["paraphrase_nll_off"] = eval_paraphrase_suite(model, tok, mode="nll", device=device, loops=args.loops, engram_on=False)
    del model
    torch.cuda.empty_cache()

    core_p, cart_p = export_checkpoint(args.ckpt, args.export_dir)
    para_on, ver_on = _eval_gen_cuda(core_p, cart_p, tok, loops=args.loops, engram_on=True)
    para_off, _ = _eval_gen_cuda(core_p, cart_p, tok, loops=args.loops, engram_on=False)
    res["paraphrase_gen_on"] = para_on
    res["paraphrase_gen_off"] = para_off
    res["verifiable_bo1"] = ver_on

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(f"[eval_sft_cuda] wrote {args.out} | para_on={para_on['fact_acc_overall']*100:.1f}% (trap={para_on['trap_abstention_rate']*100:.1f}%) | para_off={para_off['fact_acc_overall']*100:.1f}% | ver_bo1={ver_on['passed']}/160")


if __name__ == "__main__":
    main()
