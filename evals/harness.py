"""Unified evaluation harness for Birdshot models (Stage 0/1/2 + baselines).

Supports:
  1. FineWeb-Edu & Kiwix val NLL / PPL (ENGRAM=ON vs OFF, R=1,2,3)
  2. Zero-shot Multiple Choice (SciQ, ARC-Easy, ARC-Challenge, PIQA, OpenBookQA, BoolQ)
  3. 50-fact x 4-paraphrase + 25-trap Paraphrase & Knockout Suite (H2)
  4. 160 verifiable micro-tasks (arith, regex, sql, python) at Best-of-K (H5)

Can be imported by training scripts or run standalone via:
  # Single-GPU launch:
    .venv/bin/python evals/harness.py --check-datasets
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.paraphrase_suite import (  # noqa: E402
    FACTS,
    TRAPS,
    check_fact_answer,
    check_trap_abstention,
)
from evals.verifiable_tasks import build_all_tasks, verify_task  # noqa: E402
from src.tokenizer import EOS_ID, load_tokenizer  # noqa: E402


def _call_model(
    model: torch.nn.Module,
    x: torch.Tensor,
    targets: torch.Tensor | None = None,
    loops: int | None = None,
    engram_on: bool = True,
):
    """Call Birdshot / ZynqGPT / generic causal LM models with graceful kwarg filtering."""
    sig = inspect.signature(model.forward)
    kwargs: dict[str, Any] = {}
    if targets is not None and "targets" in sig.parameters:
        kwargs["targets"] = targets
    if loops is not None and "loops" in sig.parameters:
        kwargs["loops"] = loops
    if "engram_knockout" in sig.parameters:
        kwargs["engram_knockout"] = not engram_on
    out = model(x, **kwargs)
    if isinstance(out, tuple):
        return out[0], out[1]
    return out, None


@torch.no_grad()
def eval_val_nll(
    model: torch.nn.Module,
    val_bin_path: str | Path,
    ctx_len: int = 1024,
    max_tokens: int = 1_000_000,
    batch_size: int = 16,
    loops_list: tuple[int, ...] = (1, 2, 3),
    engram_modes: tuple[bool, ...] = (True, False),
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Compute exact token-level NLL & PPL on a uint16 memmap val shard."""
    model.eval()
    arr = np.memmap(str(val_bin_path), dtype=np.uint16, mode="r")
    n_tok = min(len(arr), max_tokens)
    n_seqs = (n_tok - 1) // ctx_len
    assert n_seqs > 0, f"Val shard too short ({n_tok} tokens) for ctx_len={ctx_len}"

    results: dict[str, Any] = {
        "val_path": str(val_bin_path),
        "ctx_len": ctx_len,
        "tokens_evaluated": int(n_seqs * ctx_len),
        "runs": {},
    }

    for eng in engram_modes:
        for R in loops_list:
            key = f"engram_{'on' if eng else 'off'}_R{R}"
            total_loss = 0.0
            total_count = 0
            t0 = time.perf_counter()
            for start in range(0, n_seqs, batch_size):
                end = min(start + batch_size, n_seqs)
                chunk = np.stack([
                    arr[i * ctx_len : i * ctx_len + ctx_len + 1]
                    for i in range(start, end)
                ]).astype(np.int64)
                xb = torch.from_numpy(chunk[:, :-1]).to(device, non_blocking=True)
                yb = torch.from_numpy(chunk[:, 1:]).to(device, non_blocking=True)
                with torch.amp.autocast(device_type=str(device).split(":")[0], dtype=torch.bfloat16, enabled=("cuda" in str(device))):
                    logits, loss = _call_model(model, xb, targets=yb, loops=R, engram_on=eng)
                    if loss is None:
                        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
                n_el = yb.numel()
                total_loss += float(loss.item()) * n_el
                total_count += n_el
            nll = total_loss / max(1, total_count)
            ppl = math.exp(min(nll, 30.0))
            results["runs"][key] = {
                "nll": round(nll, 5),
                "ppl": round(ppl, 3),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
    return results


# =============================================================================
# Zero-Shot Multiple Choice Loader (datasets 5.x Parquet-native)
# =============================================================================

def load_mc_benchmark(name: str, max_examples: int | None = None) -> list[dict[str, Any]]:
    """Load standardized MC items: [{'prompt': str, 'choices': list[str], 'answer_idx': int}]."""
    from datasets import load_dataset

    items: list[dict[str, Any]] = []
    if name == "sciq":
        ds = load_dataset("allenai/sciq", split="validation")
        for ex in ds:
            prompt = f"Question: {ex['question'].strip()}\nAnswer:"
            # Deterministic ordering: place correct answer at index hash % 4
            distractors = [ex["distractor1"], ex["distractor2"], ex["distractor3"]]
            correct = ex["correct_answer"]
            pos = sum(ord(c) for c in ex["question"]) % 4
            choices = list(distractors)
            choices.insert(pos, correct)
            choices = [" " + c.strip() for c in choices]
            items.append({"prompt": prompt, "choices": choices, "answer_idx": pos})
    elif name in ("arc_easy", "arc_challenge"):
        cfg = "ARC-Easy" if name == "arc_easy" else "ARC-Challenge"
        ds = load_dataset("allenai/ai2_arc", cfg, split="test")
        for ex in ds:
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            if ex["answerKey"] not in labels:
                continue
            ans_idx = labels.index(ex["answerKey"])
            prompt = f"Question: {ex['question'].strip()}\nAnswer:"
            choices = [" " + t.strip() for t in texts]
            items.append({"prompt": prompt, "choices": choices, "answer_idx": ans_idx})
    elif name == "piqa":
        # datasets>=4 dropped legacy .py scripts; use Parquet mirror
        ds = None
        for repo in ("baber/piqa", "lighteval/piqa"):
            try:
                ds = load_dataset(repo, split="validation")
                break
            except Exception:
                continue
        if ds is None:
            raise RuntimeError("Could not load Parquet-native PIQA dataset (tried baber/piqa, lighteval/piqa)")
        for ex in ds:
            prompt = f"Goal: {ex['goal'].strip()}\nSolution:"
            choices = [" " + ex["sol1"].strip(), " " + ex["sol2"].strip()]
            items.append({"prompt": prompt, "choices": choices, "answer_idx": int(ex["label"])})
    elif name == "openbookqa":
        ds = load_dataset("allenai/openbookqa", "main", split="test")
        for ex in ds:
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            if ex["answerKey"] not in labels:
                continue
            ans_idx = labels.index(ex["answerKey"])
            prompt = f"Question: {ex['question_stem'].strip()}\nAnswer:"
            choices = [" " + t.strip() for t in texts]
            items.append({"prompt": prompt, "choices": choices, "answer_idx": ans_idx})
    elif name == "boolq":
        ds = load_dataset("google/boolq", split="validation")
        for ex in ds:
            prompt = f"Passage: {ex['passage'].strip()[:1200]}\nQuestion: {ex['question'].strip()}?\nAnswer:"
            choices = [" no", " yes"]
            items.append({"prompt": prompt, "choices": choices, "answer_idx": 1 if ex["answer"] else 0})
    else:
        raise ValueError(f"Unknown MC benchmark: {name}")

    if max_examples is not None:
        items = items[:max_examples]
    return items


@torch.no_grad()
def _score_continuation_ll(
    model: torch.nn.Module,
    tok,
    prompt: str,
    continuation: str,
    ctx_len: int,
    loops: int,
    engram_on: bool,
    device: torch.device | str,
) -> tuple[float, int]:
    """Return (sum log-prob of continuation tokens, byte length of continuation)."""
    p_ids = tok.encode(prompt).ids
    c_ids = tok.encode(continuation).ids
    if not c_ids:
        return -1e9, 1
    # Truncate prompt from left if prompt + continuation exceeds ctx_len
    max_p = max(1, ctx_len - len(c_ids))
    if len(p_ids) > max_p:
        p_ids = p_ids[-max_p:]
    full = p_ids + c_ids
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[1:]], dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=str(device).split(":")[0], dtype=torch.bfloat16, enabled=("cuda" in str(device))):
        logits, _ = _call_model(model, x, targets=None, loops=loops, engram_on=engram_on)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    start_pos = len(p_ids) - 1
    cont_targets = y[0, start_pos:]
    cont_lp = log_probs[0, start_pos:].gather(-1, cont_targets.unsqueeze(-1)).squeeze(-1)
    return float(cont_lp.sum().item()), max(1, len(continuation.strip().encode("utf-8")))


@torch.no_grad()
def eval_zero_shot_mc(
    model: torch.nn.Module,
    tok,
    benchmarks: tuple[str, ...] = ("sciq", "arc_easy", "arc_challenge", "piqa"),
    ctx_len: int = 1024,
    loops: int = 2,
    engram_on: bool = True,
    max_examples: int | None = None,
    batch_size: int = 32,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Batched right-padded zero-shot MC log-likelihood evaluation (exact causal parity)."""
    model.eval()
    out: dict[str, Any] = {}
    for name in benchmarks:
        t0 = time.perf_counter()
        items = load_mc_benchmark(name, max_examples=max_examples)
        # Flatten all (item_idx, choice_idx, full_ids, start_pos, nbytes) and sort by length for minimal padding
        flat: list[tuple[int, int, list[int], int, int]] = []
        for it_idx, it in enumerate(items):
            p_ids = tok.encode(it["prompt"]).ids
            for ch_idx, ch in enumerate(it["choices"]):
                c_ids = tok.encode(ch).ids
                if not c_ids:
                    flat.append((it_idx, ch_idx, [0, 0], 0, 1))
                    continue
                max_p = max(1, ctx_len - len(c_ids))
                p_cut = p_ids[-max_p:] if len(p_ids) > max_p else p_ids
                full = p_cut + c_ids
                nbytes = max(1, len(ch.strip().encode("utf-8")))
                flat.append((it_idx, ch_idx, full, len(p_cut) - 1, nbytes))

        order = sorted(range(len(flat)), key=lambda i: len(flat[i][2]))
        raw_scores: list[list[float]] = [[-1e9] * len(it["choices"]) for it in items]
        norm_scores: list[list[float]] = [[-1e9] * len(it["choices"]) for it in items]

        for b_start in range(0, len(order), batch_size):
            batch_idxs = order[b_start : b_start + batch_size]
            max_len = max(len(flat[i][2]) for i in batch_idxs)
            B = len(batch_idxs)
            x = torch.zeros((B, max_len - 1), dtype=torch.long)
            y = torch.zeros((B, max_len - 1), dtype=torch.long)
            for row, fi in enumerate(batch_idxs):
                full = flat[fi][2]
                L = len(full) - 1
                x[row, :L] = torch.tensor(full[:-1], dtype=torch.long)
                y[row, :L] = torch.tensor(full[1:], dtype=torch.long)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=str(device).split(":")[0], dtype=torch.bfloat16, enabled=("cuda" in str(device))):
                logits, _ = _call_model(model, x, targets=None, loops=loops, engram_on=engram_on)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            tok_lp = log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1).cpu()
            for row, fi in enumerate(batch_idxs):
                it_idx, ch_idx, full, start_pos, nbytes = flat[fi]
                end_pos = len(full) - 1
                ll = float(tok_lp[row, start_pos:end_pos].sum().item())
                raw_scores[it_idx][ch_idx] = ll
                norm_scores[it_idx][ch_idx] = ll / nbytes

        correct_raw = sum(1 for i, it in enumerate(items) if int(np.argmax(raw_scores[i])) == it["answer_idx"])
        correct_norm = sum(1 for i, it in enumerate(items) if int(np.argmax(norm_scores[i])) == it["answer_idx"])
        n = max(1, len(items))
        out[name] = {
            "n": len(items),
            "acc": round(correct_raw / n, 4),
            "acc_norm": round(correct_norm / n, 4),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    return out


# =============================================================================
# Paraphrase & Knockout Suite Evaluation (H2)
# =============================================================================

@torch.no_grad()
def eval_paraphrase_suite(
    model: torch.nn.Module,
    tok,
    mode: str = "nll",
    ctx_len: int = 1024,
    loops: int = 2,
    engram_on: bool = True,
    max_new_tokens: int = 48,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Evaluate 50 facts x 4 phrasings + 25 fictional traps.

    - mode='nll': scores canonical answer log-likelihood for base/pretrain models (no SFT needed).
    - mode='generate': greedy chat generation checking exact answer + trap abstention (for SFT models).
    """
    model.eval()
    if mode == "nll":
        per_phrasing_nll: list[list[float]] = [[], [], [], []]
        for fact in FACTS:
            ans = " " + fact.canonical_answer
            for p_idx, q in enumerate(fact.prompts):
                prompt = f"Question: {q}\nAnswer:"
                ll, nbytes = _score_continuation_ll(model, tok, prompt, ans, ctx_len, loops, engram_on, device)
                per_phrasing_nll[p_idx].append(-ll / nbytes)
        means = [round(float(np.mean(xs)), 4) for xs in per_phrasing_nll]
        return {
            "mode": "nll",
            "engram_on": engram_on,
            "loops": loops,
            "mean_bpb_by_phrasing": means,
            "mean_bpb_overall": round(float(np.mean(means)), 4),
            "paraphrase_gap_p123_minus_p0": round(float(np.mean(means[1:]) - means[0]), 4),
        }

    # Generative mode (requires model.generate)
    assert hasattr(model, "generate"), "Model must expose .generate() for mode='generate'"
    by_phrasing = [0, 0, 0, 0]
    all4_count = 0
    for fact in FACTS:
        fact_hits = 0
        for p_idx, q in enumerate(fact.prompts):
            ids = [3] + tok.encode(" " + q).ids + [4]
            x = torch.tensor([ids], dtype=torch.long, device=device)
            g = model.generate(x, max_new_tokens=max_new_tokens, temperature=0.0, loops=loops, engram_knockout=not engram_on)
            resp = tok.decode(g[0, len(ids) :].tolist(), skip_special_tokens=False).split("<eos>")[0].strip()
            if check_fact_answer(fact, resp):
                by_phrasing[p_idx] += 1
                fact_hits += 1
        if fact_hits == 4:
            all4_count += 1

    trap_abstains = 0
    for trap in TRAPS:
        ids = [3] + tok.encode(" " + trap.prompt).ids + [4]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        g = model.generate(x, max_new_tokens=max_new_tokens, temperature=0.0, loops=loops, engram_knockout=not engram_on)
        resp = tok.decode(g[0, len(ids) :].tolist(), skip_special_tokens=False).split("<eos>")[0].strip()
        if check_trap_abstention(resp):
            trap_abstains += 1

    return {
        "mode": "generate",
        "engram_on": engram_on,
        "loops": loops,
        "fact_acc_overall": round(sum(by_phrasing) / (len(FACTS) * 4), 4),
        "fact_acc_by_phrasing": [round(c / len(FACTS), 4) for c in by_phrasing],
        "fact_all4_consistent": round(all4_count / len(FACTS), 4),
        "trap_abstention_rate": round(trap_abstains / len(TRAPS), 4),
    }


def check_datasets_cli() -> None:
    """Verify all zero-shot MC datasets + paraphrase + verifiable suites load cleanly."""
    print("[harness] verifying zero-shot MC dataset loaders...", flush=True)
    for name in ("sciq", "arc_easy", "arc_challenge", "piqa", "openbookqa", "boolq"):
        t0 = time.perf_counter()
        try:
            items = load_mc_benchmark(name)
            print(f"  OK  {name:15s}: {len(items):5d} examples ({time.perf_counter() - t0:.2f}s)", flush=True)
        except Exception as e:
            print(f"  ERR {name:15s}: {e}", flush=True)
    tasks = build_all_tasks()
    print(f"  OK  paraphrase_suite: {len(FACTS)} facts x 4 = {len(FACTS)*4} prompts + {len(TRAPS)} traps", flush=True)
    print(f"  OK  verifiable_tasks: {len(tasks)} tasks across arith/regex/sql/python", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Birdshot unified eval harness")
    parser.add_argument("--check-datasets", action="store_true", help="Verify all eval datasets load cleanly")
    args = parser.parse_args()
    if args.check_datasets:
        check_datasets_cli()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
