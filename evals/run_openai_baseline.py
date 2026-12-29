"""Run pinned local Muse Glimmer 1.5 30B baseline on the 160 verifiable micro-tasks.

Uses `http://127.0.0.1:8000/v1/chat/completions` with pinned instance `30b-dense-baseline`
(NEVER a mutable `default-*` alias, and NEVER disabling thinking/reasoning).

Records Best-of-1 pass@1, per-family accuracy, wall-clock ms (median/mean/p90), and token counts
so Phase 3 App 1 Best-of-N crossover Pareto curves have an honest day-1 baseline.

Usage:
    .venv/bin/python evals/run_openai_baseline.py --model 30b-dense-baseline --max-tokens 4096
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.verifiable_tasks import VerifiableTask, build_all_tasks, verify_task  # noqa: E402

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "30b-dense-baseline"
DEFAULT_TRACES = REPO_ROOT / "var" / "evals" / "baseline_30b_dense_traces.jsonl"
DEFAULT_SUMMARY = REPO_ROOT / "evals" / "baselines" / "baseline_30b_dense.json"

SYSTEM_PROMPT = (
    "You are a concise, precise problem solver. Follow the requested output tag format strictly "
    "(<answer>...</answer>, <regex>...</regex>, <sql>...</sql>, or <python>...</python>)."
)


def query_model(
    client: httpx.Client,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    t0 = time.perf_counter()
    resp = client.post(f"{base_url}/chat/completions", json=payload)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()
    data = resp.json()
    choice = data["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = data.get("usage") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason"),
        "elapsed_ms": round(elapsed_ms, 2),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "model_reported": data.get("model"),
    }


def summarize_results(records: list[dict[str, Any]], model: str, temperature: float, max_tokens: int) -> dict[str, Any]:
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_fam.setdefault(r["family"], []).append(r)

    def _agg(rs: list[dict[str, Any]]) -> dict[str, Any]:
        lat = [r["elapsed_ms"] for r in rs]
        ctok = [r["completion_tokens"] for r in rs if r.get("completion_tokens") is not None]
        n_ok = sum(1 for r in rs if r["ok"])
        trunc = sum(1 for r in rs if r.get("finish_reason") == "length")
        return {
            "n": len(rs),
            "passed": n_ok,
            "pass_at_1": round(n_ok / max(1, len(rs)), 4),
            "truncated_count": trunc,
            "latency_ms_mean": round(float(np.mean(lat)), 1) if lat else 0.0,
            "latency_ms_median": round(float(np.median(lat)), 1) if lat else 0.0,
            "latency_ms_p90": round(float(np.percentile(lat, 90)), 1) if lat else 0.0,
            "completion_tokens_mean": round(float(np.mean(ctok)), 1) if ctok else 0.0,
            "effective_tok_s_mean": round(
                float(np.mean([r["completion_tokens"] / (r["elapsed_ms"] / 1000.0) for r in rs if r.get("completion_tokens") and r["elapsed_ms"] > 0])),
                1,
            ) if ctok else 0.0,
        }

    return {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "thinking_enabled": True,
        "overall": _agg(records),
        "by_family": {fam: _agg(rs) for fam, rs in sorted(by_fam.items())},
    }


def main():
    parser = argparse.ArgumentParser(description="Run pinned Muse 1.5 30B baseline on verifiable micro-tasks")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--families", nargs="*", default=None, help="Subset of families (arith regex sql python)")
    parser.add_argument("--limit-per-family", type=int, default=None)
    parser.add_argument("--traces-out", type=Path, default=DEFAULT_TRACES)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    assert not args.model.startswith("default"), (
        f"Refusing to run reproducible baseline against mutable alias {args.model!r}; use a pinned instance ID."
    )

    tasks: list[VerifiableTask] = build_all_tasks()
    if args.families:
        fam_set = set(args.families)
        tasks = [t for t in tasks if t.family in fam_set]
    if args.limit_per_family is not None:
        counts: dict[str, int] = {}
        filtered = []
        for t in tasks:
            c = counts.get(t.family, 0)
            if c < args.limit_per_family:
                filtered.append(t)
                counts[t.family] = c + 1
        tasks = filtered

    # Load existing traces for clean resume
    args.traces_out.parent.mkdir(parents=True, exist_ok=True)
    done_by_id: dict[str, dict[str, Any]] = {}
    if args.traces_out.exists():
        for line in args.traces_out.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done_by_id[rec["task_id"]] = rec
        print(f"[openai_baseline] resuming: {len(done_by_id)} / {len(tasks)} tasks already recorded", flush=True)

    # Warmup call (excluded from benchmark timing, wakes OpenAI-compatible server if idle)
    client = httpx.Client(timeout=args.timeout)
    try:
        print(f"[openai_baseline] warming up {args.model} at {args.base_url}...", flush=True)
        w = query_model(client, args.base_url, args.model, "Reply with <answer>42</answer>.", max_tokens=256, temperature=0.0)
        print(f"[openai_baseline] warmup ready in {w['elapsed_ms']:.0f} ms (model_reported={w['model_reported']})", flush=True)

        with open(args.traces_out, "a") as fout:
            for idx, task in enumerate(tasks, 1):
                if task.id in done_by_id:
                    continue
                res = query_model(client, args.base_url, args.model, task.prompt, args.max_tokens, args.temperature)
                # Prefer final content; fall back to reasoning only if content is empty
                text_to_verify = res["content"] if res["content"].strip() else res["reasoning"]
                ok, detail = verify_task(task, text_to_verify)
                rec = {
                    "task_id": task.id,
                    "family": task.family,
                    "ok": ok,
                    "detail": detail,
                    "elapsed_ms": res["elapsed_ms"],
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "finish_reason": res["finish_reason"],
                    "content": res["content"],
                    "reasoning_chars": len(res["reasoning"]),
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                done_by_id[task.id] = rec
                if idx % 10 == 0 or idx == len(tasks):
                    n_ok = sum(1 for t in tasks if t.id in done_by_id and done_by_id[t.id]["ok"])
                    n_done = sum(1 for t in tasks if t.id in done_by_id)
                    print(
                        f"[openai_baseline] {n_done:3d}/{len(tasks)} | pass@1={n_ok}/{n_done} ({100*n_ok/n_done:.1f}%) "
                        f"| last={task.id} ok={ok} {res['elapsed_ms']:.0f}ms ({res['completion_tokens']} tok, {res['finish_reason']})",
                        flush=True,
                    )
    finally:
        client.close()

    ordered_records = [done_by_id[t.id] for t in tasks if t.id in done_by_id]
    summary = summarize_results(ordered_records, args.model, args.temperature, args.max_tokens)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.summary_out.with_name(f".{args.summary_out.name}.tmp")
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(args.summary_out)
    print(f"[openai_baseline] summary saved to {args.summary_out}:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
