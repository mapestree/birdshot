"""Targeted Micro-Domain SFT + Best-of-N Crossover Probe (Testing the p_base > 0 Hypothesis).

Tests whether seeding a small, strictly disjoint synthetic SFT pack of SQLite queries, regexes,
and carry-chain arithmetic (~3 min on 1 GPU) onto `stage2b_sft_nvfp4/best.pt` unlocks Best-of-N
crossover on the official held-out 160-task suite (`evals/verifiable_tasks.py`).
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

from apps.best_of_n.run_pareto import run_pareto_sweep  # noqa: E402
from csrc.export_birdshot import export_cartridge, export_core  # noqa: E402
from evals.eval_checkpoint import load_checkpoint_model  # noqa: E402
from src.tokenizer import ASST_ID, EOS_ID, PAD_ID, USER_ID, load_tokenizer  # noqa: E402


def gen_disjoint_micro_sft(n_per_fam: int = 2000, seed: int = 555123) -> list[tuple[str, str]]:
    """Generate disjoint synthetic SQL, regex, and arithmetic SFT pairs (different schemas/patterns from eval)."""
    rng = random.Random(seed)
    pairs: list[tuple[str, str]] = []

    # 1. Disjoint SQLite queries (schemas: books/authors, flights/airports, movies/reviews, sensors/readings)
    sql_templates = [
        (
            "CREATE TABLE books (id INT, title TEXT, author TEXT, genre TEXT, pages INT, price REAL);",
            [
                ("Return title and price of all books in genre '{g}', ordered by price ASC.",
                 "SELECT title, price FROM books WHERE genre = '{g}' ORDER BY price ASC;"),
                ("Count how many books exist per genre, ordered by count DESC, genre ASC.",
                 "SELECT genre, COUNT(*) AS cnt FROM books GROUP BY genre ORDER BY cnt DESC, genre ASC;"),
                ("Return the top {k} longest books by pages (title, pages), ordered by pages DESC, title ASC.",
                 "SELECT title, pages FROM books ORDER BY pages DESC, title ASC LIMIT {k};"),
                ("Return each author and their average book price (ROUND to 2 decimals) for authors with at least 2 books.",
                 "SELECT author, ROUND(AVG(price), 2) FROM books GROUP BY author HAVING COUNT(*) >= 2 ORDER BY author ASC;"),
            ],
            {"g": ["SciFi", "History", "Mystery", "Drama"], "k": [2, 3, 5]},
        ),
        (
            "CREATE TABLE flights (id INT, origin TEXT, dest TEXT, airline TEXT, mins INT, fare REAL);",
            [
                ("Return distinct airlines flying from '{o}', ordered alphabetically.",
                 "SELECT DISTINCT airline FROM flights WHERE origin = '{o}' ORDER BY airline ASC;"),
                ("Compute total fare and flight count per airline, ordered by total fare DESC.",
                 "SELECT airline, SUM(fare) AS tot, COUNT(*) FROM flights GROUP BY airline ORDER BY tot DESC;"),
                ("Find all flights with mins <= {m} and fare < {f}, returning id and dest ordered by fare ASC.",
                 "SELECT id, dest FROM flights WHERE mins <= {m} AND fare < {f} ORDER BY fare ASC;"),
            ],
            {"o": ["JFK", "LAX", "ORD", "SFO"], "m": [90, 120, 180], "f": [200, 350, 500]},
        ),
        (
            "CREATE TABLE sensors (id INT, room TEXT, kind TEXT); CREATE TABLE readings (id INT, sensor_id INT, val REAL, ts INT);",
            [
                ("Return each room and its maximum reading val by joining sensors and readings, ordered by room ASC.",
                 "SELECT s.room, MAX(r.val) FROM sensors s JOIN readings r ON s.id = r.sensor_id GROUP BY s.room ORDER BY s.room ASC;"),
                ("Return sensor id and average val for kind = '{k}', ordered by average DESC.",
                 "SELECT s.id, AVG(r.val) AS avg_v FROM sensors s JOIN readings r ON s.id = r.sensor_id WHERE s.kind = '{k}' GROUP BY s.id ORDER BY avg_v DESC;"),
                ("Return rooms that have NO readings at all, ordered alphabetically.",
                 "SELECT s.room FROM sensors s LEFT JOIN readings r ON s.id = r.sensor_id WHERE r.id IS NULL ORDER BY s.room ASC;"),
            ],
            {"k": ["temp", "humid", "co2", "lux"]},
        ),
    ]
    for i in range(n_per_fam):
        schema, qlist, vals = sql_templates[i % len(sql_templates)]
        q_tpl, a_tpl = rng.choice(qlist)
        kw = {k: rng.choice(v) for k, v in vals.items()}
        prompt = f"SQLite schema:\n{schema}\n\nTask: {q_tpl.format(**kw)}\nPut only the SQLite SELECT query inside <sql>...</sql>."
        reply = f"<sql>{a_tpl.format(**kw)}</sql>"
        pairs.append((prompt, reply))

    # 2. Disjoint Regex synthesis (character classes, anchors, counts, prefixes/suffixes, alternations)
    regex_gens = [
        lambda r: (
            f"Write a Python regex (for re.fullmatch) that matches strings starting with '{r.choice(['AB','XY','ID','PR'])}' followed by exactly {r.randint(2,5)} digits.",
            lambda p, n: f"{p}\\d{{{n}}}",
        ),
        lambda r: (
            "alt",
            None,
        ),
    ]
    prefixes = ["AB", "XY", "ID", "PR", "TK", "SN", "US", "EU"]
    words = ["cat", "dog", "red", "blue", "foo", "bar", "east", "west", "ok", "err"]
    for i in range(n_per_fam):
        kind = i % 6
        if kind == 0:
            p = rng.choice(prefixes)
            n = rng.randint(2, 6)
            prompt = f"Write a Python regex (used with re.fullmatch) matching '{p}' followed by exactly {n} digits. Put only the regex inside <regex>...</regex>."
            reply = f"<regex>{p}\\d{{{n}}}</regex>"
        elif kind == 1:
            lo, hi = rng.randint(2, 4), rng.randint(5, 8)
            prompt = f"Write a Python regex (used with re.fullmatch) matching {lo} to {hi} lowercase ASCII letters. Put only the regex inside <regex>...</regex>."
            reply = f"<regex>[a-z]{{{lo},{hi}}}</regex>"
        elif kind == 2:
            w1, w2 = rng.sample(words, 2)
            prompt = f"Write a Python regex (used with re.fullmatch) matching either '{w1}' or '{w2}' followed by a hyphen and 2 digits. Put only the regex inside <regex>...</regex>."
            reply = f"<regex>(?:{w1}|{w2})-\\d{{2}}</regex>"
        elif kind == 3:
            c = rng.choice(["a", "e", "x", "z"])
            prompt = f"Write a Python regex (used with re.fullmatch) matching non-empty lowercase strings containing no '{c}'. Put only the regex inside <regex>...</regex>."
            reply = f"<regex>[a-z&&[^{c}]]+</regex>" if False else f"<regex>(?!.*{c})[a-z]+</regex>"
        elif kind == 4:
            sep = rng.choice(["-", ":", "/"])
            n1, n2 = rng.randint(2, 4), rng.randint(2, 4)
            prompt = f"Write a Python regex (used with re.fullmatch) matching {n1} uppercase letters, '{sep}', and {n2} digits. Put only the regex inside <regex>...</regex>."
            reply = f"<regex>[A-Z]{{{n1}}}{sep}\\d{{{n2}}}</regex>"
        else:
            prompt = "Write a Python regex (used with re.fullmatch) matching an optional leading minus sign followed by 1 to 4 digits. Put only the regex inside <regex>...</regex>."
            reply = "<regex>-?\\d{1,4}</regex>"
        pairs.append((prompt, reply))

    # 3. Disjoint carry-chain arithmetic (2-4 digits)
    for i in range(n_per_fam):
        kind = i % 4
        if kind == 0:
            a, b = rng.randint(10, 9999), rng.randint(10, 9999)
            ans = a + b
            da = [int(c) for c in str(a)][::-1]
            db = [int(c) for c in str(b)][::-1]
            carry = 0
            steps = []
            for k in range(max(len(da), len(db))):
                x = da[k] if k < len(da) else 0
                y = db[k] if k < len(db) else 0
                s = x + y + carry
                steps.append(f"{x}+{y}+{carry}={s} (w={s%10},c={s//10})")
                carry = s // 10
            if carry:
                steps.append(f"carry={carry}")
            prompt = f"Compute the exact integer value of {a} + {b}. Put only the final integer inside <answer>...</answer>."
            reply = f"<think> {'; '.join(steps)} </think> <answer>{ans}</answer>"
        elif kind == 1:
            a, b = rng.randint(100, 9999), rng.randint(100, 9999)
            ans = a - b
            prompt = f"Compute the exact integer value of {a} - {b}. Put only the final integer inside <answer>...</answer>."
            reply = f"<think> {a} - {b} = {ans} </think> <answer>{ans}</answer>"
        elif kind == 2:
            a, b = rng.randint(12, 499), rng.randint(11, 99)
            ans = a * b
            prompt = f"Compute the exact integer value of {a} * {b}. Put only the final integer inside <answer>...</answer>."
            reply = f"<think> {a} * {b} = {ans} </think> <answer>{ans}</answer>"
        else:
            a, b = rng.randint(100, 9999), rng.randint(11, 97)
            q, r = divmod(a, b)
            prompt = f"Compute the exact remainder when {a} is divided by {b} (i.e., {a} mod {b}). Put only the final integer inside <answer>...</answer>."
            reply = f"<think> {a} = {b}*{q} + {r}, remainder={r} </think> <answer>{r}</answer>"
        pairs.append((prompt, reply))

    rng.shuffle(pairs)
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Targeted micro-domain SFT + Best-of-N crossover test")
    parser.add_argument("--sft-ckpt", type=Path, default=Path("checkpoints/stage2b_sft_nvfp4/best.pt"))
    parser.add_argument("--work-dir", type=Path, default=Path("var/targeted_sft"))
    parser.add_argument("--out-json", type=Path, default=Path("var/evals/app1_targeted_sft_nvfp4.json"))
    parser.add_argument("--lib-path", type=Path, default=None, help="Optional custom compiled sm_120a .so (e.g. 18.4M L2 engine)")
    parser.add_argument("--n-gpus", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()

    pairs = gen_disjoint_micro_sft(n_per_fam=2500, seed=555123)
    encoded = []
    for u, a in pairs:
        u_ids = [USER_ID] + tok.encode(" " + u).ids + [ASST_ID]
        a_ids = tok.encode(" " + a).ids + [EOS_ID]
        if len(u_ids) + len(a_ids) <= 384:
            encoded.append((u_ids + a_ids, len(u_ids)))
    print(f"[targeted-sft] prepared {len(encoded):,} disjoint SQL/regex/arith examples", flush=True)

    ckpt = torch.load(args.sft_ckpt, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    model, _ = load_checkpoint_model(args.sft_ckpt, device)
    if model.engram is not None:
        model.engram.table.weight.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    t0 = time.perf_counter()
    model.train()
    rng = random.Random(42)
    total_steps = args.epochs * (len(encoded) // args.batch_size)
    step = 0
    for ep in range(args.epochs):
        rng.shuffle(encoded)
        for i in range(0, len(encoded) - args.batch_size + 1, args.batch_size):
            step += 1
            batch = encoded[i : i + args.batch_size]
            L = max(len(s) for s, _ in batch)
            x = torch.full((len(batch), L), PAD_ID, dtype=torch.long, device=device)
            y = torch.full((len(batch), L), PAD_ID, dtype=torch.long, device=device)
            for r, (seq, pl) in enumerate(batch):
                x[r, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                # Assistant-only loss mask!
                y[r, pl - 1 : len(seq) - 1] = torch.tensor(seq[pl:], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(total_steps, 1)))
            for pg in opt.param_groups:
                pg["lr"] = args.lr * lr_mult
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, _ = model(x[:, :-1], loops=2)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, :-1].reshape(-1), ignore_index=PAD_ID)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            if step % 100 == 0 or step == total_steps:
                print(f"[targeted-sft step {step:4d}/{total_steps}] ce={loss.item():.4f} (ppl={math.exp(min(loss.item(), 20)):.2f})", flush=True)

    train_s = time.perf_counter() - t0
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    core_p = export_core(sd, cfg_dict, args.work_dir / "core.bin")
    cart_p = export_cartridge(sd, args.work_dir / "engram_default.bin")
    del model
    torch.cuda.empty_cache()

    res = run_pareto_sweep(
        core_path=core_p, cart_path=cart_p,
        k_values=[1, 8, 32, 128, 512, 2048],
        n_gpus=args.n_gpus, loops=2, max_new_tokens=128, temperature=0.8, rep_penalty=0.3, seed=20261228,
        lib_path=args.lib_path,
    )
    res["targeted_sft_train_s"] = round(train_s, 2)
    res["targeted_sft_examples"] = len(encoded)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2))
    print(f"[targeted-sft] saved -> {args.out_json}")


if __name__ == "__main__":
    main()
