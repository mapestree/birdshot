"""Phase 5 Stage 5.2b — Unconfounded Disjoint-Domain Cartridge Algebra (H12).

Why Stage 5.2b? Stage 5.2 (`5F`) revealed that sculpting Kiwix on top of Stage 5.1's W_0
had zero solo Kiwix gain because W_0 was already trained on 30% Kiwix (360M tok) — while
SFT/Code unlearning selectivity already jumped cleanly from 9.7x (64M) -> 12.9x (256M) -> 15.4x (1G).

Stage 5.2b tests TWO genuinely unseen, mutually disjoint target domains on the exact same
Stage 5.1 base cartridges W_0 (64 MiB vs 256 MiB vs 1 GiB) and 100% frozen 18.42M NVFP4 core:
  - Domain A (`Chat/SFT`):  SmolTalk conversational instruction stream (`data/sft/train_tokens.bin`)
  - Domain B (`Formal DSL`): Strictly disjoint synthetic SQLite + Regex + Python + Carry-Arith
                             stream (train schemas/templates vs held-out val schemas/templates).

Measures across 64 MiB -> 256 MiB -> 1.0 GiB:
  1. Exact row collision overlap & cosine interference between delta_chat and delta_formal
  2. Zero-retraining linear composition: W_0 + alpha * delta_chat + beta * delta_formal
     (simultaneous retention % of BOTH unseen specialists + FineWeb/Kiwix preservation)
  3. Surgical unlearning: W_0 - gamma * delta_chat and W_0 - gamma * delta_formal
     (exact selectivity ratio = target NLL rise / FineWeb collateral NLL rise).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from csrc.export_birdshot import CARTRIDGE_MAGIC, FORMAT_VERSION  # noqa: E402
from evals.eval_checkpoint import load_checkpoint_model  # noqa: E402
from evals.harness import eval_val_nll  # noqa: E402
from src.model import ENGRAM_TABLES_BY_MB  # noqa: E402
from src.tokenizer import EOS_ID, PAD_ID, load_tokenizer  # noqa: E402


def build_formal_dsl_tokens(tok, target_tokens: int, seed: int, is_val: bool = False) -> np.ndarray:
    """Build a dense, structured Formal DSL token stream (SQL + Regex + Python + Carry-Arith)
    with strictly disjoint schemas/entities between train and val splits."""
    rng = random.Random(seed)
    if not is_val:
        sql_specs = [
            ("books", "id INT, title TEXT, author TEXT, genre TEXT, pages INT, price REAL",
             "genre", ["SciFi", "History", "Mystery", "Drama", "Poetry", "Essays"],
             "author", "pages", "price", "title"),
            ("flights", "id INT, origin TEXT, dest TEXT, airline TEXT, mins INT, fare REAL",
             "origin", ["JFK", "LAX", "ORD", "SFO", "SEA", "BOS"],
             "airline", "mins", "fare", "dest"),
            ("sensors", "id INT, zone TEXT, model TEXT, temp REAL, humidity REAL, battery INT",
             "zone", ["North", "South", "East", "West", "Roof", "Vault"],
             "model", "battery", "temp", "zone"),
            ("orders", "id INT, region TEXT, vendor TEXT, qty INT, total REAL, tier TEXT",
             "region", ["EMEA", "APAC", "NA", "LATAM", "ANZ"],
             "vendor", "qty", "total", "tier"),
        ]
        py_names = ["sum_even", "count_gt", "clamp_vec", "dot_pair", "scale_pos", "max_diff"]
        rx_prefixes = ["INV", "ORD", "SKU", "LOG", "USR", "JOB"]
    else:
        sql_specs = [
            ("clinics", "id INT, ward TEXT, doctor TEXT, visits INT, cost REAL, code TEXT",
             "ward", ["Cardio", "Neuro", "Ortho", "Peds", "ER"],
             "doctor", "visits", "cost", "code"),
            ("vessels", "id INT, port TEXT, captain TEXT, tons INT, knots REAL, flag TEXT",
             "port", ["Rotterdam", "Busan", "Antwerp", "Hamburg", "Singapore"],
             "captain", "tons", "knots", "flag"),
        ]
        py_names = ["sum_odd", "count_lt", "norm_vec", "diff_pair", "shift_pos", "min_gap"]
        rx_prefixes = ["TXN", "PKG", "REQ", "DOC"]

    buf: list[int] = []
    while len(buf) < target_tokens:
        kind = rng.randint(0, 3)
        if kind == 0:
            tbl, cols, cat_col, cats, grp_col, int_col, real_col, txt_col = rng.choice(sql_specs)
            cval = rng.choice(cats)
            k = rng.randint(2, 12)
            thresh = rng.randint(10, 500)
            qtype = rng.randint(0, 3)
            if qtype == 0:
                txt = (
                    f"### SQL\nSCHEMA: CREATE TABLE {tbl} ({cols});\n"
                    f"TASK: Select {txt_col} and {real_col} where {cat_col} = '{cval}' ordered by {real_col} ASC LIMIT {k}.\n"
                    f"QUERY: SELECT {txt_col}, {real_col} FROM {tbl} WHERE {cat_col} = '{cval}' ORDER BY {real_col} ASC LIMIT {k};"
                )
            elif qtype == 1:
                txt = (
                    f"### SQL\nSCHEMA: CREATE TABLE {tbl} ({cols});\n"
                    f"TASK: Group by {grp_col}, return count and ROUND(AVG({real_col}), 2) where {int_col} >= {thresh}.\n"
                    f"QUERY: SELECT {grp_col}, COUNT(*) AS n, ROUND(AVG({real_col}), 2) FROM {tbl} WHERE {int_col} >= {thresh} GROUP BY {grp_col} ORDER BY n DESC;"
                )
            elif qtype == 2:
                txt = (
                    f"### SQL\nSCHEMA: CREATE TABLE {tbl} ({cols});\n"
                    f"TASK: Return distinct {grp_col} with SUM({int_col}) > {thresh * 2} ordered alphabetically.\n"
                    f"QUERY: SELECT {grp_col}, SUM({int_col}) AS s FROM {tbl} GROUP BY {grp_col} HAVING s > {thresh * 2} ORDER BY {grp_col} ASC;"
                )
            else:
                txt = (
                    f"### SQL\nSCHEMA: CREATE TABLE {tbl} ({cols});\n"
                    f"TASK: Top {k} rows by {int_col} DESC where {cat_col} != '{cval}'.\n"
                    f"QUERY: SELECT id, {txt_col}, {int_col} FROM {tbl} WHERE {cat_col} != '{cval}' ORDER BY {int_col} DESC LIMIT {k};"
                )
        elif kind == 1:
            pfx = rng.choice(rx_prefixes)
            d1, d2 = rng.randint(2, 6), rng.randint(2, 5)
            sep = rng.choice(["-", "_", ":"])
            mode = rng.randint(0, 2)
            if mode == 0:
                txt = (
                    f"### REGEX\nSPEC: Match code starting with '{pfx}{sep}' followed by {d1} digits, '{sep}', and {d2} uppercase letters.\n"
                    f"PATTERN: ^{pfx}{sep}\\d{{{d1}}}{sep}[A-Z]{{{d2}}}$"
                )
            elif mode == 1:
                txt = (
                    f"### REGEX\nSPEC: Match lowercase slug of {d1} to {d1+d2} chars separated by '{sep}' ending in {d2} hex digits.\n"
                    f"PATTERN: ^[a-z]{{{d1},{d1+d2}}}{sep}[0-9a-f]{{{d2}}}$"
                )
            else:
                txt = (
                    f"### REGEX\nSPEC: Extract integer tag '{pfx}=' followed by optional sign and 1..{d1} digits.\n"
                    f"PATTERN: {pfx}=([+-]?\\d{{1,{d1}}})"
                )
        elif kind == 2:
            fn = rng.choice(py_names)
            k = rng.randint(2, 9)
            lim = rng.randint(5, 50)
            txt = (
                f"### PYTHON\nSPEC: Implement `{fn}(xs: list[int], k: int = {k}) -> int` clipping values to [0, {lim}].\n"
                f"CODE:\ndef {fn}(xs: list[int], k: int = {k}) -> int:\n"
                f"    acc = 0\n"
                f"    for v in xs:\n"
                f"        c = max(0, min({lim}, v))\n"
                f"        if c % k == 0:\n"
                f"            acc += c\n"
                f"    return acc"
            )
        else:
            a = rng.randint(120, 9876)
            b = rng.randint(120, 9876)
            op = rng.choice(["+", "-"])
            if op == "+":
                s = a + b
                txt = (
                    f"### ARITH\nEXPR: {a} + {b}\n"
                    f"TRACE: ones={a%10}+{b%10}={(a%10)+(b%10)}, tens={(a//10)%10}+{(b//10)%10}, total={s}\n"
                    f"RESULT: {s}"
                )
            else:
                if a < b:
                    a, b = b, a
                d = a - b
                txt = (
                    f"### ARITH\nEXPR: {a} - {b}\n"
                    f"TRACE: {a} minus {b} = {d} (check {d}+{b}={a})\n"
                    f"RESULT: {d}"
                )
        buf.extend(tok.encode(txt).ids)
        buf.append(EOS_ID)
    return np.asarray(buf[:target_tokens], dtype=np.uint16)


def load_cartridge_into_model(model, cart_path: Path, engram_mb: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    tables = ENGRAM_TABLES_BY_MB[engram_mb]
    model.cfg.engram_tables = tables
    model.cfg.engram_dropout = 0.0
    offsets = []
    cur = 0
    for _, _, n_rows in tables:
        offsets.append(cur)
        cur += n_rows
    model.engram.total_rows = cur
    model.engram.table_offsets = torch.tensor(offsets, dtype=torch.long, device=device)

    with open(cart_path, "rb") as f:
        magic = f.read(8)
        assert magic == CARTRIDGE_MAGIC
        ver = struct.unpack("<I", f.read(4))[0]
        assert ver == FORMAT_VERSION
        eff_scales = struct.unpack("<12f", f.read(48))
        raw_i8 = np.fromfile(f, dtype=np.int8)
    assert raw_i8.size == cur * 64

    w_fp32 = torch.from_numpy(raw_i8.reshape(cur, 64).astype(np.float32) / 127.0)
    raw_scales = torch.tensor([s * 127.0 * math.sqrt(6.0) for s in eff_scales], dtype=torch.float32)

    model.engram.table = nn.Embedding(cur, 64, sparse=True, device=device)
    with torch.no_grad():
        model.engram.table.weight.copy_(w_fp32.to(device))
        model.engram.table_scales.copy_(raw_scales.to(device))
    model.engram.table.weight.requires_grad_(True)
    model.engram.table_scales.requires_grad_(False)
    return w_fp32.clone(), raw_scales.clone()


def sculpt_specialist(
    model,
    w0_cpu: torch.Tensor,
    token_stream: np.ndarray,
    tokens_budget: int,
    batch_size: int = 32,
    ctx_len: int = 1024,
    lr: float = 3e-3,
    seed: int = 101,
    device: torch.device = torch.device("cuda:0"),
) -> torch.Tensor:
    with torch.no_grad():
        model.engram.table.weight.copy_(w0_cpu.to(device))
    opt = torch.optim.SparseAdam([model.engram.table.weight], lr=lr, betas=(0.9, 0.99))
    rng = np.random.default_rng(seed)
    n_tok = len(token_stream)
    steps = max(1, tokens_budget // (batch_size * ctx_len))
    model.train()
    for step in range(steps):
        lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(steps, 1)))
        for pg in opt.param_groups:
            pg["lr"] = lr * lr_mult
        offs = rng.integers(0, n_tok - ctx_len - 1, size=batch_size)
        xs = np.stack([token_stream[o : o + ctx_len + 1] for o in offs]).astype(np.int64)
        bx = torch.from_numpy(xs[:, :-1]).to(device, non_blocking=True)
        by = torch.from_numpy(xs[:, 1:]).to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(bx, loops=2, targets=by, ignore_index=PAD_ID)
        loss.backward()
        opt.step()
        model.engram.clamp_table_()

    w_new_cpu = model.engram.table.weight.detach().cpu().clone()
    opt.state.clear()
    torch.cuda.empty_cache()
    return w_new_cpu - w0_cpu


@torch.no_grad()
def eval_four_domains(
    model,
    w_cpu: torch.Tensor,
    fw_val: Path,
    kw_val: Path,
    chat_val: Path,
    dsl_val: Path,
    device: torch.device,
    max_tokens: int = 524_288,
) -> dict[str, dict[str, float]]:
    model.engram.table.weight.copy_(w_cpu.clamp(-1.0, 1.0).to(device))
    model.eval()
    out = {}
    for name, p in [("fineweb", fw_val), ("kiwix", kw_val), ("chat_sft", chat_val), ("formal_dsl", dsl_val)]:
        r = eval_val_nll(model, p, ctx_len=1024, max_tokens=max_tokens, batch_size=16, loops_list=(2,), engram_modes=(True,), device=device)["runs"]["engram_on_R2"]
        out[name] = {"nll": round(r["nll"], 5), "ppl": round(r["ppl"], 3)}
    return out


def compute_interference_stats(d_a: torch.Tensor, d_b: torch.Tensor, eps: float = 1e-4) -> dict[str, float]:
    act_a = d_a.norm(dim=-1) > eps
    act_b = d_b.norm(dim=-1) > eps
    both = act_a & act_b
    union = act_a | act_b
    n_both = int(both.sum().item())
    n_union = int(union.sum().item())
    if n_both > 0:
        cos = F.cosine_similarity(d_a[both], d_b[both], dim=-1)
        mean_cos = float(cos.mean().item())
        mean_abs_cos = float(cos.abs().mean().item())
    else:
        mean_cos, mean_abs_cos = 0.0, 0.0
    return {
        "active_rows_chat": int(act_a.sum().item()),
        "active_rows_dsl": int(act_b.sum().item()),
        "colliding_rows": n_both,
        "jaccard_overlap_pct": round(100.0 * n_both / max(n_union, 1), 2),
        "chat_rows_colliding_pct": round(100.0 * n_both / max(int(act_a.sum().item()), 1), 2),
        "dsl_rows_colliding_pct": round(100.0 * n_both / max(int(act_b.sum().item()), 1), 2),
        "shared_row_mean_cos": round(mean_cos, 4),
        "shared_row_mean_abs_cos": round(mean_abs_cos, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 5.2b — Disjoint-Domain Cartridge Algebra (Chat + Formal DSL)")
    parser.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/stage1e_nvfp4_l2_20m_256m/best.pt"))
    parser.add_argument("--sizes-mb", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--chat-tokens", type=int, default=25_000_000)
    parser.add_argument("--dsl-tokens", type=int, default=12_000_000)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--out-json", type=Path, default=Path("var/evals/phase5_cartridge_algebra_disjoint.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    tok = load_tokenizer()

    tmp_dir = REPO_ROOT / "var" / "dsl_algebra_shards"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    dsl_train_path = tmp_dir / "dsl_train.bin"
    dsl_val_path = tmp_dir / "dsl_val.bin"

    print("[algebra-v2] Generating strictly disjoint Formal DSL train (6M tok) & val (550K tok) shards...", flush=True)
    dsl_train = build_formal_dsl_tokens(tok, target_tokens=6_000_000, seed=4201, is_val=False)
    dsl_val = build_formal_dsl_tokens(tok, target_tokens=550_000, seed=9907, is_val=True)
    dsl_train.tofile(dsl_train_path)
    dsl_val.tofile(dsl_val_path)

    model, _ = load_checkpoint_model(args.base_ckpt, device)
    for p in model.parameters():
        p.requires_grad_(False)

    fw_val = REPO_ROOT / "data" / "shards" / "fineweb_edu" / "val.bin"
    kw_val = REPO_ROOT / "data" / "shards" / "kiwix_wiki" / "val.bin"
    chat_val = REPO_ROOT / "data" / "sft" / "val_tokens.bin"
    chat_stream = np.memmap(REPO_ROOT / "data" / "sft" / "train_tokens.bin", dtype=np.uint16, mode="r")

    results_by_size: dict[str, Any] = {}
    for emb in args.sizes_mb:
        ts0 = time.perf_counter()
        cart_p = REPO_ROOT / "checkpoints" / f"phase5_engram_{emb}m" / f"engram_{emb}m.bin"
        assert cart_p.exists(), f"Missing cartridge: {cart_p}"
        print(f"\n=== [algebra-v2] E={emb} MiB (base={cart_p}) ===", flush=True)
        w0_cpu, _ = load_cartridge_into_model(model, cart_p, emb, device)

        res_base = eval_four_domains(model, w0_cpu, fw_val, kw_val, chat_val, dsl_val_path, device)
        print(
            f"  base      : FW={res_base['fineweb']['ppl']:.2f} | KW={res_base['kiwix']['ppl']:.2f} | "
            f"Chat={res_base['chat_sft']['ppl']:.2f} | DSL={res_base['formal_dsl']['ppl']:.2f}",
            flush=True,
        )

        d_chat = sculpt_specialist(model, w0_cpu, chat_stream, tokens_budget=args.chat_tokens, lr=args.lr, seed=101, device=device)
        d_dsl = sculpt_specialist(model, w0_cpu, dsl_train, tokens_budget=args.dsl_tokens, lr=args.lr, seed=202, device=device)

        interf = compute_interference_stats(d_chat, d_dsl)
        print(f"  collision : {interf}", flush=True)

        res_chat = eval_four_domains(model, w0_cpu + d_chat, fw_val, kw_val, chat_val, dsl_val_path, device)
        res_dsl = eval_four_domains(model, w0_cpu + d_dsl, fw_val, kw_val, chat_val, dsl_val_path, device)
        print(
            f"  spec_chat : FW={res_chat['fineweb']['ppl']:.2f} | KW={res_chat['kiwix']['ppl']:.2f} | "
            f"Chat={res_chat['chat_sft']['ppl']:.2f} | DSL={res_chat['formal_dsl']['ppl']:.2f}",
            flush=True,
        )
        print(
            f"  spec_dsl  : FW={res_dsl['fineweb']['ppl']:.2f} | KW={res_dsl['kiwix']['ppl']:.2f} | "
            f"Chat={res_dsl['chat_sft']['ppl']:.2f} | DSL={res_dsl['formal_dsl']['ppl']:.2f}",
            flush=True,
        )

        gain_chat_solo = res_base["chat_sft"]["nll"] - res_chat["chat_sft"]["nll"]
        gain_dsl_solo = res_base["formal_dsl"]["nll"] - res_dsl["formal_dsl"]["nll"]

        merges = []
        for alpha, beta in [(1.0, 1.0), (0.85, 0.85), (0.7, 0.7), (0.5, 0.5)]:
            r_m = eval_four_domains(model, w0_cpu + alpha * d_chat + beta * d_dsl, fw_val, kw_val, chat_val, dsl_val_path, device)
            gc = res_base["chat_sft"]["nll"] - r_m["chat_sft"]["nll"]
            gd = res_base["formal_dsl"]["nll"] - r_m["formal_dsl"]["nll"]
            ret_c = gc / max(gain_chat_solo, 1e-6)
            ret_d = gd / max(gain_dsl_solo, 1e-6)
            row = {
                "alpha_chat": alpha,
                "beta_dsl": beta,
                "metrics": r_m,
                "chat_gain_retained_pct": round(100.0 * ret_c, 1),
                "dsl_gain_retained_pct": round(100.0 * ret_d, 1),
                "mean_gain_retained_pct": round(50.0 * (ret_c + ret_d), 1),
                "fw_delta_nll": round(r_m["fineweb"]["nll"] - res_base["fineweb"]["nll"], 5),
            }
            merges.append(row)
            print(
                f"  merge({alpha:.2f},{beta:.2f}): FW={r_m['fineweb']['ppl']:.2f} ({row['fw_delta_nll']:+.4f}) | "
                f"Chat={r_m['chat_sft']['ppl']:.2f} ({row['chat_gain_retained_pct']:.1f}% ret) | "
                f"DSL={r_m['formal_dsl']['ppl']:.2f} ({row['dsl_gain_retained_pct']:.1f}% ret) | "
                f"mean={row['mean_gain_retained_pct']:.1f}%",
                flush=True,
            )

        unlearns = []
        for target_name, delta, domain_key in [("chat", d_chat, "chat_sft"), ("dsl", d_dsl, "formal_dsl")]:
            for gamma in (0.5, 1.0):
                r_u = eval_four_domains(model, w0_cpu - gamma * delta, fw_val, kw_val, chat_val, dsl_val_path, device)
                d_tgt = r_u[domain_key]["nll"] - res_base[domain_key]["nll"]
                d_fw = r_u["fineweb"]["nll"] - res_base["fineweb"]["nll"]
                d_kw = r_u["kiwix"]["nll"] - res_base["kiwix"]["nll"]
                sel = d_tgt / max(abs(d_fw), 1e-6)
                row = {
                    "unlearn_target": target_name,
                    "gamma": gamma,
                    "metrics": r_u,
                    "target_delta_nll": round(d_tgt, 5),
                    "fineweb_delta_nll": round(d_fw, 5),
                    "kiwix_delta_nll": round(d_kw, 5),
                    "selectivity_vs_fw": round(sel, 2),
                }
                unlearns.append(row)
                print(
                    f"  sub_{target_name}(-{gamma:.1f}): target={r_u[domain_key]['ppl']:.2f} ({d_tgt:+.4f} NLL) | "
                    f"FW={r_u['fineweb']['ppl']:.2f} ({d_fw:+.4f}) | selectivity={sel:.1f}x",
                    flush=True,
                )

        results_by_size[f"{emb}m"] = {
            "engram_mb": emb,
            "elapsed_s": round(time.perf_counter() - ts0, 2),
            "collision_stats": interf,
            "base": res_base,
            "specialist_chat": res_chat,
            "specialist_dsl": res_dsl,
            "solo_nll_gains": {"chat_sft": round(gain_chat_solo, 5), "formal_dsl": round(gain_dsl_solo, 5)},
            "linear_merges": merges,
            "unlearning_subtractions": unlearns,
        }
        del w0_cpu, d_chat, d_dsl
        torch.cuda.empty_cache()

    report = {
        "core_ckpt": str(args.base_ckpt),
        "chat_tokens": args.chat_tokens,
        "dsl_tokens": args.dsl_tokens,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "by_size": results_by_size,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[algebra-v2] DONE in {report['elapsed_s']:.1f}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
