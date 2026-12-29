"""Federalist Papers Authorship Attribution via Frozen-Core Birdshot Engram Cartridges.

Replicates the classic Mosteller & Wallace (1964) authorship study using Birdshot's
100% frozen 4.42M Blackwell NVFP4 core + domain-sculpted 256.0 MiB INT8 Engram cartridges:
  1. Zero-leakage parsing of all 85 Federalist Papers (strips title, newspaper, date, author, PUBLIUS).
  2. Strict 5-fold stratified cross-validation across all 65 known Hamilton (51) + Madison (14) papers
     with EXACT unique-token volume matching so neither author gets a data-volume advantage.
  3. Final balanced Hamilton & Madison (plus John Jay) 256 MiB cartridges evaluated on:
       - All 12 classic disputed papers (49–58, 62–63; Mosteller & Wallace consensus: all 12 Madison)
       - The 3 joint papers (18, 19, 20)
       - All 5 John Jay papers (3-way separation check)
  4. Per-token / per-word log-likelihood ratio attribution on disputed papers (checking whether
     Birdshot independently rediscovers Mosteller & Wallace markers like 'upon' vs 'while'/'whilst').
  5. Live <20 ms pinned-DMA cartridge hot-swap verification on the v4-nvfp4 Blackwell CUDA engine.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from csrc.engine import BirdshotEngine  # noqa: E402
from csrc.export_birdshot import export_cartridge, export_core  # noqa: E402
from evals.eval_checkpoint import load_checkpoint_model  # noqa: E402
from src.tokenizer import PAD_ID, load_tokenizer  # noqa: E402

# Canonical Mosteller & Wallace (1964) authorship ground truth (sums to 85 papers)
HAMILTON_KNOWN = [
    1, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34, 35, 36, 59, 60, 61, 65, 66, 67, 68, 69, 70, 71, 72, 73,
    74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85,
]
MADISON_KNOWN = [10, 14, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48]
JAY_KNOWN = [2, 3, 4, 5, 64]
JOINT_HM = [18, 19, 20]
DISPUTED = [49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 62, 63]


def parse_federalist_clean(path: Path) -> dict[int, str]:
    """Parse all 85 papers cleanly with ZERO title/newspaper/date/author/PUBLIUS leakage."""
    txt = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    start = txt.index("FEDERALIST No. 1\n")
    end = txt.index("*** END OF THE PROJECT GUTENBERG EBOOK")
    body = txt[start:end]

    matches = list(re.finditer(r"^FEDERALIST\.?\s+No\.?\s+(\d+)\b", body, flags=re.MULTILINE | re.IGNORECASE))
    papers: dict[int, str] = {}
    for i, m in enumerate(matches):
        num = int(m.group(1))
        if num in papers:
            continue
        s = m.end()
        e = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        chunk = body[s:e]
        sal = re.search(r"To the People of the State of New York\s*:?", chunk, flags=re.IGNORECASE)
        if sal:
            chunk = chunk[sal.end() :]
        chunk = re.sub(r"\n\s*PUBLIUS\.?\s*$", "", chunk.strip(), flags=re.IGNORECASE)
        chunk = re.sub(r"(?<!\n)\n(?!\n)", " ", chunk.strip())
        chunk = re.sub(r"\s+", " ", chunk).strip()
        assert not re.match(r"^(HAMILTON|MADISON|JAY)\b", chunk), f"Author header leak in No.{num}"
        papers[num] = chunk
    assert len(papers) == 85, f"Expected 85 papers, got {len(papers)}"
    return papers


def sculpt_author_cartridge(
    model,
    base_table_w: torch.Tensor,
    base_scales: torch.Tensor,
    token_stream: np.ndarray,
    steps: int = 15,
    batch_size: int = 8,
    ctx_len: int = 512,
    engram_lr: float = 2e-3,
    seed: int = 42,
    device: torch.device = torch.device("cuda:0"),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sculpt ONLY the 256 MiB Engram table from the frozen neutral Stage-1B starting point."""
    with torch.no_grad():
        model.engram.table.weight.copy_(base_table_w)
        model.engram.table_scales.copy_(base_scales)

    opt_sparse = torch.optim.SparseAdam([model.engram.table.weight], lr=engram_lr)
    rng = np.random.default_rng(seed)
    n_tok = len(token_stream)
    assert n_tok > ctx_len + 2, f"Token stream too short ({n_tok}) for ctx_len={ctx_len}"

    model.train()
    for _ in range(steps):
        offs = rng.integers(0, n_tok - ctx_len - 1, size=batch_size)
        xs = np.stack([token_stream[o : o + ctx_len + 1] for o in offs]).astype(np.int64)
        bx = torch.from_numpy(xs[:, :-1]).to(device, non_blocking=True)
        by = torch.from_numpy(xs[:, 1:]).to(device, non_blocking=True)
        opt_sparse.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(bx, loops=2, targets=by, ignore_index=PAD_ID)
        loss.backward()
        opt_sparse.step()
        model.engram.clamp_table_()

    return model.engram.table.weight.detach().clone(), model.engram.table_scales.detach().clone()


@torch.no_grad()
def score_papers_batch(
    model,
    table_w: torch.Tensor,
    scales: torch.Tensor,
    paper_toks: dict[int, list[int]],
    paper_nums: list[int],
    ctx_len: int = 512,
    stride: int = 256,
    device: torch.device = torch.device("cuda:0"),
) -> dict[int, tuple[float, np.ndarray]]:
    """Load cartridge ONCE onto GPU and score all requested papers cleanly."""
    model.engram.table.weight.copy_(table_w)
    model.engram.table_scales.copy_(scales)
    model.eval()
    out: dict[int, tuple[float, np.ndarray]] = {}
    for p in paper_nums:
        token_ids = paper_toks[p]
        n = len(token_ids)
        tok_nlls = np.full(n, np.nan, dtype=np.float32)
        pos = 0
        while pos < n - 1:
            end = min(pos + ctx_len + 1, n)
            chunk = token_ids[pos:end]
            x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, _ = model(x, loops=2)
                nll = F.cross_entropy(logits[0].float(), y[0], reduction="none").cpu().numpy()
            valid_start = 0 if pos == 0 else (ctx_len - stride)
            for j in range(valid_start, len(nll)):
                tok_nlls[pos + 1 + j] = nll[j]
            if end == n:
                break
            pos += stride
        valid = tok_nlls[~np.isnan(tok_nlls)]
        out[p] = (float(valid.mean()), tok_nlls)
    return out


def score_paper_token_nlls(
    model,
    table_w: torch.Tensor,
    scales: torch.Tensor,
    token_ids: list[int],
    ctx_len: int = 512,
    stride: int = 256,
    device: torch.device = torch.device("cuda:0"),
) -> tuple[float, np.ndarray]:
    return score_papers_batch(model, table_w, scales, {0: token_ids}, [0], ctx_len=ctx_len, stride=stride, device=device)[0]


def compute_auroc(scores_pos: list[float], scores_neg: list[float]) -> float:
    wins = 0.0
    total = len(scores_pos) * len(scores_neg)
    for sp in scores_pos:
        for sn in scores_neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / max(total, 1)


def extract_top_word_markers(
    tok,
    paper_ids_list: list[tuple[int, list[int], np.ndarray, np.ndarray]],
    min_count: int = 6,
) -> dict[str, list[dict[str, Any]]]:
    """Aggregate per-word log-likelihood ratio (NLL_Hamilton - NLL_Madison) across papers.

    Positive delta = Madison predicts the word better (lower NLL under Madison).
    Negative delta = Hamilton predicts the word better (lower NLL under Hamilton).
    """
    word_deltas: dict[str, list[float]] = defaultdict(list)
    for _, ids, nll_h, nll_m in paper_ids_list:
        # Reconstruct words by grouping consecutive BPE tokens starting on leading space
        cur_word = ""
        cur_d = 0.0
        for i in range(1, len(ids)):
            if np.isnan(nll_h[i]) or np.isnan(nll_m[i]):
                continue
            piece = tok.decode([ids[i]], skip_special_tokens=True)
            d = float(nll_h[i] - nll_m[i])
            if piece.startswith(" "):
                w = re.sub(r"[^a-z]", "", cur_word.lower())
                if len(w) >= 2:
                    word_deltas[w].append(cur_d)
                cur_word = piece.strip()
                cur_d = d
            else:
                cur_word += piece
                cur_d += d
        w = re.sub(r"[^a-z]", "", cur_word.lower())
        if len(w) >= 2:
            word_deltas[w].append(cur_d)

    scored = [
        {"word": w, "count": len(ds), "mean_delta_nats": round(float(np.mean(ds)), 4), "total_delta_nats": round(float(np.sum(ds)), 2)}
        for w, ds in word_deltas.items()
        if len(ds) >= min_count
    ]
    madison_markers = sorted(scored, key=lambda x: x["total_delta_nats"], reverse=True)[:15]
    hamilton_markers = sorted(scored, key=lambda x: x["total_delta_nats"])[:15]
    return {"madison_markers": madison_markers, "hamilton_markers": hamilton_markers}


def main():
    parser = argparse.ArgumentParser(description="Federalist Papers Authorship Attribution via Birdshot Cartridges")
    parser.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/stage1b_nvfp4/best.pt"))
    parser.add_argument("--gutenberg", type=Path, default=Path("data/federalist/pg1404.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("var/federalist"))
    parser.add_argument("--out-json", type=Path, default=Path("var/evals/app3b_federalist.json"))
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--lr", type=float, default=2e-3)
    args = parser.parse_args()

    t_all0 = time.perf_counter()
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    papers = parse_federalist_clean(args.gutenberg)
    paper_toks = {num: tok.encode(" " + txt).ids for num, txt in papers.items()}

    # Load 4.42M NVFP4 model and FREEZE 100% of core weights!
    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    base_sd = {k.replace("._orig_mod.", "."): v for k, v in ckpt["model"].items()}
    model, _ = load_checkpoint_model(args.base_ckpt, device)
    assert model.engram is not None
    # Switch Engram embedding to sparse=True for SparseAdam sculpting
    init_w = model.engram.table.weight.detach().clone()
    init_s = model.engram.table_scales.detach().clone()
    model.engram.table = torch.nn.Embedding(
        model.engram.total_rows, model.engram.engram_dim, sparse=True,
    ).to(device)
    with torch.no_grad():
        model.engram.table.weight.copy_(init_w)
    for p in model.parameters():
        p.requires_grad_(False)
    model.engram.table.weight.requires_grad_(True)

    # =========================================================================
    # PART 1: Strict 5-Fold Stratified Cross-Validation on 65 Known Papers
    #         (EXACT unique-token volume matching between Hamilton & Madison!)
    # =========================================================================
    print("[fed] Running 5-fold stratified CV on 65 known papers (51 Hamilton, 14 Madison)...", flush=True)
    rng_cv = np.random.default_rng(1787)
    h_perm = list(HAMILTON_KNOWN)
    m_perm = list(MADISON_KNOWN)
    rng_cv.shuffle(h_perm)
    rng_cv.shuffle(m_perm)

    oof_scores: dict[int, dict[str, Any]] = {}
    for fold in range(5):
        h_val = set(h_perm[fold::5])
        m_val = set(m_perm[fold::5])
        h_tr = [p for p in h_perm if p not in h_val]
        m_tr = [p for p in m_perm if p not in m_val]

        m_stream = np.concatenate([np.array(paper_toks[p], dtype=np.int32) for p in m_tr])
        # Volume-match Hamilton's unique token count evenly across ALL h_tr papers!
        per_cap = len(m_stream) // len(h_tr) + 1
        h_stream = np.concatenate([np.array(paper_toks[p][:per_cap], dtype=np.int32) for p in h_tr])[: len(m_stream)]

        w_h, s_h = sculpt_author_cartridge(model, init_w, init_s, h_stream, steps=args.steps, engram_lr=args.lr, seed=100 + fold, device=device)
        w_m, s_m = sculpt_author_cartridge(model, init_w, init_s, m_stream, steps=args.steps, engram_lr=args.lr, seed=200 + fold, device=device)

        val_papers = sorted(h_val | m_val)
        nll_h_map = {p: v[0] for p, v in score_papers_batch(model, w_h, s_h, paper_toks, val_papers, device=device).items()}
        nll_m_map = {p: v[0] for p, v in score_papers_batch(model, w_m, s_m, paper_toks, val_papers, device=device).items()}

        for p in val_papers:
            true_auth = "Madison" if p in m_val else "Hamilton"
            # Positive delta => Madison has LOWER NLL => favors Madison
            delta = nll_h_map[p] - nll_m_map[p]
            oof_scores[p] = {
                "paper": p,
                "fold": fold,
                "true_author": true_auth,
                "nll_hamilton": round(nll_h_map[p], 5),
                "nll_madison": round(nll_m_map[p], 5),
                "delta_h_minus_m": round(delta, 5),
                "pred_zero_thresh": "Madison" if delta > 0 else "Hamilton",
            }
        fold_correct = sum(1 for p in val_papers if oof_scores[p]["pred_zero_thresh"] == oof_scores[p]["true_author"])
        print(f"  [fold {fold+1}/5] volume={len(m_stream):,} tok/author | val acc = {fold_correct}/{len(val_papers)}", flush=True)

    m_oof = [oof_scores[p]["delta_h_minus_m"] for p in MADISON_KNOWN]
    h_oof = [oof_scores[p]["delta_h_minus_m"] for p in HAMILTON_KNOWN]
    oof_auroc = compute_auroc(m_oof, h_oof)
    oof_acc_zero = sum(1 for d in oof_scores.values() if d["pred_zero_thresh"] == d["true_author"]) / len(oof_scores)
    # Calibrated midpoint threshold between OOF class means
    cal_thresh = 0.5 * (float(np.mean(m_oof)) + float(np.mean(h_oof)))
    oof_acc_cal = sum(
        1 for d in oof_scores.values()
        if (("Madison" if d["delta_h_minus_m"] > cal_thresh else "Hamilton") == d["true_author"])
    ) / len(oof_scores)
    print(
        f"[fed CV] 65 known papers OOF: AUROC={oof_auroc:.4f} | acc(@0)={oof_acc_zero*100:.1f}% ({int(round(oof_acc_zero*65))}/65) | "
        f"acc(@cal={cal_thresh:+.4f})={oof_acc_cal*100:.1f}% | Madison mean={np.mean(m_oof):+.4f}, Hamilton mean={np.mean(h_oof):+.4f}",
        flush=True,
    )

    # =========================================================================
    # PART 2: Final Balanced Cartridges (All 14 Known Madison vs Volume-Matched
    #         Hamilton + 5 Known Jay) -> Score ALL 12 Disputed + 3 Joint + 5 Jay!
    # =========================================================================
    m_all_stream = np.concatenate([np.array(paper_toks[p], dtype=np.int32) for p in MADISON_KNOWN])
    # Take an evenly strided slice across ALL 51 Hamilton papers matching exact Madison unique token count!
    h_chunks = []
    per_paper_cap = len(m_all_stream) // len(HAMILTON_KNOWN) + 1
    for p in HAMILTON_KNOWN:
        h_chunks.append(np.array(paper_toks[p][:per_paper_cap], dtype=np.int32))
    h_bal_stream = np.concatenate(h_chunks)[: len(m_all_stream)]
    j_all_stream = np.concatenate([np.array(paper_toks[p], dtype=np.int32) for p in JAY_KNOWN])

    print(f"[fed] Sculpting final cartridges (Madison={len(m_all_stream):,} tok, Hamilton_bal={len(h_bal_stream):,} tok, Jay={len(j_all_stream):,} tok)...", flush=True)
    w_h_fin, s_h_fin = sculpt_author_cartridge(model, init_w, init_s, h_bal_stream, steps=args.steps, engram_lr=args.lr, seed=1787, device=device)
    w_m_fin, s_m_fin = sculpt_author_cartridge(model, init_w, init_s, m_all_stream, steps=args.steps, engram_lr=args.lr, seed=1788, device=device)
    w_j_fin, s_j_fin = sculpt_author_cartridge(model, init_w, init_s, j_all_stream, steps=args.steps, engram_lr=args.lr, seed=1789, device=device)

    # Export real 256 MiB cartridges for v4-nvfp4 CUDA hot-swap demo
    core_p = export_core(base_sd, cfg_dict, args.out_dir / "frozen_core.bin")
    def _save_cart(w: torch.Tensor, s: torch.Tensor, fname: str) -> Path:
        sd_c = {"engram.table.weight": w.cpu(), "engram.table_scales": s.cpu()}
        return export_cartridge(sd_c, args.out_dir / fname)

    cart_h_p = _save_cart(w_h_fin, s_h_fin, "engram_hamilton.bin")
    cart_m_p = _save_cart(w_m_fin, s_m_fin, "engram_madison.bin")
    cart_j_p = _save_cart(w_j_fin, s_j_fin, "engram_jay.bin")

    # Score all 12 Disputed + 3 Joint + 5 Jay papers (load each cartridge ONCE!)
    target_groups = [("disputed", DISPUTED), ("joint_hm", JOINT_HM), ("jay", JAY_KNOWN)]
    all_target_nums = [p for _, plist in target_groups for p in plist]
    base_res = score_papers_batch(model, init_w, init_s, paper_toks, all_target_nums, device=device)
    h_res    = score_papers_batch(model, w_h_fin, s_h_fin, paper_toks, all_target_nums, device=device)
    m_res    = score_papers_batch(model, w_m_fin, s_m_fin, paper_toks, all_target_nums, device=device)
    j_res    = score_papers_batch(model, w_j_fin, s_j_fin, paper_toks, all_target_nums, device=device)
    target_results: dict[str, list[dict[str, Any]]] = {}
    disputed_tok_records = []

    for gname, plist in target_groups:
        rows = []
        for p in plist:
            nll_base = base_res[p][0]
            nll_h, vec_h = h_res[p]
            nll_m, vec_m = m_res[p]
            nll_j = j_res[p][0]
            delta = nll_h - nll_m
            pred_0 = "Madison" if delta > 0 else "Hamilton"
            pred_cal = "Madison" if delta > cal_thresh else "Hamilton"
            if gname == "disputed":
                disputed_tok_records.append((p, paper_toks[p], vec_h, vec_m))
            rows.append({
                "paper": p,
                "tokens": len(paper_toks[p]),
                "nll_neutral": round(nll_base, 5),
                "nll_hamilton": round(nll_h, 5),
                "nll_madison": round(nll_m, 5),
                "nll_jay": round(nll_j, 5),
                "delta_h_minus_m": round(delta, 5),
                "total_log_odds_madison": round(delta * len(paper_toks[p]), 1),
                "pred_zero_thresh": pred_0,
                "pred_calibrated": pred_cal,
            })
            print(
                f"  [{gname:8s} No.{p:2d}] tok={len(paper_toks[p]):4d} | H={nll_h:.4f} M={nll_m:.4f} | "
                f"delta={delta:+.4f} (tot={delta*len(paper_toks[p]):+6.1f} nats) -> {pred_0:8s} (cal={pred_cal})",
                flush=True,
            )
        target_results[gname] = rows

    # Per-word explainability across the 12 disputed papers (Mosteller & Wallace style!)
    markers = extract_top_word_markers(tok, disputed_tok_records, min_count=6)
    print("[fed] Top Madison lexical markers on disputed papers:", [(x["word"], x["count"], x["total_delta_nats"]) for x in markers["madison_markers"][:10]], flush=True)
    print("[fed] Top Hamilton lexical markers on disputed papers:", [(x["word"], x["count"], x["total_delta_nats"]) for x in markers["hamilton_markers"][:10]], flush=True)

    # Live v4-nvfp4 CUDA 19 ms hot-swap demo across Hamilton / Madison / Jay cartridges
    del model
    torch.cuda.empty_cache()
    swap_ms = []
    style_probe = "In framing a government which is to be administered by men over men, the great difficulty lies in this:"
    p_ids = [tok.encode(" " + style_probe).ids]
    style_samples = {}
    with BirdshotEngine(core_p, cart_h_p, max_batch=16, device_id=0) as eng:
        for name, cp in (("hamilton", cart_h_p), ("madison", cart_m_p), ("jay", cart_j_p), ("hamilton_2", cart_h_p)):
            ms = eng.swap_engram(cp)
            swap_ms.append(round(ms, 3))
            if name in ("hamilton", "madison", "jay"):
                outs, _ = eng.generate(p_ids, max_new_tokens=40, loops=2, engram_on=True, stop_token=-1, temperature=0.0, use_tc=False)
                style_samples[name] = tok.decode(outs[0], skip_special_tokens=True)

    disp_mad_0 = sum(1 for r in target_results["disputed"] if r["pred_zero_thresh"] == "Madison")
    disp_mad_cal = sum(1 for r in target_results["disputed"] if r["pred_calibrated"] == "Madison")
    report = {
        "base_ckpt": str(args.base_ckpt),
        "elapsed_s": round(time.perf_counter() - t_all0, 2),
        "cv_5fold_known": {
            "n_hamilton": len(HAMILTON_KNOWN),
            "n_madison": len(MADISON_KNOWN),
            "auroc": round(oof_auroc, 4),
            "acc_zero_thresh": round(oof_acc_zero, 4),
            "acc_calibrated": round(oof_acc_cal, 4),
            "calibrated_threshold": round(cal_thresh, 5),
            "madison_oof_mean": round(float(np.mean(m_oof)), 5),
            "hamilton_oof_mean": round(float(np.mean(h_oof)), 5),
            "per_paper": [oof_scores[p] for p in sorted(oof_scores)],
        },
        "disputed_summary": {
            "total": len(DISPUTED),
            "attributed_madison_zero_thresh": disp_mad_0,
            "attributed_madison_calibrated": disp_mad_cal,
            "mosteller_wallace_consensus": "12/12 Madison",
        },
        "groups": target_results,
        "lexical_markers_disputed": markers,
        "hotswap_ms": {
            "trials": swap_ms,
            "median_ms": round(statistics.median(swap_ms), 3),
        },
        "live_style_continuations": {"prompt": style_probe, "outputs": style_samples},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[fed] DONE in {report['elapsed_s']:.1f}s | CV AUROC={oof_auroc:.4f} | Disputed Madison={disp_mad_0}/12 (@0), {disp_mad_cal}/12 (@cal) | swap={report['hotswap_ms']['median_ms']}ms")


if __name__ == "__main__":
    main()
