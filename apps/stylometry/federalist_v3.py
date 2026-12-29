"""Federalist Papers Authorship Attribution v3 — Deterministic Proximal MAP-SGD Engram Stylometry.

Upgrades v2 (random 15-step SparseAdam, 0.7549 5-fold CV AUROC, 8/12 disputed Madison) with:
  1. Zero-dropout deterministic full-corpus gradient accumulation (exact mean-NLL gradient over
     100% of every training paper — no paper truncation, no random window subsampling, no
     engram_dropout=0.10 noise).
  2. Sparse-coalesced Proximal MAP-SGD toward the neutral Stage-1B Engram table:
       W_{t+1}[idx] = W_0[idx] + (1 - shrink) * (W_t[idx] - W_0[idx]) - step_lr * g_eff[idx]
     Unlike SparseAdam (which normalizes 1-occurrence rare nouns to the exact same +-lr step as
     200-occurrence function words), linear MAP-SGD naturally weights every Engram n-gram slot
     in proportion to its author corpus frequency — letting syntactic/function-word habits
     dominate over rare topical words — and updates only active sparse rows (~10x faster!).
  3. Direct 5-fold CV comparison (strictly on the 65 known papers, same seed=1787 split as v2)
     across full-corpus vs volume-matched MAP-SGD, plus strict Leave-One-Out CV (all 65 known
     papers + all 5 Jay papers strictly out-of-fold!).
  4. Pure Function-Word-Only ablation (Mosteller & Wallace style): evaluates BOTH All-Token LLR
     and closed-class Function-Word-Only LLR (~160 prepositions, conjunctions, auxiliaries,
     pronouns, determiners — zero topic nouns) plus an explicit audit of classic M&W markers
     ('upon', 'while', 'whilst', 'there', 'enough', 'on', 'by', 'consequently', etc.).
  5. Locked evaluation on the 12 classic disputed papers (49–58, 62–63) and 3 joint papers
     (18–20) — NEVER touched during CV or hyperparameter selection.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import re
import statistics
import struct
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

from apps.stylometry.federalist_experiment import (  # noqa: E402
    DISPUTED,
    HAMILTON_KNOWN,
    JAY_KNOWN,
    JOINT_HM,
    MADISON_KNOWN,
    compute_auroc,
    extract_top_word_markers,
    parse_federalist_clean,
)
from csrc.engine import BirdshotEngine  # noqa: E402
from csrc.export_birdshot import CARTRIDGE_MAGIC, FORMAT_VERSION, export_cartridge, export_core  # noqa: E402
from evals.eval_checkpoint import load_checkpoint_model  # noqa: E402
from src.model import ENGRAM_TABLES_BY_MB  # noqa: E402
from src.tokenizer import PAD_ID, load_tokenizer  # noqa: E402

# Closed-class English function words (Mosteller & Wallace style — zero topic/institutional nouns)
FUNCTION_WORDS: frozenset[str] = frozenset({
    # Articles & determiners
    "the", "a", "an", "this", "that", "these", "those", "such", "same", "other", "another",
    "each", "every", "either", "neither", "both", "all", "any", "some", "no", "none",
    "many", "much", "more", "most", "few", "little", "less", "least", "several", "enough",
    # Prepositions
    "of", "to", "in", "for", "on", "upon", "by", "with", "without", "within", "from", "at",
    "as", "into", "unto", "onto", "about", "above", "below", "under", "over", "between",
    "among", "amongst", "against", "toward", "towards", "through", "throughout", "during",
    "before", "after", "since", "until", "till", "beyond", "beside", "besides", "near",
    "off", "out", "up", "down", "across", "along", "around", "behind", "beneath", "except",
    # Conjunctions & discourse adverbs
    "and", "or", "nor", "but", "yet", "so", "if", "unless", "though", "although", "while",
    "whilst", "whereas", "because", "whether", "than", "then", "therefore", "thus", "hence",
    "however", "nevertheless", "notwithstanding", "consequently", "accordingly", "moreover",
    "furthermore", "also", "too", "even", "only", "still", "always", "never", "ever", "often",
    "seldom", "already", "again", "very", "quite", "rather", "almost", "perhaps", "indeed",
    "not", "now", "here", "there", "where", "when", "how", "why", "far", "well",
    # Pronouns
    "i", "me", "my", "mine", "we", "us", "our", "ours", "you", "your", "yours",
    "he", "him", "his", "she", "her", "hers", "it", "its", "they", "them", "their", "theirs",
    "who", "whom", "whose", "which", "what", "whoever", "whatever", "whichever",
    "himself", "herself", "itself", "themselves", "ourselves", "one", "ones",
    # Auxiliary & modal verbs
    "be", "is", "are", "was", "were", "been", "being",
    "have", "has", "had", "having",
    "do", "does", "did", "done",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must", "ought",
})

# Classic Mosteller & Wallace (1964) signature words to audit explicitly
MW_CLASSIC_MARKERS: tuple[str, ...] = (
    "upon", "on", "while", "whilst", "there", "enough", "by", "to", "of", "in",
    "which", "and", "also", "consequently", "particularly", "probability",
    "kind", "matter", "work", "innovation", "direction", "language", "vigor",
    "vigour", "although", "though", "always", "however", "within", "without",
    "from", "with", "as", "more", "this", "its", "are", "is",
)

# Sparse cartridge representation: (active_row_indices[K], active_row_values[K, D])
SparsePatch = tuple[torch.Tensor, torch.Tensor]


def build_paper_chunks(
    paper_toks: dict[int, list[int]],
    paper_nums: list[int],
    ctx_len: int = 512,
    stride: int = 256,
    max_tokens: int | None = None,
) -> list[tuple[list[int], int]]:
    """Deterministic sliding chunks covering 100% of every paper (zero truncation/randomness)."""
    chunks: list[tuple[list[int], int]] = []
    if max_tokens is not None:
        total_avail = sum(len(paper_toks[p]) for p in paper_nums)
        frac = min(1.0, max_tokens / max(total_avail, 1))
    else:
        frac = 1.0

    for p in paper_nums:
        ids = paper_toks[p]
        n = len(ids)
        paper_chunks: list[tuple[list[int], int]] = []
        pos = 0
        while pos < n - 1:
            end = min(pos + ctx_len + 1, n)
            valid_start = 0 if pos == 0 else (ctx_len - stride)
            paper_chunks.append((ids[pos:end], valid_start))
            if end == n:
                break
            pos += stride
        if frac < 1.0 and len(paper_chunks) > 1:
            keep = max(1, int(round(len(paper_chunks) * frac)))
            idxs = np.linspace(0, len(paper_chunks) - 1, num=keep, dtype=int)
            paper_chunks = [paper_chunks[i] for i in idxs]
        chunks.extend(paper_chunks)
    return chunks


def make_batches(
    chunks: list[tuple[list[int], int]],
    batch_size: int = 32,
) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    """Pack deterministic chunks into padded (bx, by, n_valid_tokens) batches."""
    batches = []
    for i in range(0, len(chunks), batch_size):
        sub = chunks[i : i + batch_size]
        max_len = max(len(c[0]) - 1 for c in sub)
        bx = torch.full((len(sub), max_len), PAD_ID, dtype=torch.long)
        by = torch.full((len(sub), max_len), PAD_ID, dtype=torch.long)
        n_valid = 0
        for row, (seq, valid_start) in enumerate(sub):
            L = len(seq) - 1
            bx[row, :L] = torch.tensor(seq[:-1], dtype=torch.long)
            by[row, valid_start:L] = torch.tensor(seq[1 + valid_start : L + 1], dtype=torch.long)
            n_valid += L - valid_start
        batches.append((bx, by, n_valid))
    return batches


def compute_exact_sparse_grad(
    model,
    batches: list[tuple[torch.Tensor, torch.Tensor, int]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Accumulate exact per-token mean-NLL sparse gradient (model.eval() = zero dropout).

    Returns (active_idx[K], grad_vals[K, D], mean_nll).
    """
    model.eval()  # Disables engram_dropout=0.10 so every n-gram slot gets exact deterministic signal!
    w = model.engram.table.weight
    w.grad = None
    total_toks = sum(nv for _, _, nv in batches)
    total_loss_sum = 0.0
    for bx, by, nv in batches:
        bx_g = bx.to(device, non_blocking=True)
        by_g = by.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model(bx_g, loops=2)
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                by_g.reshape(-1),
                ignore_index=PAD_ID,
                reduction="sum",
            )
        total_loss_sum += float(loss_sum.item())
        (loss_sum / total_toks).backward()
    g = w.grad.coalesce()
    idx = g.indices()[0].detach().clone()
    val = g.values().detach().clone()
    w.grad = None
    return idx, val, total_loss_sum / max(total_toks, 1)


def sculpt_map_sgd(
    model,
    init_w: torch.Tensor,
    batches: list[tuple[torch.Tensor, torch.Tensor, int]],
    epochs: int = 4,
    lr: float = 500.0,
    shrink: float = 0.05,
    row_rms_power: float = 0.0,
    device: torch.device = torch.device("cuda:0"),
) -> tuple[SparsePatch, dict[str, float]]:
    """Fast sparse-coalesced Proximal MAP-SGD sculpting of the 256 MiB Engram table.

    Updates ONLY the active rows touched by the author's corpus (~536K rows vs 4.19M total),
    restores the base table in-place when finished, and returns a lightweight SparsePatch
    (active_idx, active_vals) — bit-for-bit identical to dense full-table sculpting and ~10x faster.
    """
    w = model.engram.table.weight
    touched_idx: torch.Tensor | None = None
    loss_first = 0.0
    loss_last = 0.0
    grad_norm_0 = 0.0

    for ep in range(epochs):
        idx, val, mean_nll = compute_exact_sparse_grad(model, batches, device)
        if ep == 0:
            loss_first = mean_nll
            grad_norm_0 = float(val.norm().item())
            touched_idx = idx
        loss_last = mean_nll

        with torch.no_grad():
            step_lr = lr * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1)))
            if row_rms_power > 0.0:
                row_norm = val.norm(dim=-1, keepdim=True)
                scale = (row_norm + 1e-7).pow(-row_rms_power)
                scale = scale / scale.median().clamp(min=1e-12)
                g_eff = val * scale
            else:
                g_eff = val

            cur_rows = w.index_select(0, idx)
            base_rows = init_w.index_select(0, idx)
            # Unconditionally stable proximal L2 pull toward neutral Stage-1B table
            new_rows = base_rows + (1.0 - shrink) * (cur_rows - base_rows) - step_lr * g_eff
            new_rows.clamp_(-1.0, 1.0)
            w.index_copy_(0, idx, new_rows)

    assert touched_idx is not None
    with torch.no_grad():
        final_rows = w.index_select(0, touched_idx).detach().clone()
        base_rows = init_w.index_select(0, touched_idx)
        delta_norm = float((final_rows - base_rows).norm().item())
        # Restore neutral table immediately in <0.5 ms!
        w.index_copy_(0, touched_idx, base_rows)

    return (touched_idx, final_rows), {
        "train_nll_start": round(loss_first, 5),
        "train_nll_end": round(loss_last, 5),
        "grad_norm_0": round(grad_norm_0, 5),
        "delta_w_norm": round(delta_norm, 4),
        "active_rows": int(touched_idx.numel()),
    }


def build_function_word_mask(tok, token_ids: list[int]) -> np.ndarray:
    """Boolean mask of length len(token_ids): True for every token belonging to a closed-class function word."""
    n = len(token_ids)
    mask = np.zeros(n, dtype=bool)
    cur_indices: list[int] = []
    cur_word = ""
    for i in range(1, n):
        piece = tok.decode([token_ids[i]], skip_special_tokens=True)
        if piece.startswith(" "):
            w = re.sub(r"[^a-z]", "", cur_word.lower())
            if w in FUNCTION_WORDS:
                for idx in cur_indices:
                    mask[idx] = True
            cur_word = piece.strip()
            cur_indices = [i]
        else:
            cur_word += piece
            cur_indices.append(i)
    w = re.sub(r"[^a-z]", "", cur_word.lower())
    if w in FUNCTION_WORDS:
        for idx in cur_indices:
            mask[idx] = True
    return mask


@torch.no_grad()
def score_papers_fast(
    model,
    init_w: torch.Tensor,
    patch: SparsePatch | None,
    paper_toks: dict[int, list[int]],
    paper_nums: list[int],
    ctx_len: int = 512,
    stride: int = 256,
    batch_size: int = 32,
    device: torch.device = torch.device("cuda:0"),
) -> dict[int, tuple[float, np.ndarray]]:
    """Batched GPU scoring after applying a lightweight SparsePatch (<0.5 ms) and restoring cleanly."""
    w = model.engram.table.weight
    if patch is not None:
        p_idx, p_vals = patch
        w.index_copy_(0, p_idx, p_vals)
    model.eval()

    jobs: list[tuple[int, int, int, list[int]]] = []
    nll_arrays: dict[int, np.ndarray] = {}
    for p in paper_nums:
        ids = paper_toks[p]
        n = len(ids)
        nll_arrays[p] = np.full(n, np.nan, dtype=np.float32)
        pos = 0
        while pos < n - 1:
            end = min(pos + ctx_len + 1, n)
            valid_start = 0 if pos == 0 else (ctx_len - stride)
            jobs.append((p, pos, valid_start, ids[pos:end]))
            if end == n:
                break
            pos += stride

    for i in range(0, len(jobs), batch_size):
        sub = jobs[i : i + batch_size]
        max_len = max(len(j[3]) - 1 for j in sub)
        bx = torch.full((len(sub), max_len), PAD_ID, dtype=torch.long, device=device)
        by = torch.full((len(sub), max_len), PAD_ID, dtype=torch.long, device=device)
        lens = []
        for row, (_, _, _, seq) in enumerate(sub):
            L = len(seq) - 1
            lens.append(L)
            bx[row, :L] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
            by[row, :L] = torch.tensor(seq[1:], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model(bx, loops=2)
            nll = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                by.reshape(-1),
                reduction="none",
            ).view(len(sub), max_len).cpu().numpy()
        for row, (p, pos, valid_start, _) in enumerate(sub):
            L = lens[row]
            nll_arrays[p][pos + 1 + valid_start : pos + 1 + L] = nll[row, valid_start:L]

    if patch is not None:
        p_idx, _ = patch
        w.index_copy_(0, p_idx, init_w.index_select(0, p_idx))

    out: dict[int, tuple[float, np.ndarray]] = {}
    for p in paper_nums:
        arr = nll_arrays[p]
        valid = arr[~np.isnan(arr)]
        out[p] = (float(valid.mean()), arr)
    return out


def compute_fw_delta(vec_h: np.ndarray, vec_m: np.ndarray, fw_mask: np.ndarray) -> float:
    valid = fw_mask & (~np.isnan(vec_h)) & (~np.isnan(vec_m))
    if not np.any(valid):
        return 0.0
    return float(np.mean(vec_h[valid] - vec_m[valid]))


def evaluate_cv_5fold(
    model,
    init_w: torch.Tensor,
    paper_toks: dict[int, list[int]],
    fw_masks: dict[int, np.ndarray],
    h_perm: list[int],
    m_perm: list[int],
    base_nlls: dict[int, float],
    epochs: int,
    lr: float,
    shrink: float,
    row_rms_power: float,
    volume_matched: bool,
    device: torch.device,
) -> dict[str, Any]:
    """Strict 5-fold stratified CV on all 65 known papers (exact same split as v2!)."""
    oof: dict[int, dict[str, Any]] = {}
    h_gains, m_gains = [], []

    for fold in range(5):
        h_val = set(h_perm[fold::5])
        m_val = set(m_perm[fold::5])
        h_tr = [p for p in h_perm if p not in h_val]
        m_tr = [p for p in m_perm if p not in m_val]

        m_tok_count = sum(len(paper_toks[p]) for p in m_tr)
        h_cap = m_tok_count if volume_matched else None

        m_batches = make_batches(build_paper_chunks(paper_toks, m_tr))
        h_batches = make_batches(build_paper_chunks(paper_toks, h_tr, max_tokens=h_cap))

        patch_h, _ = sculpt_map_sgd(
            model, init_w, h_batches,
            epochs=epochs, lr=lr, shrink=shrink, row_rms_power=row_rms_power, device=device,
        )
        patch_m, _ = sculpt_map_sgd(
            model, init_w, m_batches,
            epochs=epochs, lr=lr, shrink=shrink, row_rms_power=row_rms_power, device=device,
        )

        val_papers = sorted(h_val | m_val)
        res_h = score_papers_fast(model, init_w, patch_h, paper_toks, val_papers, device=device)
        res_m = score_papers_fast(model, init_w, patch_m, paper_toks, val_papers, device=device)

        for p in val_papers:
            true_auth = "Madison" if p in m_val else "Hamilton"
            nll_h, vec_h = res_h[p]
            nll_m, vec_m = res_m[p]
            delta_all = nll_h - nll_m
            delta_fw = compute_fw_delta(vec_h, vec_m, fw_masks[p])
            if true_auth == "Hamilton":
                h_gains.append(base_nlls[p] - nll_h)
            else:
                m_gains.append(base_nlls[p] - nll_m)
            oof[p] = {
                "paper": p,
                "fold": fold,
                "true_author": true_auth,
                "nll_neutral": round(base_nlls[p], 5),
                "nll_hamilton": round(nll_h, 5),
                "nll_madison": round(nll_m, 5),
                "delta_all": round(delta_all, 5),
                "delta_fw": round(delta_fw, 5),
                "pred_zero_all": "Madison" if delta_all > 0 else "Hamilton",
                "pred_zero_fw": "Madison" if delta_fw > 0 else "Hamilton",
            }

    m_all = [oof[p]["delta_all"] for p in MADISON_KNOWN]
    h_all = [oof[p]["delta_all"] for p in HAMILTON_KNOWN]
    m_fw = [oof[p]["delta_fw"] for p in MADISON_KNOWN]
    h_fw = [oof[p]["delta_fw"] for p in HAMILTON_KNOWN]

    auroc_all = compute_auroc(m_all, h_all)
    auroc_fw = compute_auroc(m_fw, h_fw)
    acc_zero_all = sum(1 for d in oof.values() if d["pred_zero_all"] == d["true_author"]) / len(oof)
    acc_zero_fw = sum(1 for d in oof.values() if d["pred_zero_fw"] == d["true_author"]) / len(oof)

    nested_correct_all = 0
    nested_correct_fw = 0
    for fold in range(5):
        tr_m_all = [d["delta_all"] for d in oof.values() if d["fold"] != fold and d["true_author"] == "Madison"]
        tr_h_all = [d["delta_all"] for d in oof.values() if d["fold"] != fold and d["true_author"] == "Hamilton"]
        th_all = 0.5 * (float(np.mean(tr_m_all)) + float(np.mean(tr_h_all)))

        tr_m_fw = [d["delta_fw"] for d in oof.values() if d["fold"] != fold and d["true_author"] == "Madison"]
        tr_h_fw = [d["delta_fw"] for d in oof.values() if d["fold"] != fold and d["true_author"] == "Hamilton"]
        th_fw = 0.5 * (float(np.mean(tr_m_fw)) + float(np.mean(tr_h_fw)))

        for d in oof.values():
            if d["fold"] != fold:
                continue
            if ("Madison" if d["delta_all"] > th_all else "Hamilton") == d["true_author"]:
                nested_correct_all += 1
            if ("Madison" if d["delta_fw"] > th_fw else "Hamilton") == d["true_author"]:
                nested_correct_fw += 1

    cal_th_all = 0.5 * (float(np.mean(m_all)) + float(np.mean(h_all)))
    cal_th_fw = 0.5 * (float(np.mean(m_fw)) + float(np.mean(h_fw)))
    return {
        "config": {
            "epochs": epochs,
            "lr": lr,
            "shrink": shrink,
            "row_rms_power": row_rms_power,
            "volume_matched": volume_matched,
        },
        "auroc_all": round(auroc_all, 4),
        "auroc_fw": round(auroc_fw, 4),
        "acc_zero_all": round(acc_zero_all, 4),
        "acc_nested_cal_all": round(nested_correct_all / len(oof), 4),
        "acc_zero_fw": round(acc_zero_fw, 4),
        "acc_nested_cal_fw": round(nested_correct_fw / len(oof), 4),
        "cal_thresh_all": round(cal_th_all, 5),
        "cal_thresh_fw": round(cal_th_fw, 5),
        "madison_oof_mean_all": round(float(np.mean(m_all)), 5),
        "hamilton_oof_mean_all": round(float(np.mean(h_all)), 5),
        "madison_oof_mean_fw": round(float(np.mean(m_fw)), 5),
        "hamilton_oof_mean_fw": round(float(np.mean(h_fw)), 5),
        "mean_heldout_nll_gain_h": round(float(np.mean(h_gains)), 5),
        "mean_heldout_nll_gain_m": round(float(np.mean(m_gains)), 5),
        "per_paper": [oof[p] for p in sorted(oof)],
    }


def audit_mw_markers(
    tok,
    paper_ids_list: list[tuple[int, list[int], np.ndarray, np.ndarray]],
) -> list[dict[str, Any]]:
    """Audit Birdshot's token-level log-odds on Mosteller & Wallace's classic signature words."""
    word_deltas: dict[str, list[float]] = defaultdict(list)
    for _, ids, nll_h, nll_m in paper_ids_list:
        cur_word = ""
        cur_d = 0.0
        for i in range(1, len(ids)):
            if np.isnan(nll_h[i]) or np.isnan(nll_m[i]):
                continue
            piece = tok.decode([ids[i]], skip_special_tokens=True)
            d = float(nll_h[i] - nll_m[i])
            if piece.startswith(" "):
                w = re.sub(r"[^a-z]", "", cur_word.lower())
                if w:
                    word_deltas[w].append(cur_d)
                cur_word = piece.strip()
                cur_d = d
            else:
                cur_word += piece
                cur_d += d
        w = re.sub(r"[^a-z]", "", cur_word.lower())
        if w:
            word_deltas[w].append(cur_d)

    seen = set()
    rows = []
    for w in MW_CLASSIC_MARKERS:
        if w in seen or w not in word_deltas:
            continue
        seen.add(w)
        ds = word_deltas[w]
        rows.append({
            "word": w,
            "count": len(ds),
            "mean_delta_nats": round(float(np.mean(ds)), 4),
            "total_delta_nats": round(float(np.sum(ds)), 2),
            "favors": "Madison" if sum(ds) > 0 else "Hamilton",
        })
    return sorted(rows, key=lambda r: r["total_delta_nats"], reverse=True)


def patch_to_dense(init_w: torch.Tensor, patch: SparsePatch) -> torch.Tensor:
    out = init_w.detach().clone()
    out.index_copy_(0, patch[0], patch[1])
    return out


def main():
    parser = argparse.ArgumentParser(description="Federalist Papers v3 — Sparse Proximal MAP-SGD Stylometry")
    parser.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/stage1b_nvfp4/best.pt"))
    parser.add_argument("--engram-cartridge", type=Path, default=None, help="Optional external INT8 Engram cartridge (.bin) to swap onto base-ckpt")
    parser.add_argument("--engram-mb", type=int, default=256, choices=[64, 256, 1024])
    parser.add_argument("--gutenberg", type=Path, default=Path("data/federalist/pg1404.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("var/federalist_v3"))
    parser.add_argument("--out-json", type=Path, default=Path("var/evals/app3b_federalist_v3.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    papers = parse_federalist_clean(args.gutenberg)
    paper_toks = {num: tok.encode(" " + txt).ids for num, txt in papers.items()}
    fw_masks = {num: build_function_word_mask(tok, ids) for num, ids in paper_toks.items()}

    fw_frac = np.mean([fw_masks[p].mean() for p in DISPUTED])
    print(f"[fed-v3] Parsed all 85 papers cleanly | Function-word token fraction on disputed = {fw_frac*100:.1f}%", flush=True)

    # Load frozen NVFP4 model with sparse=True Engram table (~10x faster gradient & update!)
    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    base_sd = {k.replace("._orig_mod.", "."): v for k, v in ckpt["model"].items()}
    model, _ = load_checkpoint_model(args.base_ckpt, device)
    assert model.engram is not None

    if args.engram_cartridge is not None:
        tables = ENGRAM_TABLES_BY_MB[args.engram_mb]
        model.cfg.engram_tables = tables
        offsets, cur = [], 0
        for _, _, n_rows in tables:
            offsets.append(cur)
            cur += n_rows
        model.engram.total_rows = cur
        model.engram.table_offsets = torch.tensor(offsets, dtype=torch.long, device=device)
        with open(args.engram_cartridge, "rb") as f:
            assert f.read(8) == CARTRIDGE_MAGIC
            assert struct.unpack("<I", f.read(4))[0] == FORMAT_VERSION
            eff_scales = struct.unpack("<12f", f.read(48))
            raw_i8 = np.fromfile(f, dtype=np.int8)
        assert raw_i8.size == cur * 64
        init_w = torch.from_numpy(raw_i8.reshape(cur, 64).astype(np.float32) / 127.0).to(device)
        init_s = torch.tensor([s * 127.0 * math.sqrt(6.0) for s in eff_scales], dtype=torch.float32, device=device)
        model.engram.table = torch.nn.Embedding(cur, 64, sparse=True, device=device)
        with torch.no_grad():
            model.engram.table.weight.copy_(init_w)
            model.engram.table_scales.copy_(init_s)
        print(f"[fed-v3] Loaded external {args.engram_mb} MiB cartridge: {args.engram_cartridge} ({cur:,} rows)", flush=True)
    else:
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

    all_nums = sorted(papers.keys())
    base_scores = score_papers_fast(model, init_w, None, paper_toks, all_nums, device=device)
    base_nlls = {p: base_scores[p][0] for p in all_nums}

    # Exact same 5-fold stratified split as v2 (seed=1787) for direct apples-to-apples comparison!
    rng_cv = np.random.default_rng(1787)
    h_perm = list(HAMILTON_KNOWN)
    m_perm = list(MADISON_KNOWN)
    rng_cv.shuffle(h_perm)
    rng_cv.shuffle(m_perm)

    # =========================================================================
    # PART 1: Principled 5-Fold CV Curve STRICTLY on the 65 Known Papers
    #         (12 disputed papers NEVER touched!)
    # =========================================================================
    candidates = [
        # (name, epochs, lr, shrink, row_rms_power, volume_matched)
        ("full_lin_ep4_lr200",      4,  200.0, 0.05, 0.0, False),
        ("full_lin_ep4_lr500",      4,  500.0, 0.05, 0.0, False),
        ("full_lin_ep4_lr1000",     4, 1000.0, 0.05, 0.0, False),
        ("full_lin_ep6_lr1500",     6, 1500.0, 0.05, 0.0, False),
        ("full_lin_ep6_lr3000",     6, 3000.0, 0.08, 0.0, False),
        ("full_lin_ep6_lr6000",     6, 6000.0, 0.10, 0.0, False),
        ("full_sqrt_ep4_lr500",     4,  500.0, 0.05, 0.5, False),
        ("full_sqrt_ep6_lr1500",    6, 1500.0, 0.08, 0.5, False),
        ("volmatch_lin_ep4_lr500",  4,  500.0, 0.05, 0.0, True),
        ("volmatch_lin_ep6_lr1500", 6, 1500.0, 0.05, 0.0, True),
        ("volmatch_lin_ep6_lr3000", 6, 3000.0, 0.08, 0.0, True),
    ]

    sweep_results = []
    best_res = None
    best_name = ""
    print("[fed-v3] Running strict 5-fold CV comparison on 65 known papers (sparse-coalesced MAP-SGD)...", flush=True)
    for cname, ep, lr, shrink, rpow, vm in candidates:
        tc0 = time.perf_counter()
        res = evaluate_cv_5fold(
            model, init_w, paper_toks, fw_masks, h_perm, m_perm, base_nlls,
            epochs=ep, lr=lr, shrink=shrink, row_rms_power=rpow, volume_matched=vm, device=device,
        )
        dt = time.perf_counter() - tc0
        summary = {
            "name": cname,
            "elapsed_s": round(dt, 2),
            **{k: v for k, v in res.items() if k != "per_paper"},
        }
        sweep_results.append(summary)
        print(
            f"  [{cname:24s}] {dt:4.1f}s | AUROC all={res['auroc_all']:.4f} fw={res['auroc_fw']:.4f} | "
            f"acc(@0)={res['acc_zero_all']*100:5.1f}% nested_cal={res['acc_nested_cal_all']*100:5.1f}% | "
            f"NLL gain H={res['mean_heldout_nll_gain_h']:+.4f} M={res['mean_heldout_nll_gain_m']:+.4f}",
            flush=True,
        )
        if best_res is None or (res["auroc_all"], res["acc_nested_cal_all"], res["auroc_fw"]) > (
            best_res["auroc_all"], best_res["acc_nested_cal_all"], best_res["auroc_fw"],
        ):
            best_res = res
            best_name = cname

    assert best_res is not None
    wcfg = best_res["config"]
    print(f"[fed-v3] Selected winner strictly from 65-paper 5-fold CV: {best_name} (AUROC_all={best_res['auroc_all']:.4f}, AUROC_fw={best_res['auroc_fw']:.4f})", flush=True)

    # =========================================================================
    # PART 2: Strict Leave-One-Out CV on ALL 65 Known Papers (+ 5 Jay Papers!)
    # =========================================================================
    print("[fed-v3] Running strict 65-paper Leave-One-Out CV (+ 5-paper Jay OOF 3-way) on winning config...", flush=True)
    m_full_batches = make_batches(build_paper_chunks(paper_toks, MADISON_KNOWN))
    m_full_toks = sum(len(paper_toks[p]) for p in MADISON_KNOWN)
    h_cap_full = m_full_toks if wcfg["volume_matched"] else None
    h_full_batches = make_batches(build_paper_chunks(paper_toks, HAMILTON_KNOWN, max_tokens=h_cap_full))
    j_full_batches = make_batches(build_paper_chunks(paper_toks, JAY_KNOWN))

    patch_h_all, diag_h = sculpt_map_sgd(
        model, init_w, h_full_batches,
        epochs=wcfg["epochs"], lr=wcfg["lr"], shrink=wcfg["shrink"],
        row_rms_power=wcfg["row_rms_power"], device=device,
    )
    patch_m_all, diag_m = sculpt_map_sgd(
        model, init_w, m_full_batches,
        epochs=wcfg["epochs"], lr=wcfg["lr"], shrink=wcfg["shrink"],
        row_rms_power=wcfg["row_rms_power"], device=device,
    )
    patch_j_all, diag_j = sculpt_map_sgd(
        model, init_w, j_full_batches,
        epochs=wcfg["epochs"], lr=wcfg["lr"], shrink=wcfg["shrink"],
        row_rms_power=wcfg["row_rms_power"], device=device,
    )

    h_scored_by_m = score_papers_fast(model, init_w, patch_m_all, paper_toks, HAMILTON_KNOWN, device=device)
    m_scored_by_h = score_papers_fast(model, init_w, patch_h_all, paper_toks, MADISON_KNOWN, device=device)
    j_scored_by_h = score_papers_fast(model, init_w, patch_h_all, paper_toks, JAY_KNOWN, device=device)
    j_scored_by_m = score_papers_fast(model, init_w, patch_m_all, paper_toks, JAY_KNOWN, device=device)

    loo_rows: dict[int, dict[str, Any]] = {}
    for p in MADISON_KNOWN:
        tr_m = [q for q in MADISON_KNOWN if q != p]
        patch_m_loo, _ = sculpt_map_sgd(
            model, init_w, make_batches(build_paper_chunks(paper_toks, tr_m)),
            epochs=wcfg["epochs"], lr=wcfg["lr"], shrink=wcfg["shrink"],
            row_rms_power=wcfg["row_rms_power"], device=device,
        )
        nll_m, vec_m = score_papers_fast(model, init_w, patch_m_loo, paper_toks, [p], device=device)[p]
        nll_h, vec_h = m_scored_by_h[p]
        d_all = nll_h - nll_m
        d_fw = compute_fw_delta(vec_h, vec_m, fw_masks[p])
        loo_rows[p] = {
            "paper": p, "true_author": "Madison",
            "nll_neutral": round(base_nlls[p], 5), "nll_hamilton": round(nll_h, 5), "nll_madison": round(nll_m, 5),
            "delta_all": round(d_all, 5), "delta_fw": round(d_fw, 5),
        }

    for p in HAMILTON_KNOWN:
        tr_h = [q for q in HAMILTON_KNOWN if q != p]
        patch_h_loo, _ = sculpt_map_sgd(
            model, init_w, make_batches(build_paper_chunks(paper_toks, tr_h, max_tokens=h_cap_full)),
            epochs=wcfg["epochs"], lr=wcfg["lr"], shrink=wcfg["shrink"],
            row_rms_power=wcfg["row_rms_power"], device=device,
        )
        nll_h, vec_h = score_papers_fast(model, init_w, patch_h_loo, paper_toks, [p], device=device)[p]
        nll_m, vec_m = h_scored_by_m[p]
        d_all = nll_h - nll_m
        d_fw = compute_fw_delta(vec_h, vec_m, fw_masks[p])
        loo_rows[p] = {
            "paper": p, "true_author": "Hamilton",
            "nll_neutral": round(base_nlls[p], 5), "nll_hamilton": round(nll_h, 5), "nll_madison": round(nll_m, 5),
            "delta_all": round(d_all, 5), "delta_fw": round(d_fw, 5),
        }

    loo_m_all = [loo_rows[p]["delta_all"] for p in MADISON_KNOWN]
    loo_h_all = [loo_rows[p]["delta_all"] for p in HAMILTON_KNOWN]
    loo_m_fw = [loo_rows[p]["delta_fw"] for p in MADISON_KNOWN]
    loo_h_fw = [loo_rows[p]["delta_fw"] for p in HAMILTON_KNOWN]
    loo_auroc_all = compute_auroc(loo_m_all, loo_h_all)
    loo_auroc_fw = compute_auroc(loo_m_fw, loo_h_fw)
    loo_cal_all = 0.5 * (float(np.mean(loo_m_all)) + float(np.mean(loo_h_all)))
    loo_cal_fw = 0.5 * (float(np.mean(loo_m_fw)) + float(np.mean(loo_h_fw)))

    loo_acc_zero_all = sum(1 for d in loo_rows.values() if ("Madison" if d["delta_all"] > 0 else "Hamilton") == d["true_author"]) / len(loo_rows)
    loo_acc_zero_fw = sum(1 for d in loo_rows.values() if ("Madison" if d["delta_fw"] > 0 else "Hamilton") == d["true_author"]) / len(loo_rows)
    loo_nested_all = 0
    loo_nested_fw = 0
    for p, d in loo_rows.items():
        tm_a = [x["delta_all"] for q, x in loo_rows.items() if q != p and x["true_author"] == "Madison"]
        th_a = [x["delta_all"] for q, x in loo_rows.items() if q != p and x["true_author"] == "Hamilton"]
        if ("Madison" if d["delta_all"] > 0.5 * (np.mean(tm_a) + np.mean(th_a)) else "Hamilton") == d["true_author"]:
            loo_nested_all += 1
        tm_f = [x["delta_fw"] for q, x in loo_rows.items() if q != p and x["true_author"] == "Madison"]
        th_f = [x["delta_fw"] for q, x in loo_rows.items() if q != p and x["true_author"] == "Hamilton"]
        if ("Madison" if d["delta_fw"] > 0.5 * (np.mean(tm_f) + np.mean(th_f)) else "Hamilton") == d["true_author"]:
            loo_nested_fw += 1

    print(
        f"[fed-v3 LOO] 65 known papers: AUROC all={loo_auroc_all:.4f} (acc@0={loo_acc_zero_all*100:.1f}%, nested_cal={loo_nested_all}/65={loo_nested_all/65*100:.1f}%) | "
        f"Function-Word-Only AUROC={loo_auroc_fw:.4f} (acc@0={loo_acc_zero_fw*100:.1f}%, nested_cal={loo_nested_fw}/65={loo_nested_fw/65*100:.1f}%)",
        flush=True,
    )

    jay_loo_rows = []
    for p in JAY_KNOWN:
        tr_j = [q for q in JAY_KNOWN if q != p]
        patch_j_loo, _ = sculpt_map_sgd(
            model, init_w, make_batches(build_paper_chunks(paper_toks, tr_j)),
            epochs=wcfg["epochs"], lr=wcfg["lr"], shrink=wcfg["shrink"],
            row_rms_power=wcfg["row_rms_power"], device=device,
        )
        nll_j, _ = score_papers_fast(model, init_w, patch_j_loo, paper_toks, [p], device=device)[p]
        nll_h, _ = j_scored_by_h[p]
        nll_m, _ = j_scored_by_m[p]
        best_3way = min([("Hamilton", nll_h), ("Madison", nll_m), ("Jay", nll_j)], key=lambda x: x[1])[0]
        jay_loo_rows.append({
            "paper": p, "tokens": len(paper_toks[p]),
            "nll_neutral": round(base_nlls[p], 5),
            "nll_hamilton": round(nll_h, 5), "nll_madison": round(nll_m, 5), "nll_jay_oof": round(nll_j, 5),
            "pred_3way_oof": best_3way,
        })
        print(f"  [jay OOF No.{p:2d}] neutral={base_nlls[p]:.4f} | H={nll_h:.4f} M={nll_m:.4f} J(oof)={nll_j:.4f} -> {best_3way}", flush=True)

    # =========================================================================
    # PART 3: Locked Final Evaluation on ALL 12 Disputed + 3 Joint Papers!
    # =========================================================================
    target_nums = DISPUTED + JOINT_HM
    res_h_tgt = score_papers_fast(model, init_w, patch_h_all, paper_toks, target_nums, device=device)
    res_m_tgt = score_papers_fast(model, init_w, patch_m_all, paper_toks, target_nums, device=device)
    res_j_tgt = score_papers_fast(model, init_w, patch_j_all, paper_toks, target_nums, device=device)

    disputed_rows = []
    joint_rows = []
    disputed_tok_records = []
    for gname, plist, out_list in [("disputed", DISPUTED, disputed_rows), ("joint_hm", JOINT_HM, joint_rows)]:
        for p in plist:
            nll_h, vec_h = res_h_tgt[p]
            nll_m, vec_m = res_m_tgt[p]
            nll_j, _ = res_j_tgt[p]
            d_all = nll_h - nll_m
            d_fw = compute_fw_delta(vec_h, vec_m, fw_masks[p])
            n_fw = int(fw_masks[p].sum())
            if gname == "disputed":
                disputed_tok_records.append((p, paper_toks[p], vec_h, vec_m))
            row = {
                "paper": p,
                "tokens": len(paper_toks[p]),
                "fw_tokens": n_fw,
                "nll_neutral": round(base_nlls[p], 5),
                "nll_hamilton": round(nll_h, 5),
                "nll_madison": round(nll_m, 5),
                "nll_jay": round(nll_j, 5),
                "delta_all": round(d_all, 5),
                "total_log_odds_all": round(d_all * len(paper_toks[p]), 1),
                "delta_fw": round(d_fw, 5),
                "total_log_odds_fw": round(d_fw * n_fw, 1),
                "pred_all_zero": "Madison" if d_all > 0 else "Hamilton",
                "pred_all_cal": "Madison" if d_all > loo_cal_all else "Hamilton",
                "pred_fw_zero": "Madison" if d_fw > 0 else "Hamilton",
                "pred_fw_cal": "Madison" if d_fw > loo_cal_fw else "Hamilton",
            }
            out_list.append(row)
            print(
                f"  [{gname:8s} No.{p:2d}] all={d_all:+.5f} ({row['total_log_odds_all']:+6.1f} nats -> {row['pred_all_zero']:8s} / cal={row['pred_all_cal']:8s}) | "
                f"FW={d_fw:+.5f} ({row['total_log_odds_fw']:+5.1f} nats -> {row['pred_fw_zero']:8s} / cal={row['pred_fw_cal']:8s})",
                flush=True,
            )

    markers = extract_top_word_markers(tok, disputed_tok_records, min_count=6)
    mw_audit = audit_mw_markers(tok, disputed_tok_records)
    print("[fed-v3] Top Madison words (disputed):", [(x["word"], x["count"], x["total_delta_nats"]) for x in markers["madison_markers"][:10]], flush=True)
    print("[fed-v3] Top Hamilton words (disputed):", [(x["word"], x["count"], x["total_delta_nats"]) for x in markers["hamilton_markers"][:10]], flush=True)
    print("[fed-v3] Classic M&W markers audit:", flush=True)
    print("   Madison-leaning:", [(x["word"], x["count"], x["total_delta_nats"]) for x in mw_audit[:10]], flush=True)
    print("   Hamilton-leaning:", [(x["word"], x["count"], x["total_delta_nats"]) for x in mw_audit[-8:]], flush=True)

    # Export v3 cartridges & verify live Blackwell hot-swap
    core_p = export_core(base_sd, cfg_dict, args.out_dir / "frozen_core.bin")
    init_w_cpu = init_w.detach().cpu()
    init_s_cpu = init_s.detach().cpu()
    del model, init_w, init_s
    torch.cuda.empty_cache()

    def _save_cart(patch: SparsePatch, fname: str) -> Path:
        dense_w = init_w_cpu.clone()
        dense_w.index_copy_(0, patch[0].cpu(), patch[1].cpu())
        return export_cartridge({"engram.table.weight": dense_w, "engram.table_scales": init_s_cpu}, args.out_dir / fname)

    cart_h_p = _save_cart(patch_h_all, "engram_hamilton_v3.bin")
    cart_m_p = _save_cart(patch_m_all, "engram_madison_v3.bin")
    cart_j_p = _save_cart(patch_j_all, "engram_jay_v3.bin")

    swap_ms = []
    if int(cfg_dict["dim"]) == 512:
        so_path = REPO_ROOT / "var" / "l2_libs" / f"libbirdshot_nvfp4_18.4M_e{args.engram_mb}.so"
        lib = ctypes.CDLL(str(so_path))
        lib.birdshot_nvfp4_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        lib.birdshot_nvfp4_create.restype = ctypes.c_void_p
        lib.birdshot_nvfp4_swap_engram.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.birdshot_nvfp4_swap_engram.restype = ctypes.c_float
        lib.birdshot_nvfp4_destroy.argtypes = [ctypes.c_void_p]
        h_eng = lib.birdshot_nvfp4_create(str(core_p).encode(), str(cart_h_p).encode(), 16, 0)
        assert h_eng, f"Failed to create 18.4M CUDA engine from {so_path}"
        for cp in (cart_h_p, cart_m_p, cart_j_p, cart_h_p):
            swap_ms.append(round(float(lib.birdshot_nvfp4_swap_engram(h_eng, str(cp).encode())), 3))
        lib.birdshot_nvfp4_destroy(h_eng)
    else:
        with BirdshotEngine(core_p, cart_h_p, max_batch=16, device_id=0) as eng:
            for cp in (cart_h_p, cart_m_p, cart_j_p, cart_h_p):
                swap_ms.append(round(eng.swap_engram(cp), 3))

    report = {
        "base_ckpt": str(args.base_ckpt),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "selected_method": best_name,
        "selected_config": wcfg,
        "final_sculpt_diagnostics": {"hamilton": diag_h, "madison": diag_m, "jay": diag_j},
        "cv_5fold_sweep_known_65": sweep_results,
        "cv_5fold_winner": best_res,
        "loo_cv_known_65": {
            "n_hamilton": len(HAMILTON_KNOWN),
            "n_madison": len(MADISON_KNOWN),
            "auroc_all": round(loo_auroc_all, 4),
            "auroc_fw": round(loo_auroc_fw, 4),
            "acc_zero_all": round(loo_acc_zero_all, 4),
            "acc_nested_cal_all": round(loo_nested_all / len(loo_rows), 4),
            "acc_zero_fw": round(loo_acc_zero_fw, 4),
            "acc_nested_cal_fw": round(loo_nested_fw / len(loo_rows), 4),
            "cal_thresh_all": round(loo_cal_all, 5),
            "cal_thresh_fw": round(loo_cal_fw, 5),
            "madison_loo_mean_all": round(float(np.mean(loo_m_all)), 5),
            "hamilton_loo_mean_all": round(float(np.mean(loo_h_all)), 5),
            "madison_loo_mean_fw": round(float(np.mean(loo_m_fw)), 5),
            "hamilton_loo_mean_fw": round(float(np.mean(loo_h_fw)), 5),
            "per_paper": [loo_rows[p] for p in sorted(loo_rows)],
        },
        "jay_oof_3way": jay_loo_rows,
        "disputed_summary": {
            "total": len(DISPUTED),
            "all_token_madison_zero": sum(1 for r in disputed_rows if r["pred_all_zero"] == "Madison"),
            "all_token_madison_cal": sum(1 for r in disputed_rows if r["pred_all_cal"] == "Madison"),
            "fw_only_madison_zero": sum(1 for r in disputed_rows if r["pred_fw_zero"] == "Madison"),
            "fw_only_madison_cal": sum(1 for r in disputed_rows if r["pred_fw_cal"] == "Madison"),
            "net_log_odds_all_nats": round(sum(r["total_log_odds_all"] for r in disputed_rows), 1),
            "net_log_odds_fw_nats": round(sum(r["total_log_odds_fw"] for r in disputed_rows), 1),
            "mosteller_wallace_consensus": "12/12 Madison",
        },
        "disputed": disputed_rows,
        "joint_hm": joint_rows,
        "lexical_markers_disputed": markers,
        "mw_classic_marker_audit_disputed": mw_audit,
        "hotswap_ms": {"trials": swap_ms, "median_ms": round(statistics.median(swap_ms), 3)},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    ds = report["disputed_summary"]
    print(
        f"[fed-v3] DONE in {report['elapsed_s']:.1f}s | LOO AUROC all={loo_auroc_all:.4f} fw={loo_auroc_fw:.4f} | "
        f"Disputed Madison: all={ds['all_token_madison_zero']}/12 (@0), {ds['all_token_madison_cal']}/12 (@cal) | "
        f"FW-only={ds['fw_only_madison_zero']}/12 (@0), {ds['fw_only_madison_cal']}/12 (@cal) | swap={report['hotswap_ms']['median_ms']}ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
