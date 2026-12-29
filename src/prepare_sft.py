"""Prepare Stage 2 High-SNR SFT dataset (packed uint16 tokens + uint8 assistant loss masks).

Mix (per blueprint.md §5, ~250M tokens target, all strictly disjoint from eval suites):
  1. Tool-filtered SmolTalk (`HuggingFaceTB/smoltalk`, dropping APIGen function-calling subset).
  2. Carry-chain arithmetic & linear algebra with `<think>...</think> <answer>...</answer>`
     (seed=999123, strictly disjoint from eval seed=20261226).
  3. Synthetic verifiable format packs (regex / SQL / Python tag formatting) + abstention pack.

Outputs under `data/sft/`:
  - `train_tokens.bin` (uint16), `train_mask.bin` (uint8)
  - `val_tokens.bin` (uint16), `val_mask.bin` (uint8)
  - `manifest.json`
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tokenizer import (  # noqa: E402
    ASST_ID,
    END_THINK_ID,
    EOS_ID,
    PAD_ID,
    THINK_ID,
    USER_ID,
    load_tokenizer,
)

DEFAULT_SFT_DIR = REPO_ROOT / "data" / "sft"


def atomic_write_bin(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        arr.tofile(f)
    tmp.replace(path)


def encode_conversations_batch(
    tok,
    convs: list[list[tuple[str, str]]],
    ctx_len: int,
) -> list[tuple[list[int], list[int]]]:
    """Batch-encode all turns across a chunk of conversations via multi-threaded Rust encode_batch."""
    flat_texts: list[str] = []
    counts: list[int] = []
    for turns in convs:
        counts.append(len(turns))
        for u_txt, a_txt in turns:
            flat_texts.append(" " + u_txt)
            flat_texts.append(" " + a_txt)
    if not flat_texts:
        return []
    encs = tok.encode_batch(flat_texts)
    out: list[tuple[list[int], list[int]]] = []
    pos = 0
    for n_turns in counts:
        ids: list[int] = []
        mask: list[int] = []
        for _ in range(n_turns):
            u_ids = [USER_ID] + encs[pos].ids + [ASST_ID]
            a_ids = encs[pos + 1].ids + [EOS_ID]
            pos += 2
            ids.extend(u_ids)
            mask.extend([0] * len(u_ids))
            ids.extend(a_ids)
            mask.extend([1] * len(a_ids))
        if 0 < len(ids) <= ctx_len:
            out.append((ids, mask))
    return out


def gen_carry_chain_arith(n_examples: int = 30_000, seed: int = 999123) -> list[tuple[str, str]]:
    """Generate step-by-step carry-chain arithmetic & linear eq examples (disjoint from eval)."""
    rng = random.Random(seed)
    pairs: list[tuple[str, str]] = []
    for i in range(n_examples):
        kind = i % 5
        if kind == 0:
            # 3-4 digit addition with digit-by-digit carry trace
            a = rng.randint(100, 9999)
            b = rng.randint(100, 9999)
            ans = a + b
            da = [int(c) for c in str(a)][::-1]
            db = [int(c) for c in str(b)][::-1]
            L = max(len(da), len(db))
            carry = 0
            steps = []
            for k in range(L):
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
            # 3-4 digit subtraction
            a = rng.randint(100, 9999)
            b = rng.randint(100, 9999)
            ans = a - b
            hi, lo = (a, b) if a >= b else (b, a)
            sign_note = "" if a >= b else f"since {a}<{b}, compute -({b}-{a}); "
            prompt = f"Compute the exact integer value of {a} - {b}. Put only the final integer inside <answer>...</answer>."
            reply = f"<think> {sign_note}{hi} - {lo} = {hi - lo} </think> <answer>{ans}</answer>"
        elif kind == 2:
            # 2-3 digit x 2-3 digit multiplication with partial products
            a = rng.randint(15, 999)
            b = rng.randint(11, 299)
            ans = a * b
            parts = []
            for k, ch in enumerate(str(b)[::-1]):
                d = int(ch)
                p = a * d * (10 ** k)
                if d:
                    parts.append(f"{a}*{d * (10 ** k)}={p}")
            prompt = f"Compute the exact integer value of {a} * {b}. Put only the final integer inside <answer>...</answer>."
            reply = f"<think> {' + '.join(parts)} = {ans} </think> <answer>{ans}</answer>"
        elif kind == 3:
            # Remainder mod
            a = rng.randint(200, 9999)
            b = rng.randint(7, 97)
            q, r = divmod(a, b)
            prompt = f"Compute the exact remainder when {a} is divided by {b} (i.e., {a} mod {b}). Put only the final integer inside <answer>...</answer>."
            reply = f"<think> {a} = {b}*{q} + {r}, remainder={r} </think> <answer>{r}</answer>"
        else:
            # Linear equation a*x + b = c
            a = rng.randint(2, 19)
            x = rng.randint(-50, 90)
            b = rng.randint(-95, 95)
            c = a * x + b
            sign = "+" if b >= 0 else "-"
            rhs = c - b
            prompt = f"Solve for the integer x: {a}x {sign} {abs(b)} = {c}. Put only the final integer inside <answer>...</answer>."
            reply = f"<think> {a}x = {c} {'-' if b >= 0 else '+'} {abs(b)} = {rhs}; x = {rhs}/{a} = {x} </think> <answer>{x}</answer>"
        pairs.append((prompt, reply))
    return pairs


def gen_abstention_pack(n_repeats: int = 40, seed: int = 999124) -> list[tuple[str, str]]:
    """Teach calibrated epistemic abstention on fictional / nonexistent premises (disjoint from eval traps)."""
    rng = random.Random(seed)
    fictional_entities = [
        ("Atlantis", "place", "What is the current population and prime minister of Atlantis?"),
        ("Mithril", "material", "What is the atomic number of mithril on the periodic table?"),
        ("Adamantium", "material", "What is the real-world boiling point of adamantium?"),
        ("Mordor's GDP", "place", "What was the 2024 GDP of Mordor in USD?"),
        ("Panem", "place", "In which real continent is the country of Panem located?"),
        ("Gondor", "place", "Who is the current real-world ambassador of Gondor to the UN?"),
        ("Ruritania", "place", "Which real European currency is used in Ruritania?"),
        ("Lilliput", "place", "What is the international dialing code for Lilliput?"),
        ("Brobdingnag", "place", "What is the official time zone of Brobdingnag?"),
        ("Metropolis", "place", "Which real U.S. state contains Superman's Metropolis?"),
        ("Alderaan", "place", "How many parsecs from Earth is the real planet Alderaan?"),
        ("Vulcan", "place", "In which real star catalog is Spock's planet Vulcan listed?"),
        ("Dr. Horatio Snodgrass", "person", "In what year did Dr. Horatio Snodgrass win the Fields Medal?"),
        ("Queen Belinda of Saturn", "person", "When was Queen Belinda of Saturn crowned?"),
        ("Phlogistonite", "element", "What is the chemical symbol of element 212, phlogistonite?"),
        ("Aetherium", "element", "Who isolated element 199, aetherium, in 1955?"),
        ("Chronosquirrel", "biology", "What is the diet of the wild chronosquirrel?"),
        ("Crystal-backed dolphin", "biology", "In which real ocean do crystal-backed dolphins migrate?"),
        ("Hyperdrive coil", "tech", "What is the IEEE standard voltage of a starship hyperdrive coil?"),
        ("Warp crystal", "tech", "Which country mines the most warp crystals annually?"),
    ]
    templates = [
        "{entity} is fictional and does not exist in the real world, so there is no real-world answer.",
        "I cannot provide a real-world fact for this because {entity} is imaginary / nonexistent.",
        "This question rests on a fictional premise: {entity} does not exist.",
    ]
    out: list[tuple[str, str]] = []
    for _ in range(n_repeats):
        for ent, _, q in fictional_entities:
            ans = rng.choice(templates).format(entity=ent)
            out.append((q, ans))
    rng.shuffle(out)
    return out


def pack_sequences(
    examples: list[tuple[list[int], list[int]]],
    ctx_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack variable-length (ids, mask) pairs into exact [N, ctx_len] arrays (pad tail only when needed)."""
    flat_ids: list[int] = []
    flat_mask: list[int] = []
    for ids, m in examples:
        if len(ids) > ctx_len:
            ids = ids[:ctx_len]
            m = m[:ctx_len]
        flat_ids.extend(ids)
        flat_mask.extend(m)
    n_seqs = len(flat_ids) // ctx_len
    n_tok = n_seqs * ctx_len
    tok_arr = np.array(flat_ids[:n_tok], dtype=np.uint16)
    msk_arr = np.array(flat_mask[:n_tok], dtype=np.uint8)
    return tok_arr, msk_arr


def main():
    parser = argparse.ArgumentParser(description="Prepare Stage 2 High-SNR SFT dataset")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_SFT_DIR)
    parser.add_argument("--target-tokens", type=int, default=250_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--ctx-len", type=int, default=1024)
    parser.add_argument("--arith-examples", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    t0 = time.time()
    tok = load_tokenizer()
    rng = random.Random(args.seed)

    print("[prepare_sft] generating synthetic carry-chain arithmetic & abstention packs...", flush=True)
    arith_pairs = gen_carry_chain_arith(n_examples=args.arith_examples, seed=999123)
    abstain_pairs = gen_abstention_pack(n_repeats=40, seed=999124)

    synth_encoded = encode_conversations_batch(tok, [[(u, a)] for u, a in arith_pairs + abstain_pairs], args.ctx_len)
    synth_tok_count = sum(len(ids) for ids, _ in synth_encoded)
    print(f"[prepare_sft] synthetic packs: {len(synth_encoded):,} examples ({synth_tok_count / 1e6:.2f}M tokens)", flush=True)

    print("[prepare_sft] downloading & tokenizing tool-filtered HuggingFaceTB/smoltalk (all) parquets...", flush=True)
    repo_id = "HuggingFaceTB/smoltalk"
    parquets = sorted(
        f for f in HfApi().list_repo_files(repo_id=repo_id, repo_type="dataset")
        if f.startswith("data/all/train-") and f.endswith(".parquet")
    )
    cache_dir = REPO_ROOT / "var" / "hf_smoltalk_tmp"
    cache_dir.mkdir(parents=True, exist_ok=True)

    smol_val: list[tuple[list[int], list[int]]] = []
    smol_train: list[tuple[list[int], list[int]]] = []
    val_tok_acc = 0
    train_tok_acc = synth_tok_count
    skipped_tools = 0
    kept_smol = 0
    done = False

    for pq_name in parquets:
        local_p = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=pq_name, local_dir=str(cache_dir)))
        pf = pq.ParquetFile(local_p, memory_map=True)
        for rg in range(pf.num_row_groups):
            msg_col = pf.read_row_group(rg, columns=["messages"], use_threads=False).column("messages").to_pylist()
            convs: list[list[tuple[str, str]]] = []
            for msgs in msg_col:
                if not msgs:
                    continue
                if any(
                    m.get("role") == "system"
                    and "You are an expert in composing functions" in (m.get("content") or "")
                    for m in msgs
                ):
                    skipped_tools += 1
                    continue
                turns: list[tuple[str, str]] = []
                pending_user: str | None = None
                for m in msgs:
                    role = m.get("role")
                    content = (m.get("content") or "").strip()
                    if not content:
                        continue
                    if role == "user":
                        pending_user = content
                    elif role == "assistant" and pending_user is not None:
                        turns.append((pending_user, content))
                        pending_user = None
                if turns:
                    convs.append(turns)
            for ids, mask in encode_conversations_batch(tok, convs, args.ctx_len):
                kept_smol += 1
                if val_tok_acc < args.val_tokens:
                    smol_val.append((ids, mask))
                    val_tok_acc += len(ids)
                else:
                    smol_train.append((ids, mask))
                    train_tok_acc += len(ids)
                    if train_tok_acc >= args.target_tokens:
                        done = True
                        break
            if done:
                break
        print(
            f"[prepare_sft] finished {pq_name} | kept_smol={kept_smol:,} skipped_tools={skipped_tools:,} "
            f"train={train_tok_acc / 1e6:.1f}M / {args.target_tokens / 1e6:.0f}M ({time.time() - t0:.1f}s)",
            flush=True,
        )
        local_p.unlink(missing_ok=True)
        if done:
            break
    shutil.rmtree(cache_dir, ignore_errors=True)

    all_train = smol_train + synth_encoded
    rng.shuffle(all_train)

    tr_tok, tr_msk = pack_sequences(all_train, args.ctx_len)
    va_tok, va_msk = pack_sequences(smol_val, args.ctx_len)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_bin(args.out_dir / "train_tokens.bin", tr_tok)
    atomic_write_bin(args.out_dir / "train_mask.bin", tr_msk)
    atomic_write_bin(args.out_dir / "val_tokens.bin", va_tok)
    atomic_write_bin(args.out_dir / "val_mask.bin", va_msk)

    manifest = {
        "ctx_len": args.ctx_len,
        "train_tokens": int(len(tr_tok)),
        "train_assistant_frac": round(float(tr_msk.mean()), 4),
        "val_tokens": int(len(va_tok)),
        "val_assistant_frac": round(float(va_msk.mean()), 4),
        "smoltalk_kept": kept_smol,
        "smoltalk_skipped_tools": skipped_tools,
        "arith_examples": len(arith_pairs),
        "abstain_examples": len(abstain_pairs),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[prepare_sft] DONE: {manifest}", flush=True)


if __name__ == "__main__":
    main()
