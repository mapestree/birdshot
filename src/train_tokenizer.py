"""Train the Birdshot 4,096-vocab ByteLevel BPE tokenizer on FineWeb-Edu.

Usage:
    .venv/bin/python src/train_tokenizer.py --target-mb 50 --skip-docs 50000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tokenizer import (  # noqa: E402
    DEFAULT_TOKENIZER_DIR,
    SPECIAL_TOKENS,
    VOCAB_SIZE,
    build_engram_luts,
    load_tokenizer,
)


def load_training_texts_from_parquet(
    dataset_name: str,
    parquet_filename: str,
    target_bytes: int,
    max_doc_chars: int = 32_768,
) -> list[str]:
    """Download a single train Parquet shard (never parquet 0, which holds val) and read `target_bytes`."""
    cache_dir = REPO_ROOT / "var" / "hf_parquet_tmp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train_tokenizer] downloading {dataset_name}/{parquet_filename}...", flush=True)
    local_path = Path(
        hf_hub_download(
            repo_id=dataset_name,
            repo_type="dataset",
            filename=parquet_filename,
            local_dir=str(cache_dir),
        )
    )
    pf = pq.ParquetFile(local_path)
    texts: list[str] = []
    total = 0
    for rg in range(pf.num_row_groups):
        col = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
        for text in col:
            if not text:
                continue
            if len(text) > max_doc_chars:
                text = text[:max_doc_chars]
            total += len(text.encode("utf-8"))
            texts.append(text)
            if total >= target_bytes:
                break
        if total >= target_bytes:
            break
    print(
        f"[train_tokenizer] loaded {len(texts):,} docs ({total / 1e6:.2f} MB) from {parquet_filename}",
        flush=True,
    )
    return texts


def verify_tokenizer(tok: Tokenizer, canonical_id: list[int], is_word_start: list[bool]) -> dict:
    """Verify round-trip fidelity, individual-digit splitting, specials, and LUT stats."""
    samples = [
        "The capital of France is Paris. Water boils at 100 degrees Celsius.",
        "Compute 4829 + 7391 = 12220 and 904 * 17 = 15368.",
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
        r"SELECT user_id, COUNT(*) FROM orders WHERE amount >= 250.50 GROUP BY user_id;",
        r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$",
        "Unicode check: naïve café — π ≈ 3.14159, 2² = 4, 東京.",
        "<user> What is 1234 + 5678? <assistant> <think> 4+8=12 </think> 6912 <eos>",
    ]
    for s in samples:
        ids = tok.encode(s).ids
        decoded = tok.decode(ids, skip_special_tokens=False)
        # Note: tokenizers.decode strips spaces around special tokens only if special tokens are skipped;
        # ByteLevel decoder preserves everything when skip_special_tokens=False.
        assert decoded == s, f"Roundtrip mismatch!\n  in : {s!r}\n  out: {decoded!r}\n  ids: {ids}"

    # Verify individual digits: every ASCII digit in multi-digit numbers is its own token
    num_ids = tok.encode("9876543210").ids
    num_pieces = [tok.decode([i], skip_special_tokens=False) for i in num_ids]
    assert num_pieces == list("9876543210"), f"Digits not split individually: {num_pieces}"

    spaced_num_ids = tok.encode(" 12345").ids
    spaced_pieces = [tok.decode([i], skip_special_tokens=False) for i in spaced_num_ids]
    assert spaced_pieces[-5:] == list("12345"), f"Spaced digits not split individually: {spaced_pieces}"

    # Verify compression on prose sample
    prose = (
        "In physics, thermodynamics studies the relationships between heat, work, temperature, "
        "and energy. The first law states that energy cannot be created or destroyed in an isolated "
        "system, only transformed from one form to another. Meanwhile, entropy in a closed system "
        "tends to increase over time according to the second law of thermodynamics."
    )
    prose_ids = tok.encode(prose).ids
    chars_per_tok = len(prose) / len(prose_ids)
    bytes_per_tok = len(prose.encode("utf-8")) / len(prose_ids)

    n_unique_canon = len(set(canonical_id))
    n_word_starts = sum(1 for x in is_word_start if x)

    stats = {
        "vocab_size": tok.get_vocab_size(),
        "chars_per_tok_sample": round(chars_per_tok, 3),
        "bytes_per_tok_sample": round(bytes_per_tok, 3),
        "unique_canonical_ids": n_unique_canon,
        "word_start_tokens": n_word_starts,
    }
    print(f"[train_tokenizer] verification PASSED: {stats}", flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description="Train Birdshot 4,096-vocab BPE tokenizer")
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--parquet", default="sample/350BT/000_00001.parquet", help="Train parquet (never 000_00000 which holds val)")
    parser.add_argument("--target-mb", type=float, default=50.0, help="MB of UTF-8 text to train BPE on")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE())
    # ByteLevel (GPT-2 regex) first so word boundaries & leading spaces attach naturally,
    # then Digits(individual_digits=True) so every digit 0..9 is always a single token.
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
        pre_tokenizers.Digits(individual_digits=True),
    ])
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    target_bytes = int(args.target_mb * 1_000_000)
    print(
        f"[train_tokenizer] training {VOCAB_SIZE}-vocab BPE on {args.target_mb:.1f} MB "
        f"of {args.dataset}/{args.parquet}...",
        flush=True,
    )
    texts = load_training_texts_from_parquet(args.dataset, args.parquet, target_bytes)
    tokenizer.train_from_iterator(texts, trainer=trainer, length=len(texts))

    tok_path = args.out_dir / "tokenizer.json"
    tmp_tok = args.out_dir / ".tokenizer.json.tmp"
    tokenizer.save(str(tmp_tok))
    tmp_tok.replace(tok_path)

    # Reload via canonical loader to verify special IDs & exact vocab size
    tok = load_tokenizer(tok_path)
    canonical_id, is_word_start = build_engram_luts(tok)
    stats = verify_tokenizer(tok, canonical_id, is_word_start)
    stats.update({
        "dataset": args.dataset,
        "parquet": args.parquet,
        "target_mb": args.target_mb,
        "num_docs": len(texts),
        "elapsed_sec": round(time.time() - t0, 2),
    })

    luts_path = args.out_dir / "engram_luts.json"
    tmp_luts = args.out_dir / ".engram_luts.json.tmp"
    tmp_luts.write_text(json.dumps({
        "vocab_size": VOCAB_SIZE,
        "special_tokens": list(SPECIAL_TOKENS),
        "canonical_id": canonical_id,
        "is_word_start": is_word_start,
        "stats": stats,
    }, indent=2))
    tmp_luts.replace(luts_path)

    print(f"[train_tokenizer] saved {tok_path} and {luts_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
