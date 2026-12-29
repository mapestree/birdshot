"""Birdshot 4,096-vocab BPE tokenizer loader and Engram canonical LUT utilities."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

from tokenizers import Tokenizer

VOCAB_SIZE = 4096

SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<user>",
    "<assistant>",
    "<think>",
    "</think>",
    "<tool>",
)

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
USER_ID = 3
ASST_ID = 4
THINK_ID = 5
END_THINK_ID = 6
TOOL_ID = 7

DEFAULT_TOKENIZER_DIR = Path(__file__).resolve().parent.parent / "data" / "tokenizer"


def load_tokenizer(path: str | Path | None = None) -> Tokenizer:
    """Load the Birdshot 4,096-vocab BPE tokenizer."""
    p = Path(path) if path is not None else DEFAULT_TOKENIZER_DIR / "tokenizer.json"
    if p.is_dir():
        p = p / "tokenizer.json"
    tok = Tokenizer.from_file(str(p))
    assert tok.get_vocab_size() == VOCAB_SIZE, (
        f"Expected vocab_size={VOCAB_SIZE}, got {tok.get_vocab_size()}"
    )
    for idx, special in enumerate(SPECIAL_TOKENS):
        got = tok.token_to_id(special)
        assert got == idx, f"Special token {special!r} expected id={idx}, got {got}"
    return tok


def build_engram_luts(tok: Tokenizer) -> tuple[list[int], list[bool]]:
    """Build deterministic Engram lookup tables matched to the 4K BPE vocab.

    - canonical_id[tid]: collapses case + leading/trailing whitespace variants
      (e.g. ' France', 'France', ' france', 'france') onto the lowest matching
      token ID so Engram n-gram hashes generalize across sentence position & case.
    - is_word_start[tid]: True when a non-special token begins a new word
      (leading whitespace followed by alnum, or a standalone alphabetic word).
    """
    vocab_size = tok.get_vocab_size()
    n_special = len(SPECIAL_TOKENS)
    canonical_id: list[int] = list(range(vocab_size))
    is_word_start: list[bool] = [False] * vocab_size

    norm_to_canon: dict[str, int] = {}
    for tid in range(n_special, vocab_size):
        piece = tok.decode([tid], skip_special_tokens=False)
        norm = unicodedata.normalize("NFKC", piece).strip().lower()
        key = norm if norm else f"__ws__:{piece}"
        if key not in norm_to_canon:
            norm_to_canon[key] = tid
        canonical_id[tid] = norm_to_canon[key]

        # Word-start marker for Engram causal anchor ring
        if piece:
            stripped = piece.lstrip(" \t\n\r")
            has_leading_ws = len(stripped) < len(piece)
            if has_leading_ws and stripped and stripped[0].isalnum():
                is_word_start[tid] = True

    return canonical_id, is_word_start


def load_engram_luts(path: str | Path | None = None) -> tuple[list[int], list[bool]]:
    """Load saved Engram LUT arrays from disk."""
    p = Path(path) if path is not None else DEFAULT_TOKENIZER_DIR / "engram_luts.json"
    if p.is_dir():
        p = p / "engram_luts.json"
    data = json.loads(p.read_text())
    return data["canonical_id"], data["is_word_start"]


def build_pen_exempt_mask(tok: Tokenizer) -> list[bool]:
    """Tokens exempt from sliding-window repetition penalty (specials, whitespace, digits, math/code ops)."""
    vocab_size = tok.get_vocab_size()
    exempt_chars = set(" \n\t\r0123456789=+-*/()[]{}.,:;_<>\"'`\\|&^%$#@!~?")
    mask = [False] * vocab_size
    for tid in range(len(SPECIAL_TOKENS)):
        mask[tid] = True
    for tid in range(len(SPECIAL_TOKENS), vocab_size):
        piece = tok.decode([tid], skip_special_tokens=False)
        if not piece or all(ch in exempt_chars for ch in piece):
            mask[tid] = True
    return mask
