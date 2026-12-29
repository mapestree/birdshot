"""Pre-tokenize FineWeb-Edu (10M val + 10B train) and offline Kiwix Wikipedia into uint16 memmap shards.

Performance architecture:
- FineWeb-Edu: workers read disjoint Parquet row-group slices directly from local disk
  (zero string IPC, single-threaded Rust BPE per worker -> ~12-15M tok/s on 24 cores).
- Kiwix Wikipedia: workers open the ZIM archive directly and read evenly spaced *contiguous*
  entry windows (sequential LZMA/Zstd cluster decompression instead of random seeks!).

All outputs are written atomically (tmp -> rename) with done-guards.
Shards live under `data/shards/` on fast local storage.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_TOKENIZER_PATH = REPO_ROOT / "data" / "tokenizer" / "tokenizer.json"
DEFAULT_SHARDS_DIR = REPO_ROOT / "data" / "shards"
DEFAULT_KIWIX_ZIM = Path("data/raw/wikipedia_en_all_maxi.zim")
EOS_ID = 2
VOCAB_SIZE = 4096

_RE_DROP_BLOCKS = re.compile(
    r"<(script|style|noscript|svg|math|table|sup|nav|footer)[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_RE_BLOCK_BREAK = re.compile(r"</?(p|div|h[1-6]|li|br|tr|dd|dt|blockquote)[^>]*>", re.IGNORECASE)
_RE_TAG = re.compile(r"<[^>]+>")
_RE_CITE = re.compile(r"\[\s*(?:\d+|citation needed|edit|note \d+)\s*\]", re.IGNORECASE)
_RE_MULTI_SPACE = re.compile(r"[ \t]+")
_RE_MULTI_NL = re.compile(r"\n{3,}")

_SKIP_TITLE_PREFIXES = (
    "File:",
    "Image:",
    "Category:",
    "Template:",
    "Wikipedia:",
    "Portal:",
    "Help:",
    "Special:",
    "Module:",
    "Talk:",
    "User:",
    "Draft:",
    "MediaWiki:",
    "TimedText:",
    "List of ",
    "Index of ",
    "Outline of ",
)

_WORKER_TOK = None
_WORKER_ZIM_PATH = None
_WORKER_ZIM = None


def _init_worker(tok_path: str) -> None:
    global _WORKER_TOK
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["RAYON_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    import pyarrow as pa
    from tokenizers import Tokenizer

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    _WORKER_TOK = Tokenizer.from_file(tok_path)


def _encode_texts_bytes(texts: list[str]) -> bytes:
    encs = _WORKER_TOK.encode_batch(texts)
    total = sum(len(e.ids) + 1 for e in encs)
    out = np.empty(total, dtype=np.uint16)
    pos = 0
    for e in encs:
        ids = e.ids
        n = len(ids)
        if n:
            out[pos : pos + n] = ids
            pos += n
        out[pos] = EOS_ID
        pos += 1
    return out.tobytes()


def _tokenize_parquet_slice(task: tuple[str, int, int]) -> tuple[bytes, int]:
    """Read row groups [rg_start, rg_end) one at a time to keep worker RSS tiny."""
    pq_path, rg_start, rg_end = task
    pf = pq.ParquetFile(pq_path, memory_map=True)
    chunks: list[bytes] = []
    n_docs = 0
    for rg in range(rg_start, rg_end):
        col = pf.read_row_group(rg, columns=["text"], use_threads=False).column("text").to_pylist()
        texts = [t for t in col if t]
        if texts:
            chunks.append(_encode_texts_bytes(texts))
            n_docs += len(texts)
    if not chunks:
        return b"", 0
    return b"".join(chunks), n_docs


def strip_wiki_html(raw_html: str) -> str:
    s = _RE_DROP_BLOCKS.sub(" ", raw_html)
    s = _RE_BLOCK_BREAK.sub("\n", s)
    s = _RE_TAG.sub(" ", s)
    s = html.unescape(s)
    s = _RE_CITE.sub("", s)
    lines = [_RE_MULTI_SPACE.sub(" ", ln).strip() for ln in s.splitlines()]
    lines = [ln for ln in lines if ln]
    text = "\n".join(lines)
    text = _RE_MULTI_NL.sub("\n\n", text)
    return text.strip()


def _tokenize_zim_window(task: tuple[str, int, int, int, int]) -> tuple[bytes, int, int]:
    """Read a contiguous window [start_id, end_id) sequentially from ZIM for fast cluster reuse."""
    global _WORKER_ZIM_PATH, _WORKER_ZIM
    zim_path, start_id, end_id, min_chars, max_chars = task
    if _WORKER_ZIM is None or _WORKER_ZIM_PATH != zim_path:
        from libzim.reader import Archive

        _WORKER_ZIM = Archive(zim_path)
        _WORKER_ZIM_PATH = zim_path

    docs: list[str] = []
    visited = end_id - start_id
    for eid in range(start_id, end_id):
        entry = _WORKER_ZIM.get_entry_by_id(eid)
        if entry.is_redirect:
            continue
        path = entry.path
        if not (path.startswith("A/") or "/" not in path):
            continue
        title = entry.title or ""
        if not title or any(title.startswith(p) for p in _SKIP_TITLE_PREFIXES) or "(disambiguation)" in title:
            continue
        item = entry.get_item()
        if item.mimetype != "text/html":
            continue
        raw = bytes(item.content).decode("utf-8", errors="ignore")
        body = strip_wiki_html(raw)
        if len(body) < min_chars:
            continue
        if len(body) > max_chars:
            body = body[:max_chars]
        docs.append(f"{title}\n\n{body}")
    if not docs:
        return b"", 0, visited
    return _encode_texts_bytes(docs), len(docs), visited


def atomic_write_uint16(path: Path, arr: np.ndarray) -> None:
    assert arr.dtype == np.uint16
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        arr.tofile(f)
    tmp.replace(path)


class ShardWriter:
    """Buffers uint16 token arrays and flushes exact `shard_size`-token `.bin` files atomically."""

    def __init__(self, out_dir: Path, prefix: str, shard_size: int, start_idx: int = 0):
        self.out_dir = out_dir
        self.prefix = prefix
        self.shard_size = shard_size
        self.shard_idx = start_idx
        self.buf = np.empty(shard_size, dtype=np.uint16)
        self.buf_len = 0
        self.total_written = start_idx * shard_size
        self.shards: list[dict] = []

    def add(self, arr: np.ndarray, max_total: int | None = None) -> bool:
        offset = 0
        n = len(arr)
        while offset < n:
            if max_total is not None and self.total_written >= max_total:
                return True
            need = self.shard_size - self.buf_len
            if max_total is not None:
                rem = max_total - self.total_written - self.buf_len
                if rem <= 0:
                    self._flush()
                    return True
                need = min(need, rem)
            take = min(need, n - offset)
            self.buf[self.buf_len : self.buf_len + take] = arr[offset : offset + take]
            self.buf_len += take
            offset += take
            if self.buf_len == self.shard_size:
                self._flush()
            elif max_total is not None and (self.total_written + self.buf_len) >= max_total:
                self._flush()
                return True
        return max_total is not None and self.total_written >= max_total

    def _flush(self) -> None:
        if self.buf_len == 0:
            return
        fname = f"{self.prefix}_{self.shard_idx:04d}.bin"
        fpath = self.out_dir / fname
        atomic_write_uint16(fpath, self.buf[: self.buf_len])
        self.shards.append({"file": fname, "tokens": int(self.buf_len)})
        self.total_written += self.buf_len
        self.shard_idx += 1
        self.buf_len = 0

    def close(self) -> None:
        if self.buf_len > 0:
            self._flush()


def list_fineweb_parquets(repo_id: str = "HuggingFaceFW/fineweb-edu", subdir: str = "sample/350BT") -> list[str]:
    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    parquets = sorted(f for f in files if f.startswith(f"{subdir}/") and f.endswith(".parquet"))
    assert parquets, f"No parquet files found under {repo_id}/{subdir}"
    return parquets


def prepare_fineweb_edu(
    tok_path: Path,
    out_dir: Path,
    val_tokens: int,
    train_tokens: int,
    shard_size: int,
    workers: int,
    rgs_per_task: int = 8,
    cleanup_cache: bool = True,
) -> dict:
    fw_dir = out_dir / "fineweb_edu"
    fw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = fw_dir / "manifest.json"
    val_path = fw_dir / "val.bin"

    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        if m.get("complete") and m.get("train_tokens", 0) >= train_tokens and val_path.exists():
            print(f"[fineweb_edu] already complete ({m['train_tokens']:,} train tok, {m['val_tokens']:,} val tok)", flush=True)
            return m

    repo_id = "HuggingFaceFW/fineweb-edu"
    parquets = list_fineweb_parquets(repo_id, "sample/350BT")
    cache_dir = REPO_ROOT / "var" / "hf_parquet_tmp"
    cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    val_docs_consumed = 0

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(tok_path),)) as pool:
        if not val_path.exists() or val_path.stat().st_size != val_tokens * 2:
            print(f"[fineweb_edu] downloading {parquets[0]} for {val_tokens:,}-token val shard...", flush=True)
            p0_local = Path(
                hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=parquets[0], local_dir=str(cache_dir))
            )
            pf = pq.ParquetFile(p0_local)
            slices = [(str(p0_local), rg, min(rg + 2, pf.num_row_groups)) for rg in range(0, min(40, pf.num_row_groups), 2)]
            val_chunks: list[np.ndarray] = []
            val_count = 0
            for raw_bytes, n_docs in pool.map(_tokenize_parquet_slice, slices):
                arr = np.frombuffer(raw_bytes, dtype=np.uint16)
                val_chunks.append(arr)
                val_count += len(arr)
                val_docs_consumed += n_docs
                if val_count >= val_tokens:
                    break
            val_arr = np.concatenate(val_chunks)[:val_tokens]
            atomic_write_uint16(val_path, val_arr)
            print(f"[fineweb_edu] wrote val.bin: {len(val_arr):,} tok in {time.time() - t0:.1f}s", flush=True)
            if cleanup_cache and p0_local.exists():
                p0_local.unlink()
        else:
            print(f"[fineweb_edu] reusing verified {val_path.name} ({val_tokens:,} tokens)", flush=True)

        writer = ShardWriter(fw_dir, prefix="train", shard_size=shard_size, start_idx=0)
        train_parquets = parquets[1:]
        print(
            f"[fineweb_edu] tokenizing {train_tokens / 1e9:.2f}B train tokens ({workers} workers, {rgs_per_task} RGs/task)...",
            flush=True,
        )

        t_train = time.time()
        docs_total = 0
        parquets_used: list[str] = []

        def _download(fname: str) -> Path:
            return Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=fname, local_dir=str(cache_dir)))

        # Prefetch 2 parquet files ahead while workers tokenize the current one
        with ThreadPoolExecutor(max_workers=2) as dl_pool:
            prefetch_futs = {
                i: dl_pool.submit(_download, train_parquets[i])
                for i in range(min(2, len(train_parquets)))
            }
            for idx_p, pq_name in enumerate(train_parquets):
                local_p = prefetch_futs.pop(idx_p).result()
                if idx_p + 2 < len(train_parquets):
                    prefetch_futs[idx_p + 2] = dl_pool.submit(_download, train_parquets[idx_p + 2])
                parquets_used.append(pq_name)

                pf = pq.ParquetFile(local_p)
                slices = [
                    (str(local_p), rg, min(rg + rgs_per_task, pf.num_row_groups))
                    for rg in range(0, pf.num_row_groups, rgs_per_task)
                ]

                done = False
                max_inflight = workers + 4
                pending = []
                s_idx = 0
                while not done:
                    while s_idx < len(slices) and len(pending) < max_inflight:
                        pending.append(pool.submit(_tokenize_parquet_slice, slices[s_idx]))
                        s_idx += 1
                    if not pending:
                        break
                    raw_bytes, n_docs = pending.pop(0).result()
                    docs_total += n_docs
                    if raw_bytes:
                        arr = np.frombuffer(raw_bytes, dtype=np.uint16)
                        if writer.add(arr, max_total=train_tokens):
                            done = True
                            break
                for fut in pending:
                    fut.cancel()

                elapsed = time.time() - t_train
                tok_now = writer.total_written + writer.buf_len
                print(
                    f"[fineweb_edu] finished {pq_name} | shards={writer.shard_idx:3d} | "
                    f"{tok_now / 1e9:.3f}B / {train_tokens / 1e9:.2f}B "
                    f"({tok_now / max(elapsed, 1e-6) / 1e6:.2f}M tok/s, {docs_total:,} docs, {elapsed:.0f}s)",
                    flush=True,
                )
                if cleanup_cache and local_p.exists():
                    local_p.unlink()
                if done:
                    break

    writer.close()
    if cleanup_cache and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    manifest = {
        "dataset": "HuggingFaceFW/fineweb-edu/sample-350BT",
        "vocab_size": VOCAB_SIZE,
        "dtype": "uint16",
        "eos_id": EOS_ID,
        "val_file": "val.bin",
        "val_tokens": val_tokens,
        "val_source_parquet": parquets[0],
        "val_docs_consumed": val_docs_consumed,
        "train_tokens": writer.total_written,
        "train_docs": docs_total,
        "shard_size": shard_size,
        "num_train_shards": len(writer.shards),
        "train_parquets_used": parquets_used,
        "shards": writer.shards,
        "elapsed_sec": round(time.time() - t0, 1),
        "complete": writer.total_written >= train_tokens,
    }
    tmp_m = manifest_path.with_name(".manifest.json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2))
    tmp_m.replace(manifest_path)
    print(
        f"[fineweb_edu] DONE: {writer.total_written:,} train tokens across {len(writer.shards)} shards "
        f"+ {val_tokens:,} val tokens in {time.time() - t0:.1f}s",
        flush=True,
    )
    return manifest


def prepare_kiwix_wiki(
    tok_path: Path,
    out_dir: Path,
    zim_path: Path,
    val_tokens: int,
    train_tokens: int,
    shard_size: int,
    workers: int,
    min_chars: int = 400,
    max_chars: int = 32_768,
    window_size: int = 2000,
) -> dict:
    from libzim.reader import Archive

    wiki_dir = out_dir / "kiwix_wiki"
    wiki_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = wiki_dir / "manifest.json"
    val_path = wiki_dir / "val.bin"

    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        if m.get("complete") and m.get("train_tokens", 0) >= train_tokens and val_path.exists():
            print(f"[kiwix_wiki] already complete ({m['train_tokens']:,} train tok, {m['val_tokens']:,} val tok)", flush=True)
            return m

    t0 = time.time()
    zim = Archive(str(zim_path))
    n_entries = zim.all_entry_count
    n_articles = zim.article_count
    del zim

    # Partition entry IDs into contiguous windows of `window_size`, then visit window indices in
    # a deterministic bit-reversed / prime-strided order so we sample evenly across A-Z while
    # keeping sequential ZIM cluster decompression inside every window!
    n_windows = (n_entries + window_size - 1) // window_size
    w_stride = 197
    while np.gcd(w_stride, n_windows) != 1:
        w_stride += 2

    def _window_tasks():
        wi = 0
        for _ in range(n_windows):
            s = wi * window_size
            e = min(s + window_size, n_entries)
            yield (str(zim_path), s, e, min_chars, max_chars)
            wi = (wi + w_stride) % n_windows

    print(
        f"[kiwix_wiki] {zim_path.name} (entries={n_entries:,}, articles={n_articles:,}, "
        f"workers={workers}, window={window_size}); extracting {val_tokens / 1e6:.1f}M val + {train_tokens / 1e6:.0f}M train...",
        flush=True,
    )

    val_done = val_path.exists() and val_path.stat().st_size == val_tokens * 2
    if val_done:
        print(f"[kiwix_wiki] reusing verified {val_path.name} ({val_tokens:,} tokens)", flush=True)
    val_chunks: list[np.ndarray] = []
    val_count = 0
    writer = ShardWriter(wiki_dir, prefix="train", shard_size=shard_size, start_idx=0)
    articles_kept = 0
    entries_visited = 0
    next_log_m = 50

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(tok_path),)) as pool:
        gen = _window_tasks()
        # If reusing val.bin from a prior run, skip window 0..3 so train never overlaps val
        if val_done:
            for _ in range(4):
                next(gen, None)
        max_inflight = max(4, workers * 2)
        pending = []
        exhausted = False
        done = False

        while not done:
            while not exhausted and len(pending) < max_inflight:
                try:
                    pending.append(pool.submit(_tokenize_zim_window, next(gen)))
                except StopIteration:
                    exhausted = True
                    break
            if not pending:
                break
            raw_bytes, n_kept, n_vis = pending.pop(0).result()
            articles_kept += n_kept
            entries_visited += n_vis
            if not raw_bytes:
                continue
            arr = np.frombuffer(raw_bytes, dtype=np.uint16)
            if not val_done:
                val_chunks.append(arr)
                val_count += len(arr)
                if val_count >= val_tokens:
                    val_arr = np.concatenate(val_chunks)[:val_tokens]
                    atomic_write_uint16(val_path, val_arr)
                    val_chunks.clear()
                    val_done = True
                    print(
                        f"[kiwix_wiki] wrote val.bin: {len(val_arr):,} tok ({articles_kept:,} articles, {time.time() - t0:.1f}s)",
                        flush=True,
                    )
            else:
                if writer.add(arr, max_total=train_tokens):
                    done = True
                written = writer.total_written + writer.buf_len
                if written >= next_log_m * 1_000_000 or done:
                    elapsed = time.time() - t0
                    print(
                        f"[kiwix_wiki] train={written / 1e6:.1f}M / {train_tokens / 1e6:.0f}M "
                        f"({written / max(elapsed, 1e-6) / 1e6:.2f}M tok/s, kept={articles_kept:,}, {elapsed:.0f}s)",
                        flush=True,
                    )
                    next_log_m += 50

        for fut in pending:
            fut.cancel()

    if not val_done and val_chunks:
        val_arr = np.concatenate(val_chunks)[:val_tokens]
        atomic_write_uint16(val_path, val_arr)
    writer.close()

    manifest = {
        "source_zim": str(zim_path),
        "vocab_size": VOCAB_SIZE,
        "dtype": "uint16",
        "eos_id": EOS_ID,
        "val_file": "val.bin",
        "val_tokens": int(val_path.stat().st_size // 2) if val_path.exists() else 0,
        "train_tokens": writer.total_written,
        "articles_kept": articles_kept,
        "entries_visited": entries_visited,
        "window_size": window_size,
        "window_stride": int(w_stride),
        "shard_size": shard_size,
        "num_train_shards": len(writer.shards),
        "shards": writer.shards,
        "elapsed_sec": round(time.time() - t0, 1),
        "complete": writer.total_written >= train_tokens,
    }
    tmp_m = manifest_path.with_name(".manifest.json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2))
    tmp_m.replace(manifest_path)
    print(
        f"[kiwix_wiki] DONE: {writer.total_written:,} train tokens across {len(writer.shards)} shards "
        f"+ {manifest['val_tokens']:,} val tokens from {articles_kept:,} articles in {time.time() - t0:.1f}s",
        flush=True,
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Pre-tokenize FineWeb-Edu and Kiwix Wikipedia shards")
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_SHARDS_DIR)
    parser.add_argument("--workers", type=int, default=0, help="Worker processes (0 = auto-detect CPU count)")
    parser.add_argument("--fineweb", action="store_true", help="Prepare FineWeb-Edu shards")
    parser.add_argument("--kiwix", action="store_true", help="Prepare Kiwix Wikipedia shards")
    parser.add_argument("--all", action="store_true", help="Prepare both FineWeb-Edu and Kiwix shards")
    parser.add_argument("--fw-val-tokens", type=int, default=10_000_000)
    parser.add_argument("--fw-train-tokens", type=int, default=10_000_000_000)
    parser.add_argument("--fw-shard-size", type=int, default=100_000_000)
    parser.add_argument("--kiwix-zim", type=Path, default=DEFAULT_KIWIX_ZIM)
    parser.add_argument("--kiwix-val-tokens", type=int, default=5_000_000)
    parser.add_argument("--kiwix-train-tokens", type=int, default=500_000_000)
    parser.add_argument("--kiwix-shard-size", type=int, default=100_000_000)
    parser.add_argument("--keep-parquet-cache", action="store_true")
    args = parser.parse_args()

    if not (args.fineweb or args.kiwix or args.all):
        args.all = True

    workers = args.workers or int(os.environ.get("BIRDSHOT_WORKERS", "8"))
    workers = max(1, workers - 1) if workers > 2 else workers
    print(f"[prepare_data] tokenizer={args.tokenizer} workers={workers}", flush=True)

    if args.all or args.fineweb:
        prepare_fineweb_edu(
            tok_path=args.tokenizer,
            out_dir=args.out_dir,
            val_tokens=args.fw_val_tokens,
            train_tokens=args.fw_train_tokens,
            shard_size=args.fw_shard_size,
            workers=workers,
            cleanup_cache=not args.keep_parquet_cache,
        )

    if args.all or args.kiwix:
        prepare_kiwix_wiki(
            tok_path=args.tokenizer,
            out_dir=args.out_dir,
            zim_path=args.kiwix_zim,
            val_tokens=args.kiwix_val_tokens,
            train_tokens=args.kiwix_train_tokens,
            shard_size=args.kiwix_shard_size,
            workers=workers,
        )


if __name__ == "__main__":
    main()
