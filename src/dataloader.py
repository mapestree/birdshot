"""Deterministic, rank-sharded uint16 memmap shard dataloader for Birdshot.

Key property: global step `s` draws the EXACT same set of `global_batch_seqs` sequences
regardless of `--gpus 1..4` (`world_size`), so 1-GPU and 4-GPU runs share identical
optimization dynamics and resume cleanly even across GPU count changes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class MemmapCorpus:
    """Memory-mapped collection of uint16 `.bin` shards indexed as a flat sequence table."""

    def __init__(self, shard_dir: str | Path, ctx_len: int):
        self.shard_dir = Path(shard_dir)
        self.ctx_len = ctx_len
        manifest_path = self.shard_dir / "manifest.json"
        if manifest_path.exists():
            m = json.loads(manifest_path.read_text())
            files = [self.shard_dir / s["file"] for s in m["shards"]]
        else:
            files = sorted(self.shard_dir.glob("train_*.bin"))
        assert files, f"No train shards found in {self.shard_dir}"

        self.mmaps: list[np.memmap] = [np.memmap(str(f), dtype=np.uint16, mode="r") for f in files]
        self.seqs_per_shard: list[int] = [(len(mm) - 1) // ctx_len for mm in self.mmaps]
        self.cum_seqs = np.cumsum([0] + self.seqs_per_shard)
        self.total_seqs = int(self.cum_seqs[-1])
        self.total_tokens = sum(len(mm) for mm in self.mmaps)
        assert self.total_seqs > 0, f"Corpus {self.shard_dir} has 0 sequences of len {ctx_len}"

    def get_seq(self, seq_idx: int) -> np.ndarray:
        """Return int64 slice of length `ctx_len + 1` for global sequence index `seq_idx`."""
        idx = seq_idx % self.total_seqs
        shard_i = int(np.searchsorted(self.cum_seqs, idx, side="right")) - 1
        local_i = idx - int(self.cum_seqs[shard_i])
        off = local_i * self.ctx_len
        return self.mmaps[shard_i][off : off + self.ctx_len + 1]


class BirdshotBatchSampler:
    """Stateless, step-indexed batch fetcher mixing FineWeb-Edu and optional Kiwix Wikipedia."""

    def __init__(
        self,
        fineweb_dir: str | Path,
        ctx_len: int = 1024,
        kiwix_dir: str | Path | None = None,
        kiwix_mix: float = 0.0,
        seed: int = 1337,
    ):
        self.ctx_len = ctx_len
        self.fineweb = MemmapCorpus(fineweb_dir, ctx_len=ctx_len)
        self.kiwix = MemmapCorpus(kiwix_dir, ctx_len=ctx_len) if (kiwix_dir is not None and kiwix_mix > 0.0) else None
        self.kiwix_thresh = int(round(kiwix_mix * 65536)) if self.kiwix is not None else 0
        self.seed = seed

        # Pick coprime strides for deterministic pseudo-random permutation over each corpus
        self.fw_stride = self._coprime_stride(self.fineweb.total_seqs, 2654435761)
        self.fw_offset = (seed * 1000003) % self.fineweb.total_seqs
        if self.kiwix is not None:
            self.kw_stride = self._coprime_stride(self.kiwix.total_seqs, 2246822519)
            self.kw_offset = (seed * 911382323) % self.kiwix.total_seqs
        else:
            self.kw_stride = 1
            self.kw_offset = 0

    @staticmethod
    def _coprime_stride(n: int, base: int) -> int:
        s = (base % n) | 1
        if s <= 1:
            s = 3
        while np.gcd(s, n) != 1:
            s = (s + 2) % n
            if s == 0:
                s = 1
        return int(s)

    def fetch_microbatch(
        self,
        global_step: int,
        micro_step: int,
        micro_batch_size: int,
        global_batch_seqs: int,
        rank: int = 0,
        world_size: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (x, y) int64 CPU tensors of shape [micro_batch_size, ctx_len]."""
        base_seq = global_step * global_batch_seqs
        start_local = micro_step * micro_batch_size
        buf = np.empty((micro_batch_size, self.ctx_len + 1), dtype=np.int64)

        for i in range(micro_batch_size):
            # Stride across world_size so all ranks partition [0, global_batch_seqs) identically
            g = (start_local + i) * world_size + rank
            sid = base_seq + g
            # Fast hash to choose FineWeb vs Kiwix deterministically per global sequence ID
            h = ((sid * 0x9E3779B1 + self.seed) ^ ((sid * 0x85EBCA77) >> 13)) & 0xFFFF
            if self.kiwix is not None and h < self.kiwix_thresh:
                k_idx = (self.kw_offset + sid * self.kw_stride) % self.kiwix.total_seqs
                buf[i] = self.kiwix.get_seq(k_idx)
            else:
                f_idx = (self.fw_offset + sid * self.fw_stride) % self.fineweb.total_seqs
                buf[i] = self.fineweb.get_seq(f_idx)

        t = torch.from_numpy(buf)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()
