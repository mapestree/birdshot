"""Python ctypes wrapper and multi-GPU worker pool for Birdshot v4 Blackwell CUDA engines.

Supports both quantization arms (`ternary` and `nvfp4`) behind a unified API:
  - `BirdshotEngine`: single-GPU engine with `<50 ms` pinned-DMA Engram cartridge hot-swap,
    auto Solo/TC kernel dispatch, and in-kernel Greedy / Gumbel-max Temperature sampling.
  - `BirdshotMultiGPUPool`: linear multi-GPU batch splitter across `1..4` CUDA GPUs.
"""

from __future__ import annotations

import ctypes
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIB_DIR = REPO_ROOT / "var"

CORE_MAGIC_TERNARY = b"BSV4TERN"
CORE_MAGIC_NVFP4 = b"BSV4FP4 "


def detect_core_arm(core_path: Path | str) -> str:
    with open(core_path, "rb") as f:
        magic = f.read(8)
    if magic == CORE_MAGIC_TERNARY:
        return "ternary"
    if magic == CORE_MAGIC_NVFP4:
        return "nvfp4"
    raise ValueError(f"Unrecognized Birdshot core magic {magic!r} in {core_path}")


def _load_library(
    arm: str,
    lib_dir: Path = DEFAULT_LIB_DIR,
    lib_path: Optional[Path | str] = None,
) -> tuple[ctypes.CDLL, str]:
    if arm == "ternary":
        resolved = Path(lib_path) if lib_path is not None else (lib_dir / "libbirdshot_ternary.so")
        prefix = "birdshot_ternary"
    elif arm == "nvfp4":
        resolved = Path(lib_path) if lib_path is not None else (lib_dir / "libbirdshot_nvfp4.so")
        prefix = "birdshot_nvfp4"
    else:
        raise ValueError(f"Unknown Birdshot engine arm: {arm!r}")

    if not resolved.exists():
        raise FileNotFoundError(f"Compiled CUDA engine not found: {resolved}. Run `bash csrc/build.sh` first.")

    lib = ctypes.CDLL(str(resolved))

    fn_create = getattr(lib, f"{prefix}_create")
    fn_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    fn_create.restype = ctypes.c_void_p

    fn_swap = getattr(lib, f"{prefix}_swap_engram")
    fn_swap.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    fn_swap.restype = ctypes.c_float

    fn_gen = getattr(lib, f"{prefix}_generate")
    fn_gen.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    fn_gen.restype = ctypes.c_float

    fn_destroy = getattr(lib, f"{prefix}_destroy")
    fn_destroy.argtypes = [ctypes.c_void_p]
    fn_destroy.restype = None

    if arm == "nvfp4" and hasattr(lib, "birdshot_nvfp4_selftest_mma"):
        lib.birdshot_nvfp4_selftest_mma.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.birdshot_nvfp4_selftest_mma.restype = ctypes.c_int

    return lib, prefix


def nvfp4_selftest_mma(device_id: int = 0, verbose: bool = True, lib_dir: Path = DEFAULT_LIB_DIR) -> bool:
    """Run Blackwell sm_120a NVFP4 m16n8k64 hardware MMA self-test on GPU."""
    lib, _ = _load_library("nvfp4", lib_dir=lib_dir)
    rc = int(lib.birdshot_nvfp4_selftest_mma(int(device_id), 1 if verbose else 0))
    return rc == 0


class BirdshotEngine:
    """Single-GPU persistent Blackwell CUDA engine for Birdshot (Ternary or NVFP4)."""

    def __init__(
        self,
        core_path: Path | str,
        cartridge_path: Optional[Path | str] = None,
        max_batch: int = 1024,
        device_id: int = 0,
        lib_dir: Path = DEFAULT_LIB_DIR,
        lib_path: Optional[Path | str] = None,
    ):
        self.core_path = Path(core_path)
        self.cartridge_path = Path(cartridge_path) if cartridge_path else None
        self.max_batch = int(max_batch)
        self.device_id = int(device_id)
        self.arm = detect_core_arm(self.core_path)
        self._lib, self._prefix = _load_library(self.arm, lib_dir=lib_dir, lib_path=lib_path)
        self._fn_create = getattr(self._lib, f"{self._prefix}_create")
        self._fn_swap = getattr(self._lib, f"{self._prefix}_swap_engram")
        self._fn_gen = getattr(self._lib, f"{self._prefix}_generate")
        self._fn_destroy = getattr(self._lib, f"{self._prefix}_destroy")

        cart_b = str(self.cartridge_path).encode("utf-8") if self.cartridge_path else b""
        handle = self._fn_create(str(self.core_path).encode("utf-8"), cart_b, self.max_batch, self.device_id)
        if not handle:
            raise RuntimeError(f"Failed to initialize Birdshot {self.arm} engine from {self.core_path}")
        self._handle: Optional[int] = int(handle)

    def swap_engram(self, cartridge_path: Optional[Path | str]) -> float:
        """Hot-swap the 256.0 MiB INT8 Engram cartridge via pinned DMA. Returns DMA ms."""
        assert self._handle is not None, "Engine is closed"
        self.cartridge_path = Path(cartridge_path) if cartridge_path else None
        cart_b = str(self.cartridge_path).encode("utf-8") if self.cartridge_path else b""
        ms = float(self._fn_swap(ctypes.c_void_p(self._handle), cart_b))
        if ms < 0.0:
            raise RuntimeError(f"Failed to swap Engram cartridge: {cartridge_path}")
        return ms

    def generate(
        self,
        prompts: list[list[int]],
        max_new_tokens: int = 80,
        loops: int = 2,
        engram_on: bool = True,
        stop_token: int = 2,
        rep_penalty: float = 0.0,
        temperature: float = 0.0,
        seed: int = 12345,
        use_tc: Optional[bool] = None,
    ) -> tuple[list[list[int]], float]:
        """Run persistent batched generation on GPU. Returns (list_of_token_id_lists, kernel_ms)."""
        assert self._handle is not None, "Engine is closed"
        batch = len(prompts)
        if batch == 0:
            return [], 0.0
        if batch > self.max_batch:
            raise ValueError(f"batch={batch} exceeds engine max_batch={self.max_batch}")

        max_plen = max(len(p) for p in prompts)
        if max_plen <= 0:
            raise ValueError("All prompts must have at least 1 token")
        if max_plen + max_new_tokens > 1024:
            raise ValueError(f"max_plen ({max_plen}) + max_new_tokens ({max_new_tokens}) > 1024")

        p_arr = np.zeros((batch, max_plen), dtype=np.int32)
        pl_arr = np.empty(batch, dtype=np.int32)
        for i, p in enumerate(prompts):
            pl = len(p)
            p_arr[i, :pl] = p
            pl_arr[i] = pl

        out_arr = np.zeros((batch, max_new_tokens), dtype=np.int32)
        ol_arr = np.zeros(batch, dtype=np.int32)

        tc_flag = (batch >= 128) if use_tc is None else bool(use_tc)
        ms = float(
            self._fn_gen(
                ctypes.c_void_p(self._handle),
                p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                pl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                batch,
                max_plen,
                max_new_tokens,
                int(loops),
                1 if engram_on else 0,
                int(stop_token),
                float(rep_penalty),
                float(temperature),
                int(seed) & 0xFFFFFFFFFFFFFFFF,
                1 if tc_flag else 0,
                out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ol_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            )
        )
        results = [out_arr[i, : int(ol_arr[i])].tolist() for i in range(batch)]
        return results, ms

    def generate_text(
        self,
        prompts: list[str],
        tokenizer,
        **kwargs,
    ) -> tuple[list[str], float]:
        tok_ids = [tokenizer.encode(p).ids for p in prompts]
        out_ids, ms = self.generate(tok_ids, **kwargs)
        return [tokenizer.decode(ids, skip_special_tokens=True) for ids in out_ids], ms

    def close(self) -> None:
        if self._handle is not None:
            self._fn_destroy(ctypes.c_void_p(self._handle))
            self._handle = None

    def __enter__(self) -> "BirdshotEngine":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class BirdshotMultiGPUPool:
    """Data-parallel multi-GPU pool splitting batches linearly across 1..4 CUDA GPUs."""

    def __init__(
        self,
        core_path: Path | str,
        cartridge_path: Optional[Path | str] = None,
        n_gpus: int = 1,
        max_batch_per_gpu: int = 8192,
        lib_dir: Path = DEFAULT_LIB_DIR,
        lib_path: Optional[Path | str] = None,
    ):
        assert n_gpus >= 1, f"n_gpus must be >= 1, got {n_gpus}"
        self.n_gpus = int(n_gpus)
        self.engines = [
            BirdshotEngine(
                core_path=core_path,
                cartridge_path=cartridge_path,
                max_batch=max_batch_per_gpu,
                device_id=dev,
                lib_dir=lib_dir,
                lib_path=lib_path,
            )
            for dev in range(self.n_gpus)
        ]
        self._pool = ThreadPoolExecutor(max_workers=self.n_gpus)

    @property
    def arm(self) -> str:
        return self.engines[0].arm

    def swap_engram(self, cartridge_path: Optional[Path | str]) -> float:
        futs = [self._pool.submit(eng.swap_engram, cartridge_path) for eng in self.engines]
        return max(f.result() for f in futs)

    def generate(
        self,
        prompts: list[list[int]],
        seed: int = 12345,
        **kwargs,
    ) -> tuple[list[list[int]], float]:
        n = len(prompts)
        if n == 0:
            return [], 0.0
        if self.n_gpus == 1 or n < self.n_gpus:
            return self.engines[0].generate(prompts, seed=seed, **kwargs)

        # Partition evenly across GPUs; offset seeds per worker so temperature samples stay independent
        chunks = []
        base = n // self.n_gpus
        rem = n % self.n_gpus
        off = 0
        for g in range(self.n_gpus):
            sz = base + (1 if g < rem else 0)
            chunks.append((g, prompts[off : off + sz]))
            off += sz

        t0 = time.perf_counter()
        futs = [
            self._pool.submit(
                self.engines[g].generate,
                chunk,
                seed=(seed + g * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF,
                **kwargs,
            )
            for g, chunk in chunks
        ]
        merged: list[list[int]] = []
        for f in futs:
            res, _ = f.result()
            merged.extend(res)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return merged, wall_ms

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for eng in self.engines:
            eng.close()

    def __enter__(self) -> "BirdshotMultiGPUPool":
        return self

    def __exit__(self, *args) -> None:
        self.close()
