"""Stage 5.0 — Blackwell (sm_120a) Multi-GB Engram Silicon Profiler (64 MiB -> 4 GiB).

Tests Hypothesis H10 on real RTX 5090 hardware for our 18.42M L2-sweet NVFP4 core
(d=512, ffn=2048, 16Q/4KV, B=6, 10.5 MiB hot L2) across 5 Engram cartridge sizes:
  64 MiB | 256 MiB | 1024 MiB (1 GiB) | 2048 MiB (2 GiB) | 4096 MiB (4 GiB)

Crucially benchmarks BOTH:
  1. Shared-prompt (temp=0.0): Best-of-N / high L2 locality regime
  2. Diverse-prompt (unique random prompts + temp=1.0): worst-case random GDDR7 gather
     across the entire 64 MiB -> 4 GiB table (exposing real L2->GDDR7 bandwidth limits!)
Plus pinned-DMA hot-swap latency across all 5 cartridge sizes.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CU_SRC = REPO_ROOT / "csrc" / "birdshot_nvfp4_l2.cu"
OUT_LIB_DIR = REPO_ROOT / "var" / "l2_libs"

ENGRAM_SIZES_MB: list[int] = [64, 256, 1024, 2048, 4096]


def compile_engram_lib(emb: int, force: bool = False) -> tuple[int, Path]:
    OUT_LIB_DIR.mkdir(parents=True, exist_ok=True)
    so_path = OUT_LIB_DIR / f"libbirdshot_nvfp4_18.4M_e{emb}.so"
    if so_path.exists() and not force and so_path.stat().st_mtime >= CU_SRC.stat().st_mtime:
        return emb, so_path
    cmd = [
        shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc", "-O3", "-std=c++20", "--use_fast_math",
        "-gencode", "arch=compute_120a,code=sm_120a",
        "--shared", "-Xcompiler", "-fPIC",
        f"-I{REPO_ROOT / 'csrc'}",
        "-DBS_DIM=512",
        "-DBS_FFN=2048",
        "-DBS_HEADS=16",
        "-DBS_KV_HEADS=4",
        "-DBS_BLKS=6",
        f"-DBS_ENGRAM_MB={emb}",
        str(CU_SRC),
        "-o", str(so_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"nvcc failed for e{emb}:\n{res.stderr}\n{res.stdout}")
    return emb, so_path


def bench_one(emb: int, so_path: Path, gen_tokens: int = 80, loops: int = 2) -> dict[str, Any]:
    lib = ctypes.CDLL(str(so_path))
    lib.birdshot_nvfp4_geom.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.birdshot_nvfp4_create_random.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.birdshot_nvfp4_create_random.restype = ctypes.c_void_p
    lib.birdshot_nvfp4_bench_swap_dma.argtypes = [ctypes.c_void_p]
    lib.birdshot_nvfp4_bench_swap_dma.restype = ctypes.c_float
    lib.birdshot_nvfp4_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_float, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.birdshot_nvfp4_generate.restype = ctypes.c_float
    lib.birdshot_nvfp4_destroy.argtypes = [ctypes.c_void_p]

    geom = (ctypes.c_int * 9)()
    lib.birdshot_nvfp4_geom(geom)
    hot_l2_mb = (int(geom[8]) - 4096 * 512 * 4) / (1024**2)

    max_b = 4096
    handle = lib.birdshot_nvfp4_create_random(max_b, 0)
    assert handle, f"Failed to create random engine for e{emb}"

    rng = np.random.default_rng(20261229)

    def _run(batch: int, use_tc: int, engram_on: int, diverse: bool, trials: int = 3) -> dict[str, float]:
        plen = 16
        if diverse:
            h_prompts = rng.integers(10, 4090, size=(batch, plen), dtype=np.int32)
            temp = 1.0
        else:
            h_prompts = np.tile(np.arange(10, 10 + plen, dtype=np.int32), (batch, 1))
            temp = 0.0
        h_plens = np.full(batch, plen, dtype=np.int32)
        h_out = np.zeros((batch, gen_tokens), dtype=np.int32)
        h_olens = np.zeros(batch, dtype=np.int32)

        # Warmup
        lib.birdshot_nvfp4_generate(
            handle,
            h_prompts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            h_plens.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            batch, plen, gen_tokens, loops, engram_on, -1, 0.0, temp, 1, use_tc,
            h_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            h_olens.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        )
        ms_list = []
        for t in range(trials):
            ms = float(lib.birdshot_nvfp4_generate(
                handle,
                h_prompts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                h_plens.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                batch, plen, gen_tokens, loops, engram_on, -1, 0.0, temp, 100 + t, use_tc,
                h_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                h_olens.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ))
            ms_list.append(ms)
        med = statistics.median(ms_list)
        tok_s = (batch * gen_tokens) / (med / 1000.0)
        return {"median_ms": round(med, 3), "tok_per_s": round(tok_s, 1)}

    solo_b1_shared  = _run(1,    0, 1, diverse=False, trials=5)
    solo_b1_diverse = _run(1,    0, 1, diverse=True,  trials=5)
    solo_b1_off     = _run(1,    0, 0, diverse=True,  trials=3)
    solo_b170_div   = _run(170,  0, 1, diverse=True,  trials=3)
    tc_b4096_shared = _run(4096, 1, 1, diverse=False, trials=3)
    tc_b4096_div    = _run(4096, 1, 1, diverse=True,  trials=3)
    tc_b4096_off    = _run(4096, 1, 0, diverse=True,  trials=3)

    # DMA hot-swap benchmark (1 warmup + 3 trials; skip huge 4 GiB pinned host alloc if slow? 4 GiB fits in 24G RAM easily!)
    lib.birdshot_nvfp4_bench_swap_dma(handle)
    swaps = [round(float(lib.birdshot_nvfp4_bench_swap_dma(handle)), 3) for _ in range(3)]
    lib.birdshot_nvfp4_destroy(handle)

    row = {
        "engram_mb": emb,
        "engram_rows": emb * 16384,
        "engram_params_m": round(emb * 16384 * 64 / 1e6, 2),
        "hot_l2_core_mb": round(hot_l2_mb, 2),
        "solo_b1_shared": solo_b1_shared,
        "solo_b1_diverse": solo_b1_diverse,
        "solo_b1_off": solo_b1_off,
        "solo_b170_diverse": solo_b170_div,
        "tc_b4096_shared": tc_b4096_shared,
        "tc_b4096_diverse": tc_b4096_div,
        "tc_b4096_off": tc_b4096_off,
        "swap_dma_median_ms": round(statistics.median(swaps), 3),
        "swap_dma_gb_s": round((emb / 1024.0) / (statistics.median(swaps) / 1000.0), 2),
        "swap_dma_trials_ms": swaps,
    }
    print(
        f"  [E={emb:4d} MiB ({row['engram_params_m']:6.1f}M)] "
        f"Solo B=1 div={solo_b1_diverse['tok_per_s']:7.1f} (OFF {solo_b1_off['tok_per_s']:7.1f}) | "
        f"B=170 div={solo_b170_div['tok_per_s']/1e3:6.1f}K | "
        f"TC B=4096 shared={tc_b4096_shared['tok_per_s']/1e3:6.1f}K div={tc_b4096_div['tok_per_s']/1e3:6.1f}K (OFF {tc_b4096_off['tok_per_s']/1e3:6.1f}K) | "
        f"swap={row['swap_dma_median_ms']:6.2f} ms ({row['swap_dma_gb_s']:.1f} GB/s)",
        flush=True,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description="Stage 5.0 Multi-GB Engram Blackwell Silicon Benchmark")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--force-compile", action="store_true")
    parser.add_argument("--single", type=int, default=None)
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "var" / "evals" / "phase5_engram_silicon_64m_to_4g.json")
    args = parser.parse_args()

    if args.single is not None:
        so_path = OUT_LIB_DIR / f"libbirdshot_nvfp4_18.4M_e{args.single}.so"
        row = bench_one(args.single, so_path)
        print("JSON_ROW:" + json.dumps(row), flush=True)
        return

    t0 = time.perf_counter()
    print(f"[stage5.0] Compiling {len(ENGRAM_SIZES_MB)} sm_120a 18.4M NVFP4 kernels (64M..4G)...", flush=True)
    with ThreadPoolExecutor(max_workers=5) as ex:
        libs = dict(ex.submit(compile_engram_lib, emb, args.force_compile).result() for emb in ENGRAM_SIZES_MB)
    print(f"[stage5.0] Ready ({len(libs)} libs) in {time.perf_counter() - t0:.1f}s", flush=True)
    if args.compile_only:
        return

    rows = []
    print("[stage5.0] Benchmarking on RTX 5090 (shared vs worst-case diverse random prompts)...", flush=True)
    for emb in ENGRAM_SIZES_MB:
        res = subprocess.run([sys.executable, __file__, "--single", str(emb)], capture_output=True, text=True)
        if res.returncode != 0:
            print(f"  [E={emb:4d} MiB] FAILED rc={res.returncode}: {res.stderr.strip()[-300:]}", flush=True)
            continue
        for line in res.stdout.splitlines():
            if line.startswith("JSON_ROW:"):
                rows.append(json.loads(line[len("JSON_ROW:"):]))
            else:
                print(line, flush=True)

    report = {
        "core": "18.42M NVFP4 (d=512, ffn=2048, 16Q/4KV, B=6, R=2)",
        "gpu_target": "RTX 5090 sm_120a (96 MiB L2, 1,792 GB/s GDDR7)",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[stage5.0] Saved {args.out_json} ({len(rows)}/{len(ENGRAM_SIZES_MB)} sizes) in {report['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
