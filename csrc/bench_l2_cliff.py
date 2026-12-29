"""Stage 0 — RTX 5090 Blackwell (sm_120a) L2-Cliff Silicon Profiler for Birdshot NVFP4.

Compiles `csrc/birdshot_nvfp4_l2.cu` across cache-targeted core sizes (2.4 MiB -> 108 MiB hot L2,
crossing right through RTX 5090's 96 MiB L2 wall) and Engram cartridge sizes (64 MiB 100% L2-fit,
256 MiB baseline, 1024 MiB VRAM), then benchmarks Solo (B=1, B=170), Batched TC (B=1024, B=4096,
Engram ON & OFF), and pinned-DMA cartridge hot-swap latency on real RTX 5090 silicon.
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

# (name, dim, ffn, heads, kv_heads, blks, engram_mb)
CONFIGS: list[tuple[str, int, int, int, int, int, int]] = [
    ("4.4M_e256",   256,  768,  8, 2,  6,  256),
    ("18.4M_e64",   512, 2048, 16, 4,  6,   64),
    ("18.4M_e256",  512, 2048, 16, 4,  6,  256),
    ("18.4M_e1024", 512, 2048, 16, 4,  6, 1024),
    ("30.0M_e256",  768, 2048, 24, 4,  6,  256),
    ("52.5M_e256", 1024, 2816, 32, 4,  6,  256),
    ("85.5M_e256", 1024, 2816, 32, 4, 10,  256),
    ("118.5M_e256",1024, 2816, 32, 4, 14,  256),
    ("168.0M_e256",1024, 2816, 32, 4, 20,  256),
    ("201.0M_e256",1024, 2816, 32, 4, 24,  256),
]


def compile_one(spec: tuple[str, int, int, int, int, int, int], force: bool = False) -> tuple[str, Path]:
    name, dim, ffn, heads, kv_heads, blks, emb = spec
    OUT_LIB_DIR.mkdir(parents=True, exist_ok=True)
    so_path = OUT_LIB_DIR / f"libbirdshot_nvfp4_{name}.so"
    if so_path.exists() and not force and so_path.stat().st_mtime >= CU_SRC.stat().st_mtime:
        return name, so_path
    cmd = [
        shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc", "-O3", "-std=c++20", "--use_fast_math",
        "-gencode", "arch=compute_120a,code=sm_120a",
        "--shared", "-Xcompiler", "-fPIC",
        f"-I{REPO_ROOT / 'csrc'}",
        f"-DBS_DIM={dim}",
        f"-DBS_FFN={ffn}",
        f"-DBS_HEADS={heads}",
        f"-DBS_KV_HEADS={kv_heads}",
        f"-DBS_BLKS={blks}",
        f"-DBS_ENGRAM_MB={emb}",
        str(CU_SRC),
        "-o", str(so_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"nvcc failed for {name}:\n{res.stderr}\n{res.stdout}")
    return name, so_path


def bench_one(spec: tuple[str, int, int, int, int, int, int], so_path: Path, gen_tokens: int = 80, loops: int = 2) -> dict[str, Any]:
    name, dim, ffn, heads, kv_heads, blks, emb = spec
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
    solo_smem, tc_smem, core_struct_bytes = int(geom[6]), int(geom[7]), int(geom[8])
    # Subtract fp32 tok_emb (only 1 row read per token) to get true hot L2 core bytes
    hot_l2_mb = (core_struct_bytes - 4096 * dim * 4) / (1024**2)

    # SeqState grows with blks/dim; cap max_batch so VRAM stays well below 28 GB on 32 GB card
    max_b = 4096 if blks <= 14 else 2048
    handle = lib.birdshot_nvfp4_create_random(max_b, 0)
    assert handle, f"Failed to initialize {name}"

    def _run(batch: int, use_tc: int, engram_on: int, trials: int = 3) -> dict[str, float]:
        plen = 16
        h_prompts = np.tile(np.arange(10, 10 + plen, dtype=np.int32), (batch, 1))
        h_plens = np.full(batch, plen, dtype=np.int32)
        h_out = np.zeros((batch, gen_tokens), dtype=np.int32)
        h_olens = np.zeros(batch, dtype=np.int32)
        # Warmup
        lib.birdshot_nvfp4_generate(
            handle,
            h_prompts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            h_plens.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            batch, plen, gen_tokens, loops, engram_on, -1, 0.0, 0.0, 1, use_tc,
            h_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            h_olens.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        )
        ms_list = []
        for t in range(trials):
            ms = float(lib.birdshot_nvfp4_generate(
                handle,
                h_prompts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                h_plens.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                batch, plen, gen_tokens, loops, engram_on, -1, 0.0, 0.0, 2 + t, use_tc,
                h_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                h_olens.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ))
            ms_list.append(ms)
        med = statistics.median(ms_list)
        tok_s = (batch * gen_tokens) / (med / 1000.0)
        return {"median_ms": round(med, 3), "tok_per_s": round(tok_s, 1)}

    solo_b1 = _run(1, 0, 1, trials=5)
    solo_b1_off = _run(1, 0, 0, trials=3)
    solo_b170 = _run(170, 0, 1, trials=3)
    tc_b1024 = _run(1024, 1, 1, trials=3)
    tc_bmax = _run(max_b, 1, 1, trials=3)
    tc_bmax_off = _run(max_b, 1, 0, trials=3)

    # Benchmark pinned-DMA hot-swap (5 trials after 1 warmup)
    lib.birdshot_nvfp4_bench_swap_dma(handle)
    swaps = [round(float(lib.birdshot_nvfp4_bench_swap_dma(handle)), 3) for _ in range(5)]

    lib.birdshot_nvfp4_destroy(handle)

    eff_layers = 2 + loops * (blks - 2)
    row = {
        "name": name,
        "dim": dim, "ffn": ffn, "heads": heads, "kv_heads": kv_heads, "blks": blks,
        "eff_layers": eff_layers, "engram_mb": emb,
        "hot_l2_core_mb": round(hot_l2_mb, 2),
        "total_core_plus_engram_mb": round(hot_l2_mb + emb, 2),
        "solo_smem_bytes": solo_smem, "tc_smem_bytes": tc_smem,
        "solo_b1_on": solo_b1,
        "solo_b1_off": solo_b1_off,
        "solo_b170_on": solo_b170,
        "tc_b1024_on": tc_b1024,
        "tc_peak_batch": max_b,
        "tc_peak_on": tc_bmax,
        "tc_peak_off": tc_bmax_off,
        "swap_dma_median_ms": round(statistics.median(swaps), 3),
        "swap_dma_trials_ms": swaps,
    }
    print(
        f"  [{name:12s}] L={eff_layers:2d} | hotL2={hot_l2_mb:5.1f} MiB + E={emb:4d} MiB | "
        f"Solo B=1: {solo_b1['tok_per_s']:7.1f} tok/s (OFF {solo_b1_off['tok_per_s']:7.1f}) | "
        f"B=170: {solo_b170['tok_per_s']/1e3:6.1f}K | "
        f"TC B={max_b}: {tc_bmax['tok_per_s']/1e6:5.3f}M (OFF {tc_bmax_off['tok_per_s']/1e6:5.3f}M) | "
        f"swap={row['swap_dma_median_ms']:5.2f} ms",
        flush=True,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description="Stage 0 Blackwell NVFP4 L2-Cliff Silicon Profiler")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--force-compile", action="store_true")
    parser.add_argument("--single", type=str, default=None, help="Run a single config in this process and emit JSON")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "var" / "evals" / "stage0_l2_cliff_nvfp4.json")
    args = parser.parse_args()

    if args.single is not None:
        spec = next(c for c in CONFIGS if c[0] == args.single)
        so_path = OUT_LIB_DIR / f"libbirdshot_nvfp4_{spec[0]}.so"
        row = bench_one(spec, so_path)
        print("JSON_ROW:" + json.dumps(row), flush=True)
        return

    t0 = time.perf_counter()
    print(f"[l2-cliff] Compiling {len(CONFIGS)} sm_120a NVFP4 kernels in parallel...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(compile_one, c, args.force_compile) for c in CONFIGS]
        libs = dict(f.result() for f in futs)
    print(f"[l2-cliff] All {len(libs)} kernels compiled cleanly in {time.perf_counter() - t0:.1f}s!", flush=True)
    if args.compile_only:
        return

    rows = []
    print("[l2-cliff] Benchmarking on RTX 5090 silicon (subprocess-isolated per .so, loops=2, gen_tokens=80)...", flush=True)
    for spec in CONFIGS:
        res = subprocess.run(
            [sys.executable, __file__, "--single", spec[0]],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            print(f"  [{spec[0]:12s}] FAILED (rc={res.returncode}): {res.stderr.strip()[-300:]}", flush=True)
            continue
        for line in res.stdout.splitlines():
            if line.startswith("JSON_ROW:"):
                rows.append(json.loads(line[len("JSON_ROW:"):]))
            else:
                print(line, flush=True)

    report = {
        "gpu_target": "RTX 5090 sm_120a (96 MiB L2)",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[l2-cliff] Saved {args.out_json} ({len(rows)}/{len(CONFIGS)} configs) in {report['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
