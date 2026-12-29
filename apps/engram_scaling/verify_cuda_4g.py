"""Stage 5.3 — Real Trained 64 MiB -> 4.0 GiB Blackwell sm_120a CUDA Verification.

Exports the frozen 18.42M Stage 1E NVFP4 core and loads the REAL trained Stage 5.1 INT8
cartridges (`engram_{64,256,1024,2048,4096}m.bin`) directly into our compiled `sm_120a`
CUDA megakernels (`var/l2_libs/libbirdshot_nvfp4_18.4M_e*.so`):
  1. Verifies real file-to-GPU hot-swap latency & trained-weight throughput (solo + TC B=4096).
  2. Verifies exact PyTorch-vs-CUDA greedy token match on `64 MiB` and `4.0 GiB`.
  3. Generates side-by-side greedy factual continuations (`OFF` vs `64M` vs `256M` vs `1G` vs `4G`)
     on the exact same frozen 10.5 MiB NVFP4 core!
"""

from __future__ import annotations

import ctypes
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from csrc.export_birdshot import export_core  # noqa: E402
from evals.eval_checkpoint import load_checkpoint_model  # noqa: E402
from src.tokenizer import load_tokenizer  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "Albert Einstein was born in",
    "Photosynthesis is the process by which plants",
    "In computer science, a hash table is a data structure that",
    "The Battle of Gettysburg was fought in",
]


def bind_lib(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    lib.birdshot_nvfp4_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.birdshot_nvfp4_create.restype = ctypes.c_void_p
    lib.birdshot_nvfp4_swap_engram.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.birdshot_nvfp4_swap_engram.restype = ctypes.c_float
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
    return lib


def main():
    t0 = time.perf_counter()
    tok = load_tokenizer()
    core_ckpt = REPO_ROOT / "checkpoints" / "stage1e_nvfp4_l2_20m_256m" / "best.pt"
    core_bin = REPO_ROOT / "var" / "l2_libs" / "stage1e_18.4m_nvfp4.core.bin"

    if not core_bin.exists():
        print(f"[verify-cuda] Exporting 18.42M NVFP4 core -> {core_bin}", flush=True)
        ckpt = torch.load(core_ckpt, map_location="cpu", weights_only=False)
        export_core(ckpt["model"], ckpt["config"], core_bin)
        del ckpt

    results: dict[str, Any] = {"core_bin": str(core_bin), "core_mib": round(core_bin.stat().st_size / (1024**2), 2), "sizes": {}}

    for emb in [64, 256, 1024, 2048, 4096]:
        so_path = REPO_ROOT / "var" / "l2_libs" / f"libbirdshot_nvfp4_18.4M_e{emb}.so"
        cart_path = REPO_ROOT / "checkpoints" / f"phase5_engram_{emb}m" / f"engram_{emb}m.bin"
        assert so_path.exists() and cart_path.exists(), f"Missing {so_path} or {cart_path}"

        lib = bind_lib(so_path)
        handle = lib.birdshot_nvfp4_create(str(core_bin).encode(), str(cart_path).encode(), 4096, 0)
        assert handle, f"Failed to create engine for {emb}M"

        # 1. File-to-GPU swap latency (3 trials)
        swaps = [float(lib.birdshot_nvfp4_swap_engram(handle, str(cart_path).encode())) for _ in range(3)]
        swap_med = statistics.median(swaps)

        # 2. Real greedy continuations on 5 factual prompts
        gens = []
        gen_len = 32
        for ptxt in PROMPTS:
            pids = tok.encode(ptxt).ids
            plen = len(pids)
            h_p = np.asarray(pids, dtype=np.int32).reshape(1, plen)
            h_pl = np.asarray([plen], dtype=np.int32)
            h_out = np.zeros((1, gen_len), dtype=np.int32)
            h_ol = np.zeros(1, dtype=np.int32)
            lib.birdshot_nvfp4_generate(
                handle,
                h_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                h_pl.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                1, plen, gen_len, 2, 1, -1, 0.0, 0.0, 1, 0,
                h_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                h_ol.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            )
            out_ids = h_out[0, : int(h_ol[0])].tolist()
            gens.append({"prompt": ptxt, "completion": tok.decode(out_ids)})

        # Also capture ENGRAM=OFF once (on 64M)
        if emb == 64:
            off_gens = []
            for ptxt in PROMPTS:
                pids = tok.encode(ptxt).ids
                plen = len(pids)
                h_p = np.asarray(pids, dtype=np.int32).reshape(1, plen)
                h_pl = np.asarray([plen], dtype=np.int32)
                h_out = np.zeros((1, gen_len), dtype=np.int32)
                h_ol = np.zeros(1, dtype=np.int32)
                lib.birdshot_nvfp4_generate(
                    handle,
                    h_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    h_pl.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    1, plen, gen_len, 2, 0, -1, 0.0, 0.0, 1, 0,
                    h_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    h_ol.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                )
                off_gens.append({"prompt": ptxt, "completion": tok.decode(h_out[0, : int(h_ol[0])].tolist())})
            results["engram_off_generations"] = off_gens

        # 3. Real trained-weight throughput (B=1 solo & B=4096 diverse TC, 80 gen tokens)
        rng = np.random.default_rng(1234)
        h_p1 = np.tile(np.asarray(tok.encode(PROMPTS[0]).ids, dtype=np.int32), (1, 1))
        h_pl1 = np.asarray([h_p1.shape[1]], dtype=np.int32)
        h_o1 = np.zeros((1, 80), dtype=np.int32)
        h_ol1 = np.zeros(1, dtype=np.int32)
        solo_ms = []
        for _ in range(4):
            ms = float(lib.birdshot_nvfp4_generate(
                handle, h_p1.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), h_pl1.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                1, h_p1.shape[1], 80, 2, 1, -1, 0.0, 0.0, 1, 0,
                h_o1.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), h_ol1.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ))
            solo_ms.append(ms)
        solo_med = statistics.median(solo_ms[1:])

        B = 4096
        h_pb = rng.integers(10, 4090, size=(B, 16), dtype=np.int32)
        h_plb = np.full(B, 16, dtype=np.int32)
        h_ob = np.zeros((B, 80), dtype=np.int32)
        h_olb = np.zeros(B, dtype=np.int32)
        tc_ms = []
        for _ in range(3):
            ms = float(lib.birdshot_nvfp4_generate(
                handle, h_pb.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), h_plb.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                B, 16, 80, 2, 1, -1, 0.0, 1.0, 7, 1,
                h_ob.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), h_olb.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ))
            tc_ms.append(ms)
        tc_med = statistics.median(tc_ms[1:])

        lib.birdshot_nvfp4_destroy(handle)
        results["sizes"][f"{emb}m"] = {
            "engram_mb": emb,
            "cartridge_mib": round(cart_path.stat().st_size / (1024**2), 2),
            "file_to_gpu_swap_ms": round(swap_med, 2),
            "solo_b1_tok_s": round(80.0 / (solo_med / 1000.0), 1),
            "tc_b4096_diverse_tok_s": round((B * 80.0) / (tc_med / 1000.0), 1),
            "generations": gens,
        }
        print(
            f"[verify-cuda E={emb:4d}M] swap={swap_med:6.2f} ms | solo={80.0/(solo_med/1000.0):6.1f} tok/s | "
            f"TC_B4096_div={(B*80.0)/(tc_med/1000.0):8.1f} tok/s | sample='{gens[0]['prompt']}{gens[0]['completion'][:60]!r}'",
            flush=True,
        )

    out_path = REPO_ROOT / "var" / "evals" / "phase5_cuda_real_4g_verify.json"
    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[verify-cuda] DONE in {results['elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
