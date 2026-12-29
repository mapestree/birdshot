# Experiment 02: Blackwell (`sm_120a`) Persistent CUDA Megakernels

**Hypothesis tested:** **H4** *(v4 persistent Blackwell CUDA sustains `≥3,000 tok/s` solo and `≥1.0M tok/s` batched on 1× RTX 5090, scaling across GPUs)*  
**Verdict:** **H4 Confirmed** *(exceeded targets by >2×)*  
**Raw artifacts:** [`phase2_cuda_ternary_bench.json`](../results/phase2_cuda_ternary_bench.json) · [`phase2_cuda_nvfp4_bench.json`](../results/phase2_cuda_nvfp4_bench.json) · [`phase2_cuda_2gpu_scale.json`](../results/phase2_cuda_2gpu_scale.json)

---

## 1. What We Tested & Why

PyTorch eager execution launches dozens of tiny GPU kernels per generated token. For a `4.42M` model, Python dispatch and kernel launch overhead dominate runtime by `100×` — hiding the whole point of fitting the model inside L2 cache.

We built two zero-dependency persistent Blackwell CUDA megakernels (`v4-ternary` and `v4-nvfp4`) that execute the **entire autoregressive generation loop** (all 10 effective layers, 12-head Engram lookup, YOCO INT8 KV cache, and in-kernel Gumbel-Max sampling) in a single persistent launch, and measured real RTX 5090 speed from `B=1` up to `B=21,760` across 1 and 2 GPUs.

---

## 2. How We Ran It

- **Ternary engine ([`csrc/birdshot_ternary.cu`](../csrc/birdshot_ternary.cu)):** Compiled for `sm_120`, packing `{-1, 0, +1}` into 2-bit bitplanes with `__dp4a` (solo) and `m16n8k32` INT8 Tensor Cores (batched `64 seqs/CTA`).
- **NVFP4 engine ([`csrc/birdshot_nvfp4.cu`](../csrc/birdshot_nvfp4.cu)):** Compiled for `sm_120a`, using Blackwell's native FP4 Tensor Core instruction (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`). First verified bit-exact parity via an on-GPU MMA self-test against a reference FP32 matmul (**`0.000000e+00`** max error).
- **Hot-swap benchmark:** Timed pinned host-memory `cudaMemcpyAsync` of full `256.0 MiB` INT8 Engram cartridges without reloading core weights.
- **Code:** [`csrc/build.sh`](../csrc/build.sh), [`csrc/bench_v4.py`](../csrc/bench_v4.py), [`csrc/engine.py`](../csrc/engine.py).

---

## 3. Results

| Engine (`4.42M` Core + `256 MiB` Engram, `R=2`, 80 gen tokens) | Solo `B=1` | Solo `B=170` (1 CTA/SM) | Batched TC `B=10,880` (1 GPU) | 2-GPU Pool (`B=21,760`) | `256 MiB` Swap |
|---|---:|---:|---:|---:|---:|
| **`v4-ternary` (`sm_120`)** | **`7,363 tok/s`** | **`1,110,842 tok/s`** | **`2,139,216 tok/s`** | **`3,474,996 tok/s`** | `19.07 ms` |
| **`v4-nvfp4` (`sm_120a` FP4 TC)** | **`5,070 tok/s`** | `692,051 tok/s` | **`2,092,965 tok/s`** | **`3,390,713 tok/s`** | **`18.95 ms`** |

---

## 4. What Surprised Us

- **The SM-saturation dispatch rule (`B ≈ 170/GPU`):** Initially we assumed Tensor Cores should take over around `B = 32` or `B = 64`. Benchmarking the full batch ladder exposed a `~2×` throughput dip if you dispatch Tensor Cores too early! Because an RTX 5090 has **170 Streaming Multiprocessors**, running 1 Solo CTA per SM scales nearly linearly from `B = 1` all the way to **`B = 170` (`1.11M tok/s`)** — whereas a `64 seq/CTA` Tensor Core kernel at `B = 128` only wakes up 2 of 170 SMs. Switching from Solo → TC at `B > 170` gave a smooth monotonic ramp to `2.14M tok/s`.
- **Solo vs. Batched split between Ternary and NVFP4:** Ternary won `B = 1` solo (`7.36K` vs. `5.07K`) because 2-bit weights are half the bytes of 4.5-bit NVFP4, while at large batch sizes Blackwell's native `m16n8k64` FP4 Tensor Cores closed the gap completely (`2.09M` vs. `2.14M`).

---

## 5. Key Takeaways

1. **L2-resident micro-LMs hit >2 million tok/s on a single consumer GPU** — roughly `10,000×–15,000×` more tokens per second than a 30B model.
2. **Dispatch Solo vs. Tensor Core kernels at the SM count (`B ≈ 170` per RTX 5090)**, not at `B = 32`.
3. **Full `256 MiB` knowledge cartridge hot-swaps take `18.95 ms` (`~53 swaps/sec`)** with zero core reload.
