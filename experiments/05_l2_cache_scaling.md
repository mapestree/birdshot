# Experiment 05: Cache-Targeted Core Scaling (L2 Silicon Cliff, `18.42M` L2-Sweet, & `64 MiB` 100%-L2)

**Hypotheses tested:** **H7** *(Silicon L2 residency knee)*, **H8** *(`18.42M` L2-sweet capability jump)*, and **H9** *(Whole-system 100% L2 `64 MiB` cartridge)*  
**Verdicts:** **H7 Confirmed** · **H8 Confirmed** · **H9 Confirmed**  
**Raw artifacts:** [`phase4_l2_silicon_cliff_nvfp4.json`](../results/phase4_l2_silicon_cliff_nvfp4.json) · [`phase4_stage1e_18.4m_256m_2b.json`](../results/phase4_stage1e_18.4m_256m_2b.json) · [`phase4_stage1e_18.4m_256m_6b.json`](../results/phase4_stage1e_18.4m_256m_6b.json) · [`phase4_stage1f_18.4m_64m_2b.json`](../results/phase4_stage1f_18.4m_64m_2b.json)

---

## 1. What We Tested & Why

Our `4.42M` prototype used only **`2.7 MiB` (`2.8%`)** of an RTX 5090's `96 MiB` L2 cache. Rather than guessing a larger model size blindly, we asked:

1. **H7 (Silicon First):** Where does persistent NVFP4 throughput stay fast as we scale the core from `2.7 MiB` → `64.8 MiB` inside RTX 5090's `96 MiB` L2?
2. **H8 (Core Scaling):** If we train the hardware sweet spot (**`18.42M` NVFP4 = `10.5 MiB` hot L2**, `4.16×` larger than `4.42M`) + `256 MiB` Engram, how much of the gap to our `58M` BF16 teacher does it close?
3. **H9 (Whole-System 100% L2):** What if we shrink the Engram table `4×` (via algebraic modulo hash-folding from `256 → 64 MiB`) so **core (`10.5 MiB`) + entire knowledge table (`64 MiB`) = `74.5 MiB < 96 MiB` L2**?

---

## 2. How We Ran It

- **Stage 0 Silicon Profiler (`csrc/birdshot_nvfp4_l2.cu`, `csrc/bench_l2_cliff.py`):** Compiled parameterized `sm_120a` engines across 6 core geometries (`4.4M → 118.5M`) and 3 Engram sizes (`64M, 256M, 1024M`) and measured real RTX 5090 throughput + pinned-DMA swap latency.
- **Stage 1E (`student_nvfp4_l2_20m_256m`, `2× RTX 5090 DDP`):** Trained `18.42M` NVFP4 (`d=512, ffn=2048, 16Q/4KV, B=6`) + `256 MiB` Engram for `2.0B` diagnostic tokens, then seamlessly continued to **`6.0B` non-repeating tokens** (distilled from Stage-0 `58M` BF16 teacher).
- **Stage 1F (`student_nvfp4_l2_20m_64m`, `2× RTX 5090 DDP`):** Trained identical `18.42M` NVFP4 core + algebraically modulo-hash-folded **`64 MiB` Engram** for `2.0B` tokens.

---

## 3. Results

### A. Verified RTX 5090 `sm_120a` Silicon L2 Cliff (`R=2`, 80 Generated Tokens)

![RTX 5090 L2 Silicon Cliff and 64x Engram Flatness](../docs/figures/fig2_l2_silicon_cliff.svg)

| Config (`d / ffn / H:KV / B`) | Eff. Depth | Hot L2 Core | Engram | Solo `B=1` | Solo `B=170` | Batched TC Peak | DMA Swap |
|---|---:|---:|---:|---:|---:|---:|---:|
| `4.4M` (`256 / 768 / 8:2 / 6`) | 10L | `2.7 MiB` | `256 MiB` | `3,523 tok/s` | `541.5K` | `1.167M tok/s` | `18.91 ms` |
| **`18.4M + 64M` (100% L2!)** | **10L** | **`10.5 MiB`** | **`64 MiB`** | **`1,635 tok/s`** | **`193.9K`** | **`509K tok/s`** | **`4.73 ms`** |
| **`18.4M + 256M` (`512 / 2048 / 16:4 / 6`)** | **10L** | **`10.5 MiB`** | **`256 MiB`** | **`1,635 tok/s`** | **`194.2K`** | **`497K tok/s`** | **`18.91 ms`** |
| `18.4M + 1024M` (`1 GiB`) | 10L | `10.5 MiB` | `1024 MiB` | `1,635 tok/s` | `193.9K` | `509K tok/s` | `75.61 ms` |
| `30.0M` (`768 / 2048 / 24:4 / 6`) | 10L | `17.0 MiB` | `256 MiB` | `887 tok/s` | `119.3K` | `329K tok/s` | `18.91 ms` |
| `52.5M` (`1024 / 2816 / 32:4 / 6`) | 10L | `29.3 MiB` | `256 MiB` | `606 tok/s` | `69.5K` | `236K tok/s` | `18.91 ms` |
| `85.5M` (`1024 / 2816 / 32:4 / 10`) | 18L | `47.1 MiB` | `256 MiB` | `345 tok/s` | `37.4K` | `137K tok/s` | `18.91 ms` |
| `118.5M` (`1024 / 2816 / 32:4 / 14`) | 26L | `64.8 MiB` | `256 MiB` | `241 tok/s` | `25.9K` | `97K tok/s` | `18.91 ms` |

### B. Training Results (`Stage 1E` vs. `Stage 1F` vs. `4.42M` Stage 1B & `58M` Teacher)

| Model | Active Core (Hot L2) | Engram (Swap) | Tokens | FineWeb PPL (`BPB`) | Wiki PPL | SciQ | ARC-E | ARC-C | PIQA | Para BPB (`gap`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1B (`4.42M`) | `4.42M` (`2.7 MiB`) | `256 MiB` (`18.9 ms`) | `6.0B` | `17.47` (`1.068`) | `8.77` | `36.5%` | `34.6%` | `22.6%` | `55.4%` | `1.855` (`+0.009`) |
| **Stage 1F (`100%` L2)** | **`18.42M` (`10.5 MiB`)** | **`64 MiB` (`4.73 ms`)** | `2.0B` | **`15.53` (`1.024`)** | **`8.19`** | **`37.1%`** | **`35.4%`** | `21.9%` | `55.3%` | `1.763` (`-0.036`) |
| Stage 1E (`@ 2.0B`) | `18.42M` (`10.5 MiB`) | `256 MiB` (`18.9 ms`) | `2.0B` | `14.70` (`1.003`) | `7.69` | `38.0%` | `35.7%` | `22.4%` | `55.7%` | `1.664` (`-0.012`) |
| **Stage 1E (`@ 6.0B`)** | **`18.42M` (`10.5 MiB`)** | **`256 MiB` (`18.9 ms`)** | **`6.0B`** | **`13.59` (`0.974`)** | **`7.19`** | **`39.7%`** | **`36.9%`** | **`23.7%`** | **`56.5%`** | **`1.608` (`-0.003`)** |
| *Ref: Stage 0 Teacher* | `57.93M` BF16 (`116 MiB`) | `256 MiB` | `3.0B` | `10.84` (`0.890`) | `6.06` | `42.1%` | `40.2%` | `23.0%` | `59.1%` | `1.374` (`+0.024`) |

---

## 4. What Surprised Us

- **`18.42M` beat `6B`-token `4.42M` in just `2.0B` tokens** (`14.70` vs `17.47`), and by `6.0B` tokens crossed below `1.00 BPB` (`0.974`), closing **59%** of the perplexity gap to our `58M` BF16 teacher in **`1/11th` the core weight bytes** and even edging out the teacher on **ARC-Challenge (`23.7%` vs `23.0%`)**!
- **Shrinking Engram `4×` (`Stage 1F`) actually made the standalone core stronger:** With a smaller `64 MiB` table, the `ENGRAM=OFF` core was forced to learn `-0.58` PPL more on its own (`24.35` vs `24.93` @ `2B`), while still swapping cartridges in **`4.73 ms` (`211 swaps/sec`)**.
- **Engram overhead stayed `<1.6%` all the way to `1.0 GiB`**, which directly motivated Experiment 06!

---

## 5. Key Takeaways

1. **`18.42M` NVFP4 (`d=512, ffn=2048, 16Q/4KV, B=6`) is a warp-aligned L2 sweet spot** (`512` threads = `DIM=512`, `16` warps = `16` heads, `32` lanes = `head_d=32`), giving a huge quality jump while preserving `>500K tok/s` per GPU.
2. **Use a `64 MiB` cartridge when ultra-fast (`<5 ms`) swaps matter**, or scale the cartridge up to `1–4 GiB` when maximum memory recall matters (Experiment 06).
