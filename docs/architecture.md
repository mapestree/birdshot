# Birdshot Architecture Primer

This document bridges the plain-English overview in the main [README](../README.md) and the PyTorch/CUDA implementation in [`src/model.py`](../src/model.py) and [`csrc/`](../csrc/).

---

## 1. Why Standard LLMs Hit a Memory Wall

When a standard LLM generates one token, it has to read **every single parameter** from GPU main memory (VRAM / HBM / GDDR7) into the compute cores. Even on an RTX 5090 (`1,792 GB/s` memory bandwidth), reading a 30 GB model takes ~17 milliseconds per token — capping solo generation around ~60 tokens/sec regardless of how fast the math units are.

Inside the same GPU, however, sits a **96 MiB L2 cache** that is orders of magnitude faster and closer to the compute cores. If an entire model fits comfortably inside that 96 MiB L2 cache, memory bandwidth stops being the bottleneck.

---

## 2. Birdshot's Split-Brain Design

Birdshot separates **reasoning** (which needs matrix math on every token) from **memorized world/domain patterns** (which only need sparse lookups):

### Part A: The L2-Resident Looped Core (`src/model.py`)
Instead of stacking 10–12 distinct transformer layers, Birdshot uses a **6-block Looped YOCO (You Only Cache Once)** transformer:
1. **Prelude (`B0`):** Processes input embeddings, computes and caches the first KV pair (`KV_0`), and receives the first Engram memory injection.
2. **Looped Core (`B1 → B2 → B3 → B4`, repeated `R = 2` times):**
   - On loop `r = 0`, `B2` writes a second KV cache (`KV_1`) and receives the second Engram injection.
   - On loop `r = 1` (and `B1, B3, B4` on every loop), blocks **reuse** `KV_0` or `KV_1` rather than allocating new KV caches — keeping per-sequence KV memory tiny enough to fit thousands of parallel sequences in flight.
   - Each loop blends its residual update via a learned gate `beta` and per-loop normalization/scaling.
3. **Coda (`B5`):** Final refinement block reusing `KV_1`, followed by a tied 4,096-token output head.

Key micro-architectural choices:
- **Custom 4,096-vocab ByteLevel BPE (`data/tokenizer/`):** Splits digits `0..9` individually for exact carry-chain arithmetic and keeps the tied embedding/LM head tiny (~256 KiB–1 MiB) inside L2.
- **ReLU² FFN + SubLN + Depthwise Causal `Canon` Convs:** High sparsity and training stability under aggressive 4-bit and ternary quantization.
- **Two Core Sizes Tested:**
  - **`4.42M` Prototype:** `d=256, ffn=768, 8Q/2KV (hd=32), 6 blocks` — **`2.7 MiB`** hot L2 (`2.8%` of RTX 5090 L2) → `5,070` solo / `2.09M` batched tok/s.
  - **`18.42M` L2-Sweet Champion:** `d=512, ffn=2048, 16Q/4KV (hd=32), 6 blocks` — **`10.5 MiB`** hot L2 (`10.9%` of RTX 5090 L2) → `1,635` solo / `509K` batched tok/s.

### Part B: Quantization — BitNet b1.58 Ternary vs. Blackwell NVFP4 (`src/quant.py`)
- **BitNet b1.58 Ternary:** Weights quantized to `{-1, 0, +1}` via absmean STE (`~1.585 bits/weight`).
- **Blackwell NVFP4 (`W4A4`):** Weights and activations quantized to `E2M1` 4-bit floats with **per-16-element `UE4M3` micro-scales** and an FP32 tensor scale (`4.5 bits/weight`), matching Blackwell's native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` Tensor Core instruction bit-for-bit.

### Part C: The O(1) Hot-Swappable Engram Memory Table
For every token position `t`, Birdshot computes **12 deterministic hashes** over local exact bigrams, canonicalized multi-lag n-grams (case/whitespace-normalized via `engram_luts.json`), and long-range word-start anchors.

- Each hash indexes into one of 12 power-of-two sub-tables storing **64-dim INT8 vectors** (`[-127, +127]` mapped to `[-1, +1]` with 12 learned FP32 head scales).
- Total memory read per token: **`12 × 64 = 768 bytes`** — completely independent of whether the full table is `64 MiB` (`1.05M` rows) or **`4.0 GiB` (`67.1M` rows = `4.30B` parameters)**!
- During pretraining, `15%` random **Engram knockout** forces the core to stay coherent even when memory is disabled (`ENGRAM=OFF`).
- At runtime, swapping a cartridge is a single pinned-memory PCIe DMA copy into the table buffer (`4.75 ms` for `64 MiB`, `18.9 ms` for `256 MiB`, `75.8 ms` for `1.0 GiB`, `302.7 ms` for `4.0 GiB`) — zero core weights reload.

---

## 3. Persistent Blackwell CUDA Execution (`csrc/`)

Rather than launching dozens of tiny PyTorch/cuBLAS kernels per token (where Python and kernel-launch overhead dwarf the actual math), Birdshot compiles the entire autoregressive generation loop into **two persistent CUDA megakernels**:
1. **Solo Kernel (1 CTA per sequence, `512` threads):** Keeps activations, projections, and YOCO KV caches in SM shared memory (`smem`) and streams L2-resident core weights directly into registers. Scales cleanly across all 170 SMs on an RTX 5090 up to `B ≈ 170`.
2. **Batched Tensor Core Kernel (`64` sequences/CTA, `256` threads):** Tiles 64 concurrent sequences into Blackwell `m16n8k64` FP4 (or `m16n8k32` INT8) Tensor Core MMA operations with in-kernel Gumbel-Max sampling — sustaining `2.1M tok/s` (`4.4M`) and `509K tok/s` (`18.4M`) on a single GPU.

---

## 4. Glossary for Non-Specialists

- **Perplexity (PPL):** How "surprised" a language model is by unseen text. Lower is better (`1.0` = perfect certainty; `13–14` PPL on web text is coherent, topical prose; `30+` is choppy).
- **BPB (Bits Per Byte):** Length- and tokenizer-independent compression measure (`NLL / (chars_per_token × ln 2)`). Crossing below `1.00 BPB` means the model compresses unseen English to less than 1 bit per character.
- **L2 Cache:** Ultra-fast on-chip SRAM inside the GPU (`96 MiB` on RTX 5090), sitting between compute cores and the 32 GB main GDDR7 VRAM.
- **Sparse Proximal MAP-SGD:** Our tiny-corpus sculpting optimizer (Experiment 04). Unlike Adam, it updates only touched hash slots in direct proportion to word frequency while gently pulling weights toward the base table — preventing rare 1-off nouns from overpowering common writing habits.
