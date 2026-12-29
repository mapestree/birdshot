# Birdshot Tooling & Quickstart Guide

> **Track A (Tooling):** This guide is for developers who want to install Birdshot, compile the Blackwell CUDA engines, train or fine-tune models, sculpt/compose Engram cartridges, or run evaluations — without reading the research reports first.
>
> Looking for the experimental story and results instead? Head to [`experiments/README.md`](../../experiments/README.md).

---

## 1. Requirements & Installation

- **OS:** Linux x86_64
- **Python:** 3.12 (managed via [`uv`](https://docs.astral.sh/uv/))
- **PyTorch / CUDA:** PyTorch `>= 2.10` with CUDA 13.x
- **Hardware:**
  - PyTorch training, cartridge sculpting, Cartridge Algebra, Federalist stylometry, and evaluations run on **any modern NVIDIA CUDA GPU** (single GPU or multi-GPU via `torchrun`).
  - Native `v4` persistent FP4 CUDA megakernels (`sm_120a`) require an **NVIDIA Blackwell GPU** (e.g., RTX 5090 / B200) and `nvcc` 13.1+.

```bash
# Install exact Python dependencies
uv sync

# Run unit & binary export tests
uv run pytest tests/
```

---

## 2. Building & Benchmarking the Blackwell CUDA Engines

All persistent CUDA megakernels live in [`csrc/`](../../csrc/):
- `csrc/birdshot_ternary.cu` — `4.42M` BitNet b1.58 ternary (`sm_120`)
- `csrc/birdshot_nvfp4.cu` — `4.42M` native Blackwell NVFP4 (`sm_120a m16n8k64`)
- `csrc/birdshot_nvfp4_l2.cu` — compile-time parameterized NVFP4 engine supporting any L2 core geometry (`4.4M → 118.5M`) and Engram size (`64 MiB → 4.0 GiB`)

```bash
# Build v4 Ternary & NVFP4 shared libraries
bash csrc/build.sh

# Benchmark solo & batched throughput + cartridge hot-swap latency
uv run python csrc/bench_v4.py

# Profile the L2 cache cliff across 2.7 -> 64.8 MiB hot L2 core sizes
uv run python csrc/bench_l2_cliff.py

# Profile worst-case diverse-prompt throughput across 64 MiB -> 4.0 GiB Engram
uv run python csrc/bench_engram_scaling.py
```

---

## 3. Preparing Training Shards

Birdshot ships with its trained **4,096-vocab ByteLevel BPE tokenizer** and **canonical Engram lookup tables** already prebuilt in [`data/tokenizer/`](../../data/tokenizer/).

```bash
# Stream FineWeb-Edu into uint16 memmap shards (data/shards/fineweb_edu/)
uv run python src/prepare_data.py --fineweb --fineweb-train-tokens 2000000000

# Optional: extract Wikipedia shards from a local Kiwix .zim archive
uv run python src/prepare_data.py --kiwix --kiwix-zim /path/to/wikipedia_en_all_maxi.zim

# Optional: prepare SmolTalk + arithmetic + abstention SFT shards (data/sft/)
uv run python src/prepare_sft.py
```

---

## 4. Training & Evaluating Models

### Pretraining (`src/train.py`)
Global batch size (`524,288` tokens/step) stays automatically constant across GPU counts via gradient accumulation.

Available model variants (`--variant`):
- `teacher_60m_engram` — `57.93M` dense BF16 teacher + `256 MiB` Engram
- `student_ternary` — `4.42M` BitNet b1.58 ternary + `256 MiB` Engram
- `student_nvfp4` — `4.42M` Blackwell NVFP4 + `256 MiB` Engram
- `student_ternary_no_engram` / `student_nvfp4_no_engram` — `4.29M` no-Engram controls
- `student_ternary_bitmatched` — `11.87M` weight-bit-matched ternary control
- `student_nvfp4_l2_20m_256m` — **`18.42M` L2-sweet NVFP4 + `256 MiB` Engram** *(recommended)*
- `student_nvfp4_l2_20m_64m` — **`18.42M` L2-all-in NVFP4 + `64 MiB` Engram** (`4.73 ms` swaps)

```bash
# Single GPU
uv run python src/train.py \
  --variant student_nvfp4_l2_20m_256m \
  --run-dir checkpoints/stage1e_nvfp4_18m \
  --tokens 6000000000

# Multi-GPU DDP (e.g., 2 GPUs)
torchrun --nproc_per_node=2 src/train.py \
  --variant student_nvfp4_l2_20m_256m \
  --run-dir checkpoints/stage1e_nvfp4_18m \
  --tokens 6000000000
```

### Instruction Fine-Tuning (`src/sft.py`)
```bash
uv run python src/sft.py \
  --init-ckpt checkpoints/stage1b_nvfp4/best.pt \
  --run-dir checkpoints/stage2b_sft_nvfp4
```

### Unified Evaluation Harness (`evals/eval_checkpoint.py`)
Runs FineWeb-Edu & Wikipedia val NLL/PPL (`ENGRAM=ON/OFF`, `R=1,2,3`), zero-shot multiple choice (`SciQ`, `ARC-Easy`, `ARC-Challenge`, `PIQA`), and the 50-fact × 4-phrasing Paraphrase Suite:

```bash
uv run python evals/eval_checkpoint.py \
  --ckpt checkpoints/stage1e_nvfp4_18m/best.pt \
  --out var/evals/eval_report.json
```

---

## 5. Exporting & Running Inference in Python (`csrc/engine.py`)

Export a trained checkpoint into a compact binary core (`frozen_core.bin`) + swappable INT8 Engram cartridge (`engram.bin`), then run persistent CUDA generation or hot-swap cartridges on the fly:

```python
from pathlib import Path
import torch
from csrc.export_birdshot import export_core, export_cartridge
from csrc.engine import BirdshotEngine

ckpt = torch.load("checkpoints/stage1b_nvfp4/best.pt", map_location="cpu", weights_only=False)
sd = {k.replace("._orig_mod.", "."): v for k, v in ckpt["model"].items()}

core_bin = export_core(sd, ckpt["config"], Path("var/core.bin"))
cart_bin = export_cartridge(sd, Path("var/engram_general.bin"))

with BirdshotEngine(core_bin, cart_bin, max_batch=64, device_id=0) as eng:
    # Hot-swap to a domain specialist cartridge in ~19 ms (zero core reload!)
    swap_ms = eng.swap_engram(Path("var/engram_specialist.bin"))
    print(f"Swapped cartridge in {swap_ms:.2f} ms")
```

---

## 6. Running the Applications & Workflows

### A. Frozen-Core Multi-GB Engram Scaling (`64 MiB → 4.0 GiB`)
Trains a fresh Engram cartridge on a 100% frozen `18.42M` NVFP4 core. Uses standard DDP for `64M/256M/1024M` and exact-FP32 50/50 2-GPU head sharding (`--sharded-2gpu`) for `2048M/4096M`:

```bash
# 1.0 GiB cartridge (2-GPU DDP)
torchrun --nproc_per_node=2 apps/engram_scaling/train_engram_scale.py \
  --base-ckpt checkpoints/stage1e_nvfp4_18m/best.pt \
  --engram-mb 1024 --tokens 1200000000 \
  --run-dir checkpoints/phase5_engram_1024m \
  --out-json var/evals/phase5_engram_1024m.json

# 4.0 GiB (4.30B-param) cartridge via exact-FP32 2-GPU head sharding
uv run python apps/engram_scaling/train_engram_scale.py \
  --base-ckpt checkpoints/stage1e_nvfp4_18m/best.pt \
  --engram-mb 4096 --sharded-2gpu --micro-batch-size 8 --tokens 1200000000 \
  --run-dir checkpoints/phase5_engram_4096m \
  --out-json var/evals/phase5_engram_4096m.json
```

### B. Cartridge Algebra (Zero-Retraining Skill Addition & Surgical Unlearning)
```bash
uv run python apps/engram_scaling/cartridge_algebra_disjoint.py \
  --base-ckpt checkpoints/stage1e_nvfp4_18m/best.pt \
  --sizes-mb 64 256 1024 \
  --out-json var/evals/cartridge_algebra.json
```

### C. Federalist Papers Zero-Leakage Stylometry
```bash
mkdir -p data/federalist
curl -fsSL https://www.gutenberg.org/cache/epub/1404/pg1404.txt -o data/federalist/pg1404.txt

# Run on 18.42M core + 1.0 GiB cartridge (or omit --engram-cartridge for 256 MiB)
uv run python apps/stylometry/federalist_v3.py \
  --base-ckpt checkpoints/stage1e_nvfp4_18m/best.pt \
  --engram-cartridge checkpoints/phase5_engram_1024m/engram_1024m.bin \
  --engram-mb 1024 \
  --out-dir var/federalist_v3_18m_1g \
  --out-json var/evals/federalist_v3.json
```

### D. Verifiable Best-of-N Sweeps & 60-Second GRPO RL
```bash
# Optional: benchmark any OpenAI-compatible baseline server on the 160 verifiable tasks
uv run python evals/run_openai_baseline.py \
  --base-url http://127.0.0.1:8000/v1 --model your-model-id

# Run Best-of-N Pareto sweep (K=1..4096)
uv run python apps/best_of_n/run_pareto.py \
  --ckpt checkpoints/stage2b_sft_nvfp4/best.pt \
  --export-dir var/pareto_export \
  --out var/evals/best_of_n_pareto.json

# Run 60-second curriculum GRPO RL lab
uv run python apps/grpo_lab/train_grpo_curriculum.py \
  --sft-ckpt checkpoints/stage2b_sft_nvfp4/best.pt
```
