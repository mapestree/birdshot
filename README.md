# Birdshot

**What happens when you shrink an LLM's brain so it fits inside a GPU's L2 cache, and bolt on a swappable multi-gigabyte lookup memory?**

Most modern AI runs like a heavy rifle slug: one giant 30B–70B model streaming from video memory at 50–150 tokens per second. **Birdshot** explores the opposite idea — a *shotgun shell* of tiny, ultra-fast micro-models (`4.4M` to `18.4M` active parameters) paired with a hot-swappable lookup memory table (**Engram**) ranging from `64 MiB` up to `4.0 GiB` (`4.30 billion` memory parameters).

Everything here was trained from scratch, benchmarked on consumer NVIDIA Blackwell GPUs (RTX 5090), and documented honestly — including the experiments that failed.

---

## Choose Your Track

This repository is organized into two distinct tracks so you don't have to wade through research notes just to run the code — or wade through build flags just to follow the story:

| If you want to... | Start here |
|---|---|
| **Use the tooling** (install, compile CUDA kernels, train models, sculpt & swap cartridges, run evals) | **[Tooling & Quickstart Guide](docs/tooling/README.md)** |
| **Follow the research** (individual experiment reports: goals, methods, raw results, failures, & takeaways) | **[Experiments Hub (`experiments/`)](experiments/README.md)** |
| **Understand how the architecture works** (plain-English breakdown of L2 residency, NVFP4, LoopLM, & Engram) | **[Architecture Primer](docs/architecture.md)** |
| **Inspect raw verified numbers** (all 34 JSON evaluation & hardware benchmark dumps) | **[`results/`](results/)** |

---

## The Core Idea in 60 Seconds

A standard LLM jams *everything* — grammar, reasoning, world facts, coding syntax, writing style — into one massive pile of weights. Every single token it generates has to read billions of numbers out of slow GPU memory (VRAM).

Birdshot splits those two jobs apart:

1. **A tiny reasoning "brain" (`4.4M` or `18.4M` active parameters, `2.7–10.5 MiB`)** that stays permanently parked inside the GPU's ultra-fast **L2 cache** (`96 MiB` on an RTX 5090). Because the GPU doesn't have to fetch the brain from main memory, it runs at **500,000 to 2.1 million tokens per second** on a single card.
2. **A giant, swappable "bookshelf" (`64 MiB` to `4.0 GiB` lookup table)** called **Engram**. For every token, the model hashes the surrounding words and grabs 12 tiny sticky notes (`768 bytes` total) from the bookshelf in constant `O(1)` time — and you can swap the entire bookshelf on the fly in **5 to 300 milliseconds** without touching the brain.

```mermaid
flowchart LR
    T["Input Text (Tokens)"] --> E["Swappable Memory Bookshelf (Engram)<br/>64 MiB to 4.0 GiB lookup table<br/>Grabs 768 bytes/token · Swaps in 5–300 ms"]
    T --> C["Tiny L2-Cached Brain<br/>4.4M (2.7 MiB) or 18.4M (10.5 MiB)<br/>Stays permanently inside 96 MiB GPU L2"]
    E -->|"Injects context"| C
    C --> O["Next Token Output<br/>500K – 2.1M tokens/sec per GPU"]
```

---

## Five Big Things We Discovered

### 1. Native 4-bit Floating Point (NVFP4) Crushed 1.58-bit Ternary — Even in a Fair Fight
We ran a head-to-head training showdown between BitNet b1.58 Ternary (`{-1, 0, +1}`) and Blackwell-native **NVFP4** (4-bit floating point). NVFP4 won by so much (`17.47` vs. `26.26` perplexity — lower is better) that we built a **2.68× wider Ternary model (`11.9M` params)** to equalize total information bits stored in the weights — and the smaller **`4.4M` NVFP4 model still beat it on every benchmark**, while also outperforming a `58M` standard dense core without memory.
→ *[Read Experiment 01: NVFP4 vs. BitNet Ternary](experiments/01_nvfp4_vs_ternary.md)*

![NVFP4 vs BitNet Ternary and Cache-Targeted Scaling](docs/figures/fig1_nvfp4_vs_ternary.svg)

---

### 2. Making the Memory Bookshelf `64×` Bigger Costs `0.0%` Speed
Using custom Blackwell CUDA kernels, our `4.4M` model hits **`2.1M tok/s`** batched (`5,070–7,363 tok/s` single-stream) on one RTX 5090, and our `18.4M` sweet-spot model hits **`509K tok/s`** batched (`1,635 tok/s` single-stream). Even when we blew the lookup table up **`64×`** — from `64 MiB` (`67M` params) to **`4.0 GiB` (`4.30 billion` params, `390×` larger than the brain)** — inference speed under worst-case random prompts changed by **literally `0.0%`**. Only the one-time cartridge swap latency grows linearly (`4.75 ms` → `302.7 ms`).
→ *[Read Experiment 02: CUDA Megakernels](experiments/02_blackwell_cuda_megakernels.md) & [Experiment 05: L2 Cache Scaling](experiments/05_l2_cache_scaling.md)*

![RTX 5090 L2 Silicon Cliff and 64x Engram Flatness](docs/figures/fig2_l2_silicon_cliff.svg)

---

### 3. Memory Alone Follows a Textbook `1/√M` Scaling Law — Until the Tiny Brain Sets the Floor
Keeping 100% of our `18.4M` brain frozen and training five fresh memory tables (`64 MiB`, `256 MiB`, `1 GiB`, `2 GiB`, `4 GiB`) on the exact same `1.2 billion` non-repeating tokens yielded a remarkably clean scaling law: perplexity dropped monotonically (`14.37 → 13.31` on FineWeb, `7.43 → 6.78` on Wikipedia), matching a **`1/√M`** hash-collision decay curve with **`R² = 0.99998`**. As the table grows, hash buckets stop colliding (confirmed by falling bit-entropy and row norms), capturing **72%** of infinite-table gains by `1.0 GiB` (`85%` by `4.0 GiB`) before hitting the frozen brain's natural ceiling (`~13.13` PPL).
→ *[Read Experiment 06: Decoupled Memory Scaling (64 MiB → 4 GiB)](experiments/06_decoupled_memory_scaling.md)*

![Exact 1/sqrt(M) Decoupled Memory Scaling Law](docs/figures/fig3_engram_power_law.svg)

---

### 4. "Cartridge Algebra": Add New Skills with `+` (`96.1%` Retention) and Erase Them with `-` (`860×` Selectivity)
In normal neural networks, adding two independently fine-tuned models together causes them to overwrite each other's neurons. Because a `1.0 GiB` Engram table spreads different topics across millions of sparse slots (cutting overlap `10×` down to `2.9%`), you can treat skill diffs like software patches on a **100% frozen core**:
- **Add two unseen skills (`Base + Δ_Chat + Δ_DSL`) with zero retraining:** keeps **`96.1%`** of *both* skills simultaneously at `1.0 GiB`, with zero router and zero runtime slowdown.
- **Subtract a skill (`Base − Δ_DSL`):** acts like a surgical "forget" button, wiping out the target domain (`18.25 → 59.78` PPL) while general English barely flinches (`13.33 → 13.35` PPL) — an **`860×` selectivity ratio** (`20.2×` on broad conversational chat).
→ *[Read Experiment 07: Sparsity-Protected Cartridge Algebra](experiments/07_cartridge_algebra.md)*

![Sparsity-Protected Cartridge Algebra](docs/figures/fig4_cartridge_algebra.svg)

---

### 5. Forensic Stylometry on the Federalist Papers (`95.4%` Uncalibrated Accuracy & `12/12` Disputed Madison)
Can a frozen tiny model reproduce [Mosteller & Wallace's classic 1964 Federalist Papers stylometry study](https://priceonomics.com/how-statistics-solved-a-175-year-old-mystery-about/) — telling Alexander Hamilton and James Madison apart purely by swapping 18th-century author cartridges? Standard adaptive training (Adam) failed (`0.38–0.75` AUROC) because it over-weighted rare topical nouns. Switching to a deterministic frequency-weighted update (**Proximal MAP-SGD**) jumped accuracy to **`1.000` 5-fold cross-validation** (`4.4M`) and **`0.986` strict Leave-One-Out AUROC** (`18.4M + 256M`). With `18.4M + 1.0 GiB`, raw uncalibrated accuracy hit **`95.4%`** (`62/65` known papers), attributing **`12/12` (`100%`)** of the famous disputed papers to Madison on *both* full text and pure function words alone — and even catching **`2/5` John Jay papers** out-of-fold.
→ *[Read Experiment 04: Domain Cartridges & Federalist Stylometry](experiments/04_domain_cartridges_and_federalist.md)*

![Federalist Papers Zero-Leakage Stylometry](docs/figures/fig5_federalist_stylometry.svg)

---

## Honest Limits: What Tiny Models *Can't* Do

We pre-registered hypotheses before running experiments and kept every negative result:
- **Massive parallel search cannot replace missing reasoning (`H5` refuted):** We pitted thousands of parallel Birdshot candidate answers (checked by real code/math verifiers) against a single pass of a `30B dense baseline` (`159/160` on arithmetic, regex, SQL, and Python). On arithmetic, Birdshot climbed from `0%` to **`57.5%`** at `4,096` attempts (and `45%` at `128` attempts after short targeted fine-tuning), and fixed-schema SQL locked in effortlessly (`ppl = 1.04`). But on *unseen* SQL schemas, novel regexes, and unit-tested Python, accuracy stayed near `0%`. Search amplifies nonzero skill; it cannot invent a capability the base model completely lacks. → *[Read Experiment 03](experiments/03_best_of_n_and_grpo.md)*
- **Lookup memory is not a deterministic trivia database (`H2` partial):** Turning Engram on immediately turns gibberish into topically grounded English and eliminates phrasing sensitivity when scoring text, but open-ended factual QA still hallucinates exact dates and loops under single-pass training.

**Where this architecture actually shines:** ultra-fast corpus scoring and filtering, forensic stylometry / drift detection, hot-swappable & composable domain cartridges with surgical unlearning, high-throughput reinforcement-learning micro-labs (`1.47M` rollout tok/s), and narrow fixed-schema formal grammars paired with deterministic verifiers.

---

## Repository Structure

```text
birdshot/
├── README.md                    ← You are here (approachable overview)
├── docs/
│   ├── tooling/README.md        ← Track A: Setup, CUDA build, training & CLI guide
│   ├── architecture.md          ← Plain-English + technical architecture breakdown
│   └── figures/                 ← 5 vector SVG charts generated from results/
├── experiments/                 ← Track B: Individual self-contained experiment reports
│   ├── README.md                ← Master index & Pre-Registered Hypotheses Ledger (H1–H12)
│   ├── 01_nvfp4_vs_ternary.md
│   ├── 02_blackwell_cuda_megakernels.md
│   ├── 03_best_of_n_and_grpo.md
│   ├── 04_domain_cartridges_and_federalist.md
│   ├── 05_l2_cache_scaling.md
│   ├── 06_decoupled_memory_scaling.md
│   └── 07_cartridge_algebra.md
├── results/                     ← 34 raw verified JSON evaluation & benchmark files
├── src/                         ← PyTorch model, NVFP4/Ternary quant, Muon, training & SFT
├── csrc/                        ← Custom Blackwell (sm_120/sm_120a) persistent CUDA engines
├── evals/                       ← Perplexity, MC, Paraphrase, & 160 verifiable task harness
├── apps/                        ← Cartridge Algebra, Engram Scaling, Stylometry, Best-of-N, GRPO
├── data/tokenizer/              ← Trained 4,096-vocab BPE tokenizer & canonical Engram LUTs
└── tests/                       ← Unit & binary export tests
```

---

## License & Acknowledgments

- Inspired in part by `Rand0m-Unkn0wn/ZynqGPT`'s L2-resident ternary looped micro-LM + Engram design.
- Built on public datasets: HuggingFaceFW `FineWeb-Edu`, `SmolTalk`, `Kiwix` Wikipedia, `SciQ`, `AI2 ARC`, `PIQA`, and Project Gutenberg `#1404` (*The Federalist Papers*).
- Released under the **[MIT License](LICENSE)**.
