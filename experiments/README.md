# Birdshot Experiments Hub

> **Track B (Research Process):** Every experiment in Birdshot was pre-registered around falsifiable hypotheses (**H1–H12**) and run from scratch on `1–2× RTX 5090` GPUs. Each report below documents what we asked, how we controlled the experiment, exact verified results, what failed or surprised us, and the practical takeaways.
>
> Just want to install and run the tooling? Head to [`docs/tooling/README.md`](../docs/tooling/README.md).

---

## Chronological Experiment Reports

| # | Report | Core Question | Hypotheses | Headline Result |
|---:|---|---|---|---|
| **01** | [**NVFP4 vs. BitNet b1.58 Ternary**](01_nvfp4_vs_ternary.md) | At matched params *and* matched weight-bit entropy, which quantization wins for L2-resident micro-LMs? | H1, H3 | `4.42M` NVFP4 (`17.47` PPL) crushed `4.42M` Ternary (`26.26`), `11.87M` bit-matched Ternary (`19.94`), and a `58M` dense core (`30.13`). |
| **02** | [**Blackwell `sm_120a` Persistent CUDA Megakernels**](02_blackwell_cuda_megakernels.md) | How fast can fused L2-resident Ternary & native FP4 engines run on RTX 5090 silicon? | H4 | **`7,363` / `5,070` tok/s** solo · **`2.14M` / `2.09M` tok/s** (1 GPU) · **`3.47M` / `3.39M`** (2 GPU) · **`18.95 ms`** swaps. |
| **03** | [**Verifiable Best-of-N Search & 60-Second GRPO**](03_best_of_n_and_grpo.md) | Can thousands of fast micro-LM rollouts beat a `30B dense baseline` on verifiable math & code? | H2, H5, H6 | **H5 refuted honestly:** arith hit `57.5%` (`K=4096`), GRPO hit `1.47M tok/s` (`14→19/40`), but unseen-schema code stayed `0–1/40`. |
| **04** | [**Domain Cartridges & Federalist Papers Stylometry**](04_domain_cartridges_and_federalist.md) | Can frozen-core Engram cartridges adapt on tiny corpora and separate Hamilton vs. Madison? | H6 | Proximal MAP-SGD jumped CV `0.755 → 1.000`; `18.4M + 1 GiB` hit **`0.985` LOO (`95.4% @0`)**, **`12/12` Madison** (All & FW), **`2/5` Jay**. |
| **05** | [**L2 Cache-Targeted Core Scaling**](05_l2_cache_scaling.md) | What happens when we intentionally size core & table to RTX 5090's `96 MiB` L2 cache? | H7, H8, H9 | `18.42M` (`10.5 MiB` L2) hit **`13.59` FW (`0.974` BPB)** & **`23.7%` ARC-C** @ `509K tok/s`; `64 MiB` 100%-L2 swapped in **`4.73 ms`**. |
| **06** | [**Extreme Decoupled Memory Scaling (`64 MiB → 4.0 GiB`)**](06_decoupled_memory_scaling.md) | On a 100% frozen `18.42M` core, how do speed and quality scale across `64×` Engram (`4.30B` params)? | H10, H11 | **`0.0%` silicon slowdown** (`509K` diverse TC @ `4 GiB`); textbook **`1/√M` law (`R² = 0.99998`)**, FW `14.37 → 13.31` PPL. |
| **07** | [**Sparsity-Protected Cartridge Algebra**](07_cartridge_algebra.md) | Can independently trained Engram diffs be added (`+`) and subtracted (`−`) with zero retraining? | H12 | At `1.0 GiB`: `10×` less overlap (`2.94%`), **`96.1%`** simultaneous 2-skill retention, and **`860×`** surgical unlearning selectivity. |

---

## Master Pre-Registered Hypotheses Ledger (`H1–H12`)

| ID | Pre-Registered Hypothesis | Verdict | Verified Evidence |
|---|---|---|---|
| **H1** | `256 MiB` Engram lifts a `~4.4M` quantized core to match a `~30–60M` dense model | **Confirmed** | `4.42M` NVFP4+Engram (`17.47` FW / `8.77` Wiki / `36.5%` SciQ) beats `58M` dense BF16 core `OFF` (`30.13` / `17.48` / `30.0%`) & `4.29M` control (`41.20`). |
| **H2** | Scaling `885K → 4.42M` + `4K` BPE fixes the ZynqGPT-885K Paraphrase Cliff | **Partial** | Flattened NLL phrasing variance (`+0.009 BPB` gap; `-0.003 BPB` at `18.4M`), but open-ended greedy QA stayed `4.0%` ON (`0%` trap abstention). |
| **H3** | Blackwell NVFP4 beats BitNet b1.58 Ternary on quality and/or persistent speed | **Confirmed** | `4.42M` NVFP4 beats `4.42M` Ternary (`-33.5%` PPL) **and** `11.87M` bit-matched Ternary (`17.47` vs `19.94` PPL). Ternary wins `B=1` solo; TC ties (`~2.1M`). |
| **H4** | Custom `v4` Blackwell CUDA hits `≥3,000` solo & `≥1.0M` batched tok/s (`1× 5090`) | **Confirmed** | Ternary: `7,363` solo / `2.14M` (1 GPU) / `3.47M` (2 GPU). NVFP4: `5,070` solo / `2.09M` (1 GPU) / `3.39M` (2 GPU), `18.95 ms` swap. |
| **H5** | Best-of-N (`K=256..2048`) beats a `30B dense baseline` on verifiable code/math | **Refuted** | Arith hits `57.5% @ K=4096` (`4.4M`) & `45% @ K=128` (`18.4M` micro-SFT), but unseen-schema regex/SQL/Python stay `0–1/40` vs `159/160` for `30B dense`. |
| **H6** | Practical micro-stack: `<50 ms` cartridges & `<90s/100M-tok` GRPO RL rollouts | **Partial** | Cartridges **PASS** (`18.95 ms` swap, SFT PPL `26.28→6.47`, Federalist `1.000` CV / `0.986` LOO). GRPO **PASS** (`1.47M tok/s`, curriculum `14→19/40`). Corpus sieve pending. |
| **H7** | `18.42M` NVFP4 (`10.5 MiB` L2) retains `≥1,500` solo & `≥500K` batched tok/s | **Confirmed** | RTX 5090 `sm_120a`: **`1,635 tok/s`** solo, **`509K tok/s`** batched (`B=4096`), `4.73 ms` (`64M`) / `18.91 ms` (`256M`) swap. |
| **H8** | `18.42M` L2-sweet NVFP4 narrows the gap to the `58M` BF16 teacher in `1/11th` bytes | **Confirmed** | At `6.0B` tok: `13.59` FW (`0.974` BPB), `7.19` Wiki, `39.7%` SciQ, `23.7%` ARC-C (beats `58M` teacher `23.0%`), `1.608` Para BPB. |
| **H9** | `64 MiB` hash-folded Engram fits core + table (`74.5 MiB`) 100% in L2 (`~5 ms` swap) | **Confirmed** | **`4.73 ms`** swap (`211 swaps/s`), `15.53` FW / `8.19` Wiki PPL (`2.0B` tok) — still `-1.94` PPL better than `6B`-tok `4.42M`. |
| **H10** | Scaling Engram `64×` (`64 MiB → 4.0 GiB = 4.30B` params) stays `<3%` overhead | **Confirmed** | **`0.0%` slowdown** (`1,633` solo / `508.7K` diverse TC @ `4.0 GiB`, real trained `502–509K`), `302.7 ms` 4 GiB DMA swap. |
| **H11** | Frozen-core `64 MiB → 4.0 GiB` scaling follows a clean monotonic memory law | **Confirmed** | Exact `1/√M` power law: FW `14.37→13.31` (`M⁻⁰·⁴⁶⁰`, `R² = 0.999979`); Wiki `7.43→6.78` (`M⁻⁰·⁴⁸³`, `R² = 0.999784`); SciQ `39.9%` (`2G`), ARC-C `23.9%` (`1G`). |
| **H12** | Sparsity-protected Cartridge Algebra composes linearly (`+`) & unlearns (`−`) | **Confirmed** | Jaccard overlap drops `10×` (`29.5%→2.94%`); `W₀ + Δ_chat + Δ_dsl` keeps **`96.1%`** of both skills; `W₀ − Δ` hits **`859.9×`** (`DSL`) & **`20.2×`** (`Chat`) selectivity. |
