# Experiment 04: Hot-Swappable Domain Cartridges & Federalist Papers Stylometry

**Hypothesis tested:** **H6 (Cartridge arm)** *(clean `<50 ms` hot-swappable domain specialization on a 100% frozen core)*  
**Verdict:** **Cartridges Passed** *(both broad domains and tiny-corpus forensic stylometry)*  
**Raw artifacts:** [`app3_domain_cartridges_4.4m.json`](../results/app3_domain_cartridges_4.4m.json) · [`app3b_federalist_v2_4.4m.json`](../results/app3b_federalist_v2_4.4m.json) · [`app3b_federalist_v3_4.4m_256m.json`](../results/app3b_federalist_v3_4.4m_256m.json) · [`app3b_federalist_v3_18.4m_256m.json`](../results/app3b_federalist_v3_18.4m_256m.json) · [`app3b_federalist_v3_18.4m_1g.json`](../results/app3b_federalist_v3_18.4m_1g.json)

---

## 1. What We Tested & Why

Because Birdshot separates its tiny active core from its Engram lookup table, we wanted to know:
1. **Broad Domain Cartridges:** If we freeze 100% of the core and sculpt only the `256 MiB` Engram table on a new domain (Wikipedia or SFT/Code), how much does domain perplexity drop — and can we swap cartridges live in `<20 ms`?
2. **Tiny-Corpus Forensic Stylometry (The Federalist Papers):** In 1964, Frederick Mosteller and David Wallace famously used Bayesian function-word statistics to resolve the 12 disputed *Federalist Papers* (`#49–58, #62–63`), attributing all 12 to James Madison over Alexander Hamilton ([accessible overview on Priceonomics](https://priceonomics.com/how-statistics-solved-a-175-year-old-mystery-about/) · [technical tutorial on The Programming Historian](https://programminghistorian.org/en/lessons/introduction-to-stylometry-with-python)). Could a **100% frozen micro-LM** solve the exact same zero-leakage authorship attribution problem purely by sculpting tiny author cartridges (~47K tokens for Madison, ~150K for Hamilton) and comparing log-likelihood ratios?

---

## 2. How We Ran It

### Part A: Broad Domain Cartridges (`apps/cartridges/sculpt_and_eval.py`)
- Froze 100% of `Stage 1B` (`4.42M` NVFP4), sculpted separate `256 MiB` cartridges for **Wikipedia** and **SFT/Code**, measured cross-domain perplexity, and timed live `v4-nvfp4` CUDA hot-swaps.

### Part B: Zero-Leakage Federalist Papers Stylometry (`apps/stylometry/federalist_v3.py`)
- **Zero-leakage preprocessing:** Stripped every title, newspaper line, date, author header, and `PUBLIUS` signature from Project Gutenberg `#1404` across all 85 papers (`51` Hamilton, `14` Madison, `5` John Jay, `3` joint, `12` disputed).
- **Strict validation:** Tuned hyperparameters *strictly* via 5-fold stratified CV on the 65 known Hamilton/Madison papers (`seed=1787`), then ran **strict 65-paper Leave-One-Out (LOO) CV** + **5-paper John Jay out-of-fold 3-way test**. The **12 disputed papers were never touched during tuning.**
- **Pure Function-Word-Only Ablation:** Evaluated BOTH All-Token log-likelihood ratio and a strict closed-class **Function-Word-Only** mask (~160 prepositions, conjunctions, auxiliaries, pronouns, determiners — zero topic nouns).
- **3-Way Architecture Sweep:** Ran the exact same protocol on `4.42M + 256 MiB`, `18.42M + 256 MiB`, and `18.42M + 1.0 GiB`.

---

## 3. Results

### A. Broad Domain Cartridges (`4.42M` Frozen Core, `18.95 ms` Live CUDA Swap)
- **SFT/Code cartridge:** Cut SFT/Code perplexity **`4.06×`** (`26.28 → 6.47` PPL) on a 100% frozen `4.42M` core.
- **Wikipedia cartridge:** Cut Wikipedia perplexity from `16.59` (SFT/Code-sculpted) → **`8.95` PPL**, swapping live on `v4-nvfp4` in **`18.95 ms`**.

### B. Federalist Papers Stylometry (`v1 → v3` & Core/Table Scaling)

![Federalist Papers Zero-Leakage Stylometry](../docs/figures/fig5_federalist_stylometry.svg)

| Sculpting Method (Strict 65-Paper `seed=1787` Split) | 5-Fold CV AUROC (All / FW) | **65-Paper LOO AUROC (All / FW)** | **LOO Acc (`@0` / `@cal`)** | **Locked 12 Disputed All (`@0` → `@cal`)** | **Locked 12 Disputed FW-Only (`@0` → `@cal`)** | **5-Paper Jay OOF** | Swap |
|---|---:|---:|---:|---|---|---:|---:|
| **v1:** `120-step` SparseAdam (`4.42M + 256M`) | `0.38` / — | — | — | Overfit (`+0.23` NLL) | — | — | — |
| **v2:** `15-step` SparseAdam (`4.42M + 256M`) | `0.7549` / — | — | `73.8%` / — | `8/12 → 9/12` | — | — | `19.01 ms` |
| **v3 MAP-SGD (`4.42M + 256M`, `lr=3000, ep=6`)** | **`1.0000` / `0.9790`** | `0.9790` / **`0.9622`** | `76.9%` / `90.8%` | `6/12 → 11/12` | `7/12 →` **`12/12`** | `0/5` | `18.95 ms` |
| **v3 MAP-SGD (`18.42M + 256M`, `lr=3000, ep=6`)** | `0.9832` / `0.9370` | **`0.9860`** / `0.9188` | `84.6%` / **`92.3%`** | `8/12 →` **`12/12`** | `7/12 → 11/12` | `0/5` | `19.00 ms` |
| **v3 MAP-SGD (`18.42M + 1.0 GiB`, `lr=1000, ep=4`)** | `0.9790` / `0.8852` | `0.9846` / `0.9174` | **`95.4%`** / **`92.3%`** | **`11/12 → 12/12`** | **`10/12 → 12/12`** | **`2/5` (`#3,#4`)** | `75.79 ms` |

Without any hand-picked word list, the model independently rediscovered Mosteller & Wallace's classic signature markers on the disputed papers: **`by`, `are`, `however`, `whilst`, `on` → Madison** vs. **`upon`, `more` → Hamilton**.

---

## 4. What Failed First & What Surprised Us

1. **Why SparseAdam failed (`v1 = 0.38`, `v2 = 0.755`) and linear MAP-SGD jumped to `1.000`:** On a 47K-token corpus, adaptive optimizers (`SparseAdam`) divide every row's gradient by its RMS — forcing a 1-occurrence topical noun (*"treaty"*) to take the exact same step size as a 200-occurrence syntactic habit (*"whilst"*, *"upon"*). Switching to zero-dropout **deterministic linear Proximal MAP-SGD** (`model.eval()` + gentle L2 pull toward the neutral base table) naturally weights every n-gram slot by author frequency.
2. **Why `4.42M` scored slightly higher on pure Function-Word-Only LOO (`0.9622` vs. `0.9188`):** The weaker `4.42M` core relies more heavily on Engram to predict everyday function words, whereas the stronger `18.42M` core handles basic grammar internally and channels Engram gradients into richer multi-token idioms — lifting All-Token LOO (`0.9790 → 0.9860`).
3. **Why `1.0 GiB` eliminated calibration drift & caught John Jay:** Cutting hash collisions `4×` lowered the optimal learning rate `3×` (`lr=1000, ep=4`), lifting raw uncalibrated `@0` LOO accuracy to **`95.4%` (`62/65`)**, hitting **`12/12` Madison** on BOTH All-Token (`11/12 @0`) and Function-Word-Only (`10/12 @0`), and catching **`2/5` John Jay papers (`#3, #4`)** out-of-fold on just 4 training papers (`~9K` tokens).

---

## 5. Key Takeaways

1. **Never use SparseAdam to adapt a huge hash table on a tiny (`<200K`-token) corpus.** Use zero-dropout deterministic **linear Proximal MAP-SGD**.
2. **Frozen-core Engram log-likelihood ratios are a powerhouse for forensic stylometry, drift detection, and corpus filtering** — running at `500K–2.1M tok/s` with `19–76 ms` cartridge swaps.
