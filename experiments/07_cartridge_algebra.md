# Experiment 07: Sparsity-Protected Cartridge Algebra (Zero-Retraining Composition & `860×` Surgical Unlearning)

**Hypothesis tested:** **H12** *(Independently sculpted Engram diffs compose linearly with `+`, collide less as table size grows `64 MiB → 1.0 GiB`, and support surgical unlearning via `−`)*  
**Verdict:** **H12 Confirmed**  
**Raw artifacts:** [`phase5_cartridge_algebra_v1.json`](../results/phase5_cartridge_algebra_v1.json) · [`phase5_cartridge_algebra_disjoint.json`](../results/phase5_cartridge_algebra_disjoint.json)

---

## 1. What We Tested & Why

In standard dense neural networks (or LoRAs), if you fine-tune two independent specialists — say one for **Chat** and one for **Formal Code/SQL** — and simply add their weight diffs together (`Base + Δ_A + Δ_B`), their updates overwrite shared neurons and degrade both skills unless you retrain or add a router.

Because Birdshot stores domain knowledge across millions of **sparse hash rows**, we asked:
1. **Linear Skill Addition (`W₀ + α·Δ_A + β·Δ_B`):** Can you compose two independently trained Engram cartridges by simple vector addition with **zero retraining, zero router, and zero runtime speed penalty** — and does interference shrink as the table grows from `64 MiB → 256 MiB → 1.0 GiB`?
2. **Surgical Unlearning (`W₀ − γ·Δ_domain`):** Can you *subtract* a domain diff to erase that domain while leaving general English intact?

---

## 2. How We Ran It (Including a Caught Experimental Confound!)

- **First run (`v1`, `apps/engram_scaling/cartridge_algebra.py`):** Initially tested `Wikipedia` + `SFT/Code` on top of Experiment 06's `W₀` base cartridges. **Caught a clean experimental confound:** because `W₀` had *already* trained on `30%` Wikipedia (`360M` tokens), sculpting a "Wikipedia specialist" produced `~0.000` solo Wikipedia gain (nothing left to learn!). Even so, `v1` already revealed that `SFT/Code` unlearning selectivity climbed cleanly from **`9.7×` (`64M`) → `12.9×` (`256M`) → `15.4×` (`1.0 GiB`)**.
- **Clean Disjoint Experiment (`v2`, `apps/engram_scaling/cartridge_algebra_disjoint.py`):** Immediately ran an unconfounded test using **two genuinely unseen, mutually disjoint domains** on top of the exact same `W₀` (`64 MiB`, `256 MiB`, `1.0 GiB`) and 100% frozen `18.42M` NVFP4 core:
  - **Domain A (`Chat/SFT`, `25M` tok):** Conversational instruction data (`SmolTalk` — never seen by `W₀`; base PPL `~13.7–14.3` → specialist `~6.7–7.1`).
  - **Domain B (`Formal DSL`, `12M` tok):** Strictly disjoint synthetic SQLite, Regex, Python, and Carry-Arithmetic (held-out val uses completely unseen table schemas, function names, and regex prefixes — base PPL `~18.3–19.2` → specialist `~2.3–2.4`).

---

## 3. Results

![Sparsity-Protected Cartridge Algebra](../docs/figures/fig4_cartridge_algebra.svg)

| Metric | `64 MiB` (`67M`) | `256 MiB` (`268M`) | **`1.0 GiB` (`1.07B`)** |
|---|---:|---:|---:|
| **Jaccard Row Overlap (`Δ_chat ∩ Δ_dsl`)** | `29.50%` | `9.91%` | **`2.94%`** (**`10.0×` lower!**) |
| **Mean Cosine on Shared Colliding Rows** | `+0.0117` | `+0.0099` | **`+0.0101`** *(near-orthogonal)* |
| **Linear Add `W₀ + Δ_chat + Δ_dsl` (Chat / DSL / Mean Retention)** | `96.1% / 94.3% / 95.2%` | `96.8% / 94.8% / 95.8%` | **`96.8% / 95.5% / 96.1%`** |
| **Linear Add FineWeb Collateral (`ΔNLL`)** | `+0.0895` | `+0.0783` | **`+0.0710`** *(shrinks monotonically)* |
| **Balanced Merge `W₀ + 0.5·Δ_chat + 0.5·Δ_dsl` Mean Retention** | `68.8%` (`FW +0.0134`) | `70.2%` (`FW +0.0125`) | **`72.7%`** (`FW +0.0121`) |
| **Surgical Unlearn `W₀ − Δ_chat` Selectivity (`ΔNLL_tgt / ΔNLL_FW`)** | `13.6×` (`28.2×` @ `-0.5`) | `16.8×` (`33.5×` @ `-0.5`) | **`20.2×`** (**`38.2×`** @ `-0.5`) |
| **Surgical Unlearn `W₀ − Δ_dsl` Selectivity (`ΔNLL_tgt / ΔNLL_FW`)** | `477.4×` (`19.19→54.34`) | `697.5×` (`18.56→57.04`) | **`859.9×`** (**`18.25→59.78` vs FW `13.33→13.35`**) |

---

## 4. Why This Works So Cleanly

Two independent geometric protections stack together inside a large sparse Engram table:
1. **Row-level sparsity:** Distinct domains activate mostly disjoint hash buckets — at `1.0 GiB`, Jaccard row overlap plunges **`10×`** from `29.5%` down to **`2.94%`**.
2. **64-dim vector orthogonality:** Even on the remaining `2.94%` of shared buckets, two independent 64-dim updates point almost perpendicular to each other (`mean cosine = +0.010`, `mean |cos| = 0.12`, matching random 64-dim vectors `1/√64 = 0.125`).

As a result, adding `Δ_chat + Δ_dsl` leaves both skills nearly untouched (`96.1%` simultaneous retention), and negating `−Δ_dsl` wrecks the target domain (`+1.187` NLL) while general English moves by only `+0.0014` NLL (`859.9×` selectivity).

---

## 5. Key Takeaways

1. **Sparse Engram cartridges behave like composable software modules, not tangled dense weights.** Teams can train independent skill patches in parallel on one frozen `10.5 MiB` core and assemble custom multi-skill cartridges with simple `+`.
2. **Negating a cartridge diff (`W₀ − Δ`) provides a practical, reversible, `20×–860×` selective "forget" primitive** with zero retraining of the base model.
3. **Always verify that target domains are genuinely out-of-distribution relative to `W₀`** before measuring composition retention (as caught in `v1` → `v2`).
