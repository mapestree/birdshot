# Experiment 03: Verifiable Best-of-N Search & 60-Second GRPO Micro-Lab

**Hypotheses tested:** **H2** *(Paraphrase Cliff)*, **H5** *(Best-of-N crossover vs. `30B dense baseline`)*, and **H6 (GRPO arm)**  
**Verdicts:** **H5 Refuted** · **H2 Partial** · **H6 GRPO Infra Passed**  
**Raw artifacts:** [`baseline_30b_dense.json`](../evals/baselines/baseline_30b_dense.json) · [`stage2b_sft_nvfp4_4.4m.json`](../results/stage2b_sft_nvfp4_4.4m.json) · [`app1_best_of_n_nvfp4_4.4m.json`](../results/app1_best_of_n_nvfp4_4.4m.json) · [`app1_targeted_sft_nvfp4_4.4m.json`](../results/app1_targeted_sft_nvfp4_4.4m.json) · [`app1_targeted_sft_nvfp4_18.4m.json`](../results/app1_targeted_sft_nvfp4_18.4m.json) · [`app4_grpo_lab_4.4m.json`](../results/app4_grpo_lab_4.4m.json) · [`app4_grpo_curriculum_4.4m.json`](../results/app4_grpo_curriculum_4.4m.json)

---

## 1. What We Tested & Why

If a tiny model runs at `2.1 million tok/s`, you can generate **128 to 4,096 candidate answers** in less time than a 30B model takes to generate **1 answer**, and pick the winning answer using a deterministic verifier (Python unit tests, SQLite execution, regex matching, exact arithmetic).

We pre-registered **H5**: *Can Birdshot at Best-of-256..2048 beat a `30B dense baseline` at Best-of-1 in less wall-clock time?* We also tested whether **60-second GRPO reinforcement learning** (`1.47M rollout tok/s`) could train the model to solve tasks faster.

---

## 2. How We Ran It

- **160-Task Verifiable Suite ([`evals/verifiable_tasks.py`](../evals/verifiable_tasks.py)):** 40 multi-digit arithmetic, 40 regex synthesis, 40 SQLite queries, and 40 unit-tested Python functions — every task checked by real code execution.
- **Baseline:** Evaluated a local `30B dense baseline` at Best-of-1 (`159/160 = 99.38%` in `758.1 ms` median / `935.5 ms` mean).
- **Stage 2 SFT + Best-of-N Sweep:** Instruction-tuned `4.42M` Ternary & NVFP4 on `212M` tokens of SmolTalk + carry-chain arithmetic (`src/sft.py`), then swept `K = 1, 8, 32, 128, 512, 2048, 4096` on `2× RTX 5090` (`apps/best_of_n/run_pareto.py`).
- **Targeted Micro-SFT Probe (`4.42M` vs. `18.42M`):** Fine-tuned for ~2–3 minutes on 7,500 *disjoint* synthetic arithmetic/SQL/regex examples (`apps/best_of_n/targeted_sft_test.py`) to test whether nudging base accuracy `p_base > 0` unlocks Best-of-N across domains.
- **60-Second GRPO Micro-Lab:** Ran live GRPO with our `v4-nvfp4` CUDA rollout engine (`apps/grpo_lab/train_grpo.py`, `train_grpo_curriculum.py`).

---

## 3. Results

### A. Best-of-N Pareto Sweep vs. `30B Dense Baseline`

| Model & Regime | `K = 1` (Greedy) | `K = 128` (Latency, 2 GPUs) | `K = 2048 / 4096` | Notes |
|---|---:|---:|---:|---|
| **`30B dense baseline` (Best-of-1)** | **`159/160` (`99.4%`)** | — (`758 ms` med @ `K=1`) | — | `40/40` arith, `40/40` regex, `40/40` SQL, `39/40` Python |
| **`4.42M` NVFP4 (Stage 2B SFT)** | `0/160` | `11/160` (`80.3 ms`, all arith) | `23/160` (`57.5%` arith @ `K=4096`) | `regex/sql/python` stayed `0/40` |
| **`4.42M` NVFP4 (+3-min micro-SFT)** | `7/160` (`arith 7`) | `18/160` (`arith 15, rx 3`) | `25/160` (`arith 22, rx 3, sql 0`) | Unlocked `regex 3/40` |
| **`18.42M` NVFP4 (+2-min micro-SFT)** | **`11/160`** (`arith 10, sql 1`) | **`20/160`** (`161 ms`, `arith 18 = 45%`) | `23/160` (`arith 21, sql 1, rx 1`) | First greedy `K=1` SQL pass; `ppl = 1.04` on train schemas |

### B. Generative Paraphrase QA (`H2` Check) & 60-Second GRPO (`H6` Check)
- **Paraphrase Suite (`H2`):** In perplexity (NLL), scaling `885K → 4.42M → 18.42M` completely flattened phrasing sensitivity (`gap = +0.009 BPB` on `4.42M`, `-0.003 BPB` on `18.42M`). However, **greedy open-ended generative QA** after SFT reached only `4.0%` (`ENGRAM=ON`) vs. `0.5%` (`OFF`) with `0%` fictional trap abstention due to repetitive tautology loops.
- **GRPO RL Micro-Lab (`H6`):** Sustained **`1.47M rollout tok/s` (`68.2s / 100M` rollout tokens, `1.5s/step`)**. Our first GRPO run exposed classic reward hacking (exploiting a `0.10` format bonus); removing the format bonus and running pure-binary curriculum GRPO on 2-digit math climbed cleanly in **60 seconds**: **`pass@128: 14 → 19/40`**, `pass@32: 9 → 13/40`, `pass@1: 2 → 4/40` (though moving to 3-digit Stage 2 without replay caused partial forgetting back to `10/40`).

---

## 4. Honest Failure Analysis

**Why `H5` failed:** Best-of-N success probability is `1 - (1 - p)^K`. When `p > 0` (arithmetic, or fixed-schema SQL where `18.42M` hit `ppl = 1.04`), massive parallel sampling works dramatically (`0/40 → 23/40`, or `10/40 → 18/40` in `161 ms`). When `p = 0` (novel unseen SQL schemas, unseen regexes, open-ended Python), `1 - (1 - 0)^4096` is still **`0`**. Unseen-schema compositional code lives above `0.97 BPB`.

---

## 5. Key Takeaways

1. **Search and RL are probability amplifiers, not magic.** Verify `p_base > 0` before investing in Best-of-N or GRPO.
2. **At `4.4M–18.4M`, play on narrow fixed-schema grammars** (where `18.4M` hit `ppl = 1.04` effortlessly), not open-ended code synthesis against 30B models.
3. **Never put partial format bonuses in a GRPO reward function** when running fast rollouts — micro-models find and exploit format hacks in seconds.
