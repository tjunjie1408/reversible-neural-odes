# Paper Reading & Independent Audit Report: Reversible Neural ODEs (`arXiv:2410.11648`)

- **Authors & Venue:** Sam McCallum and James Foster ([arXiv:2410.11648v2](https://arxiv.org/html/2410.11648v2))
- **Pinned Upstream Code:** [`sammccallum/reversible-solvers`](https://github.com/sammccallum/reversible-solvers/tree/344f914399ed4cd4d823d18e0a12d67ba5a75c88/dynamical_systems) @ `344f914399ed4cd4d823d18e0a12d67ba5a75c88` (Unlicensed at pinned SHA — build-time fetch only; zero upstream files copied into Git) + [`sammccallum/diffrax`](https://github.com/sammccallum/diffrax/tree/759aaa65be98804d031cebf4e5cb25b2dec96126) @ `759aaa65be98804d031cebf4e5cb25b2dec96126` (`ReversibleAdjoint`)
- **Target Claim Anchor:** `Section 3.1` & `Table 1` — White-dwarf Neural ODE Euler pair (`Reversible Euler` with `2` stored states vs `Recursive Checkpointed Euler` with `44` checkpoints across `3` paired seeds)
- **Reproduction Status:** **`COMPLETED — VERDICT: VERIFIED` (3-seed paired Modal L4 sweep + GPU discrete gradient audit complete; `0.4575 GPU-hours`, `$0.4584` pre-credit usage)**
- **Primary Stack:** JAX (`0.4.38`, `cuda12`, `x64`), Diffrax (`0.6.2` fork), Equinox (`0.11.11`), Optax (`0.2.4`), Modal NVIDIA L4

---

## 0. IMRaD Structural Deconstruction Map

*Why read non-linearly: IMRaD reflects paper exposition rather than systems-benchmarking order. Recall that **R = Results (empirical observations)**, not "Reason"—in differentiable ODE solvers, separating compile time, reconstruction error, and actual memory vs algorithmic checkpoint count is essential.*

| IMRaD Section | Paper Scope & What the Authors Argue | What to Extract During Audit |
|---|---|---|
| **I — Introduction** | Differentiating through long Neural ODE solves confronts an adjoint trilemma: optimize-then-discretize continuous adjoints can suffer backward instability, uncheckpointed discretize-then-optimize blows up memory ($O(N)$ stored states), and binomial checkpointing (`RecursiveCheckpointAdjoint`) trades heavy recomputation for sublinear memory. | Capture the exact design claim: reversible two-state coupling yields exact discrete gradients without storing intermediate trajectory states (`O(1)` solver state) or recomputing deep checkpoint trees. |
| **M — Methodology** | Defines algebraically invertible coupled solver schemes parameterized by coupling $\lambda \in (0, 1]$, propagating paired states $(y_n, z_n)$ forward and analytically inverting them during the reverse VJP pass inside a modified `Diffrax` adjoint (`ReversibleAdjoint`). | Audit the exact forward/inverse discrete update equations (`diffrax/_adjoint.py`), initial condition coupling $z_0 = y_0$, `λ = 0.999` default, and whether the target ODE itself runs under the same adjoint. |
| **R — Results** | **Section 3.1 & Table 1 (White-Dwarf Neural ODE):** Reports `1.5 ± 0.3 minutes` for Reversible Euler (**2 states**) vs `5.2 ± 0.7 minutes` for Recursive Euler (**44 checkpoints**), with a shared mean final loss around `~9 × 10⁻⁵` over 3 random initializations (`1,000` AdamW updates). | Inspect three hidden distinctions: (1) first-step XLA JIT warm-up vs `1,000` timed updates, (2) `best_loss` (minimum pre-update loss during the timed loop) vs true post-update `final_loss`, and (3) algorithmic state counts vs real host/GPU RAM usage. |
| **aD — Discussion** | Analyzes stability-accuracy tradeoffs governed by $\lambda$ and time step $h$, asymptotic floating-point reconstruction drift over stiff/long horizons, and broader reversible families beyond Euler. | Identify when $\lambda < 1$ breaks exact equivalence to plain Euler (changing even target trajectories) and where `O(1)` solver memory still sees constant host-runtime overhead on small-dimensional Neural ODEs. |

---

## 1. Pass 1 (10–15 min): Non-Linear Skim & 5C Map

1. **Category:** Differentiable numerical ODE solver & discrete adjoint system (`JAX / Diffrax / Equinox`).
2. **Context:** Competes against continuous adjoints (`BacksolveAdjoint`) and binomial checkpointing (`RecursiveCheckpointAdjoint`, Stumm/Walther revolve-style schedules) for training Neural ODEs.
3. **Contributions (Distilled to 2 Core Falsifiable Claims):**
   - `ReversibleAdjoint` preserves exact discrete backward gradients of its coupled forward Euler trajectory while holding only `2` solver states (`O(1)` in integration step count $N$).
   - On the white-dwarf Neural ODE benchmark (`1,000` steps, `float64`), eliminating `44`-checkpoint forward recomputation cuts wall-clock training time by `~3–3.5×` (`1.5 ± 0.3` vs `5.2 ± 0.7 min` in Table 1) at matched final loss (`~9e-5`).
4. **Correctness & First-Instinct Red Flags:**
   - **Red Flag 1 (`2` vs `44` State Count vs Actual Memory):** Table 1 compares solver *stored state counts* (`2` vs `44`), not directly measured GPU allocator bytes or process RSS. On a tiny 2D ODE (`hidden_size=10`), JAX runtime overhead may dwarf state-storage differences!
   - **Red Flag 2 (`best_loss` vs `final_loss` Logging):** Inspection of upstream training code shows loss is logged *before* each optimizer step as `min(100, best_loss)` rather than evaluated on final parameters after step 1,000.
   - **Red Flag 3 (Target Trajectory Coupling & No Dependency Lock/License):** Reversible and recursive runs solve the ground-truth `white_dwarf` ODE under *their own* adjoint/solver wrapper ($\lambda = 0.999$ vs plain Euler), producing slightly different reference targets; plus the experiment repo lacks a lockfile and a `LICENSE` file at the pinned SHA.
5. **Clarity:** The ODE formula, horizon (`T = 5`), step size (`dt = 0.005`), optimizer (`AdamW`), and checkpoint count (`44`) are clear; reverse pass algebra, warm-up exclusion, and exact `l = 0.999` coupling require inspecting the forked `diffrax` source.

---

## 2. Pass 2 (45–90 min): Deep Methodology, Experimental Protocol & Formula-to-Code Audit

### 2.1 Governing Equations, Data Contract & Evaluation Protocol
- **Physical System (`white_dwarf` ODE):** With $y = (\varphi, \varphi')$,
  $$f(t, y) = \left(y_2, \; -\left(y_1^2 - C\right)^{3/2} - \frac{2 y_2}{t + 0.5}\right), \qquad y_0 = (1, 0), \quad C = 0.001, \quad t \in [0, 5]$$
  Notice the shifted denominator `t + 0.5` in the pinned experiment script (avoiding the Lane–Emden coordinate singularity at $t = 0$).
- **Reversible Coupled Euler Equations (`h = 0.005`, `1,000` steps, $\lambda = 0.999$, $z_0 = y_0$):** Writing $\Psi_h(t, u) = h f(t, u)$:
  $$\text{Forward: } \quad y_{n+1} = \lambda(y_n - z_n) + z_n + \Psi_h(t_n, z_n), \qquad z_{n+1} = z_n - \Psi_{-h}(t_{n+1}, y_{n+1})$$
  $$\text{Inverse: } \quad z_n = z_{n+1} + \Psi_{-h}(t_{n+1}, y_{n+1}), \qquad y_n = z_n + \frac{y_{n+1} - z_n - \Psi_h(t_n, z_n)}{\lambda}$$
- **Neural Architecture & Objective:** $f_\theta(t, y) = W_2 \tanh(W_1 [t, y] + b_1) + b_2$ (`hidden_size = 10`, `float64`), trained with `AdamW` (`lr = 1e-2`, `weight_decay = 1e-5`) to minimize trajectory MSE over all `1,000` saved steps and both components.
- **Protocol Boundaries:** `Seeds = (0, 1, 2)` | `Precision = JAX x64 (float64)` | `Schedule = 1 warm-up JIT update + 1,000 timed updates (CUDA sync)` | `Matched GPU = single NVIDIA L4`.

### 2.2 Formula-to-Code 1-to-1 Mapping Table (Strict Zero-Copy Pin Citations)

> *Compliance note: Because `sammccallum/reversible-solvers@344f9143` contains no license file, upstream logic is analyzed strictly via pinned URL citations and independent re-derivations rather than copied code.*

| Paper Equation / Protocol Step | Mathematical Meaning | Pinned Upstream File & Lines | Human Audit Finding (Parity / Discrepancy) |
|---|---|---|---|
| White-dwarf RHS & shifted singularity | $y' = (y_2, -(y_1^2 - 0.001)^{3/2} - 2 y_2 / (t + 0.5))$ | [`white_dwarf.py:17-24`](https://github.com/sammccallum/reversible-solvers/blob/344f914399ed4cd4d823d18e0a12d67ba5a75c88/dynamical_systems/experiments/white_dwarf/white_dwarf.py#L17-L24) | Exact match; target and candidate trajectories share the same adjoint per fit (`L38-63`). |
| CLI `--adjoint` & `--checkpoints 44` | Reversible (2 states) vs Recursive (44 checkpoints), `x64` | [`white_dwarf.py:14,27-42`](https://github.com/sammccallum/reversible-solvers/blob/344f914399ed4cd4d823d18e0a12d67ba5a75c88/dynamical_systems/experiments/white_dwarf/white_dwarf.py#L14-L42), [`run_checkpointed.sh:3-13`](https://github.com/sammccallum/reversible-solvers/blob/344f914399ed4cd4d823d18e0a12d67ba5a75c88/dynamical_systems/experiments/white_dwarf/run_checkpointed.sh#L3-L13) | Reversible ignores CLI `--checkpoints 1`; our audit checks `--seed` order symmetry and pinned fresh subprocess isolation per fit. |
| Forward & inverse coupled Euler VJP | Two-state forward coupled map & backward analytic inverse | [`diffrax/_adjoint.py:1106,1163-1173,1257-1293`](https://github.com/sammccallum/diffrax/blob/759aaa65be98804d031cebf4e5cb25b2dec96126/diffrax/_adjoint.py#L1163-L1173), [`L973-1043`](https://github.com/sammccallum/diffrax/blob/759aaa65be98804d031cebf4e5cb25b2dec96126/diffrax/_adjoint.py#L973-L1043) | Independently verified via our NumPy algebraic inverse test (`atol <= 3e-16`) + GPU direct JAX autodiff comparison in `float32` & `float64` ([`benchmark_white_dwarf.py`](claims/white_dwarf_euler/src/benchmark_white_dwarf.py)). |
| Warm-up update, timing & `best_loss` | 1 JIT warm-up update outside timer, then min pre-update loss (`cap=100`) | [`_training.py:61-81`](https://github.com/sammccallum/reversible-solvers/blob/344f914399ed4cd4d823d18e0a12d67ba5a75c88/dynamical_systems/reversible/_training.py#L61-L81) | **Audit separation:** Harness logs `first_update_s`, `timed_training_s`, `best_loss`, `last_timed_pre_update_loss`, and `final_loss` (evaluated post-update) cleanly via `jax.block_until_ready`. |
| State retention vs residuals | `SaveAt(steps=True)` trajectory storage vs reversible residuals | [`diffrax/_adjoint.py:902-910`](https://github.com/sammccallum/diffrax/blob/759aaa65be98804d031cebf4e5cb25b2dec96126/diffrax/_adjoint.py#L902-L910) | Reversible residuals also store step time sequence on top of the 2 terminal states; our harness separately instruments host RSS & JAX peak allocator bytes. |

### 2.3 Verified Paper-vs-Code Discrepancies & Implementation Traps
1. **State Count Does Not Equal Host/Process Memory:** While the algorithm retains `2` states vs `44` checkpoints (`22×` ratio), `SaveAt(steps=True)` already materializes all `1,000` trajectory outputs for the trajectory MSE loss, and on a 2D width-10 MLP, host runtime + XLA execution footprints dominate process RSS.
2. **Pre-Update `best_loss` vs Post-Update `final_loss`:** Section 3.1 cites mean final loss `~9e-5`, whereas `_training.py` tracks the running minimum *pre-update* objective across timed steps. Recording both resolves potential ambiguity without guessing.
3. **Target Non-Identicality Across Methods:** Because `coupling = 0.999` subtly perturbs coupled Euler from plain `0.005`-step Euler, the reversible and recursive targets (`seed=0` initial loss `0.785845` vs `0.786072`) differ slightly (~`2e-4` on step 0), which must be kept explicit when comparing losses side by side.

---

## 3. Pass 3 (2–3 h): Virtual Re-Implementation, 4-Dimension Audit & Observed Evidence

### 3.1 Closed-Book Virtual Re-Implementation Contrast
- **From-scratch design:** To fairly benchmark reversible vs checkpointed adjoints, one would enforce (a) a single shared high-precision reference trajectory target for both arms, (b) an independent direct-autodiff discrete gradient test across multiple precisions before running multi-minute trainings, and (c) separate instrumentation of compile/warm-up latency, GPU kernel execution, JAX peak allocator bytes, and host RSS.
- **Contrast with authors' design:** The source benchmark generates method-specific targets (coupling the reversible perturbation into ground truth) and focuses on wall-clock runtime plus theoretical stored states (`2` vs `44`), making independent discrete gradient verification and explicit compile/memory breakdown high-value additions.

### 3.2 Four-Dimension Reviewer Audit
1. **Assumption Audit:** Exact algebraic inversion requires $y$ inversion division by $\lambda$ to remain numerically well-conditioned (`l = 0.999` keeps condition bounded here, whereas smaller $\lambda$ amplifies reverse-time floating-point noise in `float32`). Stiff vector fields or long integration horizons can still accumulate `float32` reconstruction drift—motivating mandatory `float64` (`JAX_ENABLE_X64=1`).
2. **Baseline Fairness Audit:** Both arms run identical seeds (`0, 1, 2`), identical optimizer hyperparameters (`AdamW 1e-2 / 1e-5`), fresh XLA processes per fit, and explicit CUDA synchronization (`jax.block_until_ready`). Recursive checkpoint count `44` matches standard $\approx \sqrt{2 \times 1000}$ binomial memory sizing.
3. **Metric & Tradeoff Audit:** Across three paired L4 runs excluding the pilot (`seeds 0, 1, 2`), reversible Euler delivered a **`3.181 ± 0.034×`** wall-clock speedup (`92.957 ± 0.713 s` vs `295.723 ± 0.985 s`, saving **`202.766 ± 1.656 s`** per pair), falling squarely inside one published SD of both Table 1 Euler means (`1.5 ± 0.3` and `5.2 ± 0.7 min`) and exceeding the `2.5×` floor on all three pairs (`3.221×`, `3.161×`, `3.163×`). Yet **peak host process RSS remained virtually constant at `1.05–1.07 GiB`** (`1.054 ± 0.001 GiB` vs `1.069 ± 0.002 GiB`) and JAX device allocator peaks were tiny (`108,032 B` vs `103,168 B`). On low-dimensional Neural ODEs, reversible adjoints win by **eliminating recomputation time**, not shrinking host process RAM.
4. **Research Transfer Hook (`ApexPINN` / Follow-up SciML):**
   > *Transfer hypothesis:* When incorporating Neural ODE or differentiable trajectory rollouts inside `ApexPINN` under `float64` precision on GPU, replace recursive checkpointing with a reversible discrete adjoint **after** running a small discrete autodiff parity check (`atol <= 2e-12`), capturing `~3.2×` faster backpropagation—and reserve physical memory-saving claims for higher-dimensional spatial states where solver buffers dominate runtime overhead.

### 3.3 Human-Led Independent Checks & Verified Three-Seed Measurements
> **Zero-fabrication status:** All values below are verified measurements from `white-dwarf-sweep-v1` (Modal app `ap-yJG1Z3fOe7Qf5CT7jtTKUj`, `0.457513 GPU-hours` incl. pilot, `$0.4584` pre-credit total usage) documented in [`claims/white_dwarf_euler/results.json`](claims/white_dwarf_euler/results.json) and [`claims/white_dwarf_euler/logs/sweep-complete.json`](claims/white_dwarf_euler/logs/sweep-complete.json).

- **Executed Preflight & Independent Gradient Parity Checks (Verified):**
  - Offline NumPy tests ([`tests/test_white_dwarf_audit.py`](tests/test_white_dwarf_audit.py)): **`9/9` passed** (`3e-16` algebraic inverse round-trip, `2e-15` discrete adjoint vs direct chain rule, `1e-9` centered finite difference), plus `py_compile`, workspace hygiene checks, and all non-consent static validator gates.
  - **L4 GPU Discrete Gradient Parity ([`pilot-seed-0-gradient.log`](claims/white_dwarf_euler/logs/pilot-seed-0-gradient.log), 8 steps of `y' = -0.4 y`, `y0 = 0.7`):**
    - `float32`: max forward error `8.57e-8`, max gradient error **`1.192e-7`** (tolerance `2.0e-6` -> **PASS**)
    - `float64`: max forward error `1.67e-16`, max gradient error **`2.220e-16`** (tolerance `2.0e-12` -> **PASS**)
- **Verified Three-Seed L4 Sweep Results (`Mean ± Sample SD (n−1)` over fresh `seeds 0, 1, 2`; pilot excluded):**

| Metric (NVIDIA L4, `float64`) | Paper Anchor (`3 seeds`) | Reversible Euler (`2 states`) | Recursive Euler (`44 checkpoints`) | Audit Verification |
|---|---:|---:|---:|---|
| Stored States / Checkpoints | `2` vs `44` | **`2`** (`l=0.999`) | **`44`** | Exact `22×` state-count reduction |
| First Warm-up + JIT Update (`first_update_s`) | — | **`1.775 ± 0.032 s`** | **`3.156 ± 0.051 s`** | XLA compile isolated outside timer |
| **Timed Training (`1,000` updates)** | `1.5 ± 0.3` (`90±18 s`) vs `5.2 ± 0.7 min` (`312±42 s`) | **`92.957 ± 0.713 s`** (`1.549 min`) | **`295.723 ± 0.985 s`** (`4.929 min`) | **Both means within 1 paper SD (`3.181 ± 0.034×` speedup)** |
| Paired Seconds Saved (`recursive − reversible`) | `> 2.5×` floor | **`202.766 ± 1.656 s`** | — | Seed ratios: `3.221×`, `3.161×`, `3.163×` |
| Best Timed Pre-Update MSE (`best_loss`, `×10⁻⁵`) | `~9 × 10⁻⁵` | `8.660 ± 3.156` | `8.791 ± 3.058` | Seed-wise min pre-update objective |
| Post-Update Final MSE (`final_loss`, `×10⁻⁵`) | `~9 × 10⁻⁵` | **`8.645 ± 3.148`** | **`8.775 ± 3.051`** | Both within `5e-6` of `9e-5` (paired diff `1.30e-6 ± 1.01e-6`) |
| Peak Process RSS (`ru_maxrss`) | — | `1.054 ± 0.001 GiB` (`1,132,149,419 B`) | `1.069 ± 0.002 GiB` (`1,148,066,475 B`) | Host RSS `1.05–1.07 GiB` across all 6 fits |
| Peak JAX GPU Allocator Usage | — | `108,032 ± 0 B` | `103,168 ± 0 B` | Runtime dominates small 2D ODE buffers |

- **Alternating Order, Recovery & Scope Notes:** Seeds `0` and `2` ran reversible first and seed `1` ran recursive first inside isolated fresh processes (`JAX_ENABLE_X64=1`). Local recovery tests confirmed completed fits skip idempotently and interrupted fits restart cleanly; live cloud GPU preemption was **`NOT RUN`**. Pending administrative gates are strictly owner `consent` (`license`, `pii_scrubbed`, `terms_accepted`), Space logbook page, canonical claim registry check, and sanitized agent trace link.

---

## 4. External Output Conversion Card (LinkedIn & Resume Asset)

- **30-Second LinkedIn Hook (Counter-Intuitive Systems Insight):**
  > *"How much memory—and how much time—does a 2-state reversible ODE solver actually save over 44-checkpoint backpropagation? Across 3 paired seeds on NVIDIA L4 GPUs running a white-dwarf Neural ODE benchmark, cutting solver states by 22× left process RSS essentially flat (1.054 vs 1.069 GiB)—while speeding up 1,000-step GPU training by 3.18× (`93.0 s` vs `295.7 s`) with `2.2e-16` float64 discrete gradient parity."*
- **Original Diagnostic Figures (`figures/`):**
  - Plot 1: [`white_dwarf_runtime_vs_states.png`](figures/white_dwarf_runtime_vs_states.png) (Seed-paired training runtime vs stored state count `2` vs `44`, isolating XLA warm-up and host RSS; backing CSV [`white_dwarf_runtime_vs_states.csv`](figures/white_dwarf_runtime_vs_states.csv))
  - Plot 2: [`white_dwarf_loss_comparison.png`](figures/white_dwarf_loss_comparison.png) (Seed-paired pre-update `best_loss` vs post-update `final_loss` across reversible and recursive solvers; backing CSV [`white_dwarf_loss_comparison.csv`](figures/white_dwarf_loss_comparison.csv))
- **Author / Community Discussion Prompt:** Share the 3-seed paired L4 runtime, `1.05–1.07 GiB` RSS, and `2.2e-16` float64 gradient audit with Sam McCallum and James Foster, and ask at what state dimension $D$ and horizon $N$ Diffrax's `ReversibleAdjoint` flips from a *recomputation-time win* to a *device-VRAM bottleneck breaker*.
- **Resume Bullet Draft:**
  > *"Benchmarked reversible (2-state) vs. 44-checkpoint recursive adjoint Neural ODEs in JAX/Diffrax (`x64`) on NVIDIA L4 GPUs across three paired seeds (`0.46 GPU-h`, zero vendored code), verifying discrete gradient parity to `1.19e-7` (float32) / `2.22e-16` (float64) against direct autodiff, isolating XLA compile overhead, and quantifying a `3.18 ± 0.03×` training speedup (`93.0 s` vs `295.7 s`) alongside `1.05–1.07 GiB` process RSS."*

---

## Secondary High-Dimensional Scaling & Precision Crossover Audit (`scaling-crossover-v1`)

To resolve the scaling question raised above—where `ReversibleAdjoint` flips from runtime win to memory-saving regime and how `float32` vs `float64` behave over longer horizons—we implemented an original, vendor-free scaling benchmark in [`reversible_scaling.py`](reversible_scaling.py) (`28` training benchmarks + `32` discrete gradient audits on Modal NVIDIA L4, app `ap-t66FLQ7eHJ3ZAHNty8bryF`, controller wall time `2,719.477 s`, recorded billing **`$1.01813686`**), keeping [`claims/white_dwarf_euler/results.json`](claims/white_dwarf_euler/results.json) unchanged.

- **VRAM Scaling Crossover (`SaveAt(t1=True)`, `B = 256`, `N = 1,000`):** In `float32`, an `~64 MiB` XLA allocator floor hides checkpoint savings until `D >= 128`, above which `recursive_full (1,000 checkpoints)` climbs to **`529.03 MiB`** vs **`77.02 MiB`** (`6.87×`). In `float64`, `reversible` stays `60.12×` smaller than `recursive_full` at `D=32` (`1.070 vs 64.300 MiB`) and saves **`~1,015 MiB` (`~0.99 GiB`)** at `D=512` (`46.066` vs `165.048` [`3.58×`] vs `1,061.048 MiB` [`23.03×`]). Conversely, under `SaveAt(steps=True)` at `D=512 float64`, materializing all `1,000` output steps dominates (`4,056.12` vs `3,100.11 MiB` VRAM, `11.87–11.88 GiB` host RSS).
- **L4 Compute Crossover (Speedup Reversal Under `float64`):** In `float32`, `reversible` remains faster than `recursive_44` across all `D` (`2.34×` at `D=2` narrowing to `1.37×` at `D=512`), though `recursive_full` runs fastest (`90.8–167.8 ms`). In `float64`—where double-precision execution ran `~29.2×` slower than `float32` at `D=512` (`8,594.7 ms` vs `294.3 ms`)—double-precision backward recomputation flips `reversible` from **`1.02×` at `D=2`** to **`0.93×` (`D=32`), `0.79×` (`D=128`), and `0.66×` (`D=512`, `8.59 s` vs `5.70 s`)**; hardware without high FP64 throughput pays a severe compute penalty for reversible backpropagation at larger state widths.
- **Horizon Gradient Parity (`N ∈ {8, 100, 500, 1,000}`):** `float64` relative L2 gradient error stayed at **`2.19e-16–4.09e-15`** across all `D` and `N`, whereas `float32` stayed at **`1.05e-6–1.01e-5`** (`D=2`) and **`3.01e-4–5.20e-4`** (`D >= 32`, `cos_sim >= 0.99999990`). See [`figures/reversible_scaling_vram_runtime.png`](figures/reversible_scaling_vram_runtime.png), [`figures/reversible_precision_gradient_drift.png`](figures/reversible_precision_gradient_drift.png), backing CSVs, and [NOTES.md](NOTES.md#secondary-high-dimensional-scaling--precision-crossover-audit-scaling-crossover-v1).
