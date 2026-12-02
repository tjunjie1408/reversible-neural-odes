# White-dwarf Euler reproduction card

Sam McCallum and James Foster, [Efficient, Accurate and Stable Gradients for Neural ODEs](https://arxiv.org/html/2410.11648v2).

## Pass 1 — Claim and scope

- A Neural ODE learns a vector field by differentiating a loss through the numerical solve. Recursive checkpointing saves selected states and recomputes intermediates during backpropagation. Reversible Euler evolves two coupled states and reconstructs earlier states during the backward solve.
- Table 1 reports **1.5 ± 0.3 minutes** for reversible Euler with **two states** and **5.2 ± 0.7 minutes** for recursive Euler with **44 checkpoints**. The bundled logs reproduce the paper's Euler standard deviations using population SDs across three repeats. The paper reports a dual NVIDIA RTX A6000 (48 GB) system. Section 3.1 also reports a shared mean final loss of approximately \(9\times 10^{-5}\). The source logs a minimum pre-update loss, so collect both loss definitions. [Paper, Appendix C](https://arxiv.org/html/2410.11648v2#A3) · [Pinned Euler logs](https://github.com/sammccallum/reversible-solvers/blob/344f914399ed4cd4d823d18e0a12d67ba5a75c88/dynamical_systems/experiments/white_dwarf/data/white_dwarf_euler.txt)
- The replay covers the Euler pair and three paired initializations. Use the direction and magnitude of the paired timing differences and the loss curves to assess transfer to a matched L4. The published minutes depend on the original hardware and software.

## Pass 2 — Formula-to-code audit

Write \(\Psi_h(t,u)\) for the base Euler *increment* \(h f(t,u)\). For the pinned source \(\lambda=0.999\) and \(z_0=y_0\).

| Formula or contract | Pinned upstream file and lines |
| --- | --- |
| White dwarf, \(y=(\varphi,\varphi')\) and \(f(t,y)=(y_2,-(y_1^2-C)^{3/2}-2y_2/(t+0.5))\). The shifted denominator is part of the source replay. | [`white_dwarf.py:17–24`](https://github.com/sammccallum/reversible-solvers/blob/344f914399ed4cd4d823d18e0a12d67ba5a75c88/dynamical_systems/experiments/white_dwarf/white_dwarf.py#L17-L24) |
| \(y_0=(1,0)\), \(C=0.001\), \(T=5\), \(h=0.005\), 1,000 updates after warm-up. The target and prediction use the same adjoint configuration within a fit. | [`white_dwarf.py:38–63`](https://github.com/sammccallum/reversible-solvers/blob/344f914399ed4cd4d823d18e0a12d67ba5a75c88/dynamical_systems/experiments/white_dwarf/white_dwarf.py#L38-L63) |
| x64 and source CLI: `--adjoint reversible --checkpoints 1 --key SEED` or `--adjoint recursive --checkpoints 44 --key SEED`. Reversible ignores the CLI checkpoint flag. | [`white_dwarf.py:14, 27–42`](https://github.com/sammccallum/reversible-solvers/blob/344f914399ed4cd4d823d18e0a12d67ba5a75c88/dynamical_systems/experiments/white_dwarf/white_dwarf.py#L14-L42) · [`run_checkpointed.sh:3–13`](https://github.com/sammccallum/reversible-solvers/blob/344f914399ed4cd4d823d18e0a12d67ba5a75c88/dynamical_systems/experiments/white_dwarf/run_checkpointed.sh#L3-L13) |
| \(f_\theta(t,y)=W_2\tanh(W_1[t,y]+b_1)+b_2\), hidden width 10 in the experiment. | [`reversible/_models.py:24–41`](https://github.com/sammccallum/reversible-solvers/blob/344f914399ed4cd4d823d18e0a12d67ba5a75c88/dynamical_systems/reversible/_models.py#L24-L41) |
| Mean squared error over the saved trajectory and both state components. AdamW uses learning rate \(10^{-2}\) and weight decay \(10^{-5}\). | [`reversible/_training.py:9–29, 42–59`](https://github.com/sammccallum/reversible-solvers/blob/344f914399ed4cd4d823d18e0a12d67ba5a75c88/dynamical_systems/reversible/_training.py#L9-L59) |
| Reversible wrap and initial auxiliary state \(z_0=y_0\). \(y_{n+1}=\lambda(y_n-z_n)+z_n+\Psi_h(t_n,z_n)\), \(z_{n+1}=z_n-\Psi_{-h}(t_{n+1},y_{n+1})\). | [`diffrax/_adjoint.py:1106`](https://github.com/sammccallum/diffrax/blob/759aaa65be98804d031cebf4e5cb25b2dec96126/diffrax/_adjoint.py#L1106) · [`:1163–1173`](https://github.com/sammccallum/diffrax/blob/759aaa65be98804d031cebf4e5cb25b2dec96126/diffrax/_adjoint.py#L1163-L1173) · [`:1257–1293`](https://github.com/sammccallum/diffrax/blob/759aaa65be98804d031cebf4e5cb25b2dec96126/diffrax/_adjoint.py#L1257-L1293) |
| Inverse: \(z_n=z_{n+1}+\Psi_{-h}(t_{n+1},y_{n+1})\), \(y_n=z_n+(y_{n+1}-z_n-\Psi_h(t_n,z_n))/\lambda\). The backward sweep propagates vector–Jacobian products and sums both initial-state gradient paths. | [`diffrax/_adjoint.py:973–1043`](https://github.com/sammccallum/diffrax/blob/759aaa65be98804d031cebf4e5cb25b2dec96126/diffrax/_adjoint.py#L973-L1043) |
| Timing and loss: a warm-up update precedes the timed loop. The file records the smallest timed pre-update loss, initialized at 100. The final model is solved afterward. | [`reversible/_training.py:61–81`](https://github.com/sammccallum/reversible-solvers/blob/344f914399ed4cd4d823d18e0a12d67ba5a75c88/dynamical_systems/reversible/_training.py#L61-L81) |

## Pass 3 — Replay and independent checks

1. **Pair the runs.** Confirm the same GPU class, package pins, x64, initial seed, step count, optimizer, and logging cadence. The environment pins were chosen for compatibility with the archived fork. The experiment has no published lock for this subproject. Preserve the source's method-specific target generation. The coupled reversible steps and plain Euler can produce different target trajectories, which limits any claim about their losses under a shared target.
2. **Time the same work.** Block on target generation and optimizer initialization first. Report the first JIT invocation plus its completed update as `first_update_s`. Time 1,000 updates with device synchronization and equal logging cadence. Evaluate the final trajectory after the timer. Record the three paired differences and per-method mean and standard deviation. Initialization, compilation and training measurements require a real fit.
3. **Track loss at the correct model state.** `best_loss` follows the source minimum across the 1,000 timed pre-update losses. `last_timed_pre_update_loss` is the objective before the last optimizer update. `final_loss` reevaluates trajectory MSE at the parameters obtained after that update. Compare both measures with each other and with the number in Section 3.1.
4. **Audit state accounting.** Confirm the two reconstructed state components and the 44-checkpoint configuration against the source. `SaveAt(steps=True)` retains trajectory outputs, and the fork also records step times in its reversible residuals. Allocator peaks can reflect solver buffers, compilation, model and optimizer state, and the allocator policy. Process RSS is a host-side lifetime peak. Log optional byte counts separately with their scope and device. [Reversible residuals](https://github.com/sammccallum/diffrax/blob/759aaa65be98804d031cebf4e5cb25b2dec96126/diffrax/_adjoint.py#L902-L910)
5. **Check the discrete gradient directly.** Use the fork's `ReversibleAdjoint` against JAX differentiation through the same eight coupled Euler steps on \(y'=a y\), with a loss over the saved states. Check forward parity first, then gradients with respect to \(a\) and \(y_0\), for float32 and float64. The NumPy unit test separately reconstructs states and compares the resulting parameter gradient to a forward-mode chain rule and centered finite differences. This tests the discrete adjoint on a small case. Long-horizon reconstruction can still accumulate floating-point error.

## Observed results on NVIDIA L4

The detached run `white-dwarf-sweep-v1` completed a seed-0 pilot and six fresh float64 fits. Each fit ran in a fresh process. Seeds 0 and 2 ran reversible Euler first, and seed 1 ran recursive Euler first. The table reports means and sample SDs over the three fresh pairs.

| Metric | Reversible Euler | Recursive Euler |
| --- | ---: | ---: |
| Stored solver states | 2 | 44 |
| First synchronized update including JIT (s) | 1.775 ± 0.032 | 3.156 ± 0.051 |
| 1,000 timed updates (s) | 92.957 ± 0.713 | 295.723 ± 0.985 |
| Best pre-update MSE (×10⁻⁵) | 8.660 ± 3.156 | 8.791 ± 3.058 |
| Final post-update MSE (×10⁻⁵) | 8.645 ± 3.148 | 8.775 ± 3.051 |
| Peak process RSS (GiB) | 1.054 ± 0.001 | 1.069 ± 0.002 |
| JAX allocator peak (bytes) | 108,032 | 103,168 |

Reversible Euler saved **202.766 ± 1.656 s** per pair. The speedups for seeds 0, 1, and 2 were 3.221×, 3.161×, and 3.163×, for a mean of 3.18× on L4 versus 3.50× from the authors' per-seed Euler logs. The averaged timings fall within one published SD of both Table 1 Euler means. All three Euler pairs exceeded 2.5×. The paper's cross-solver claim of “at least 2.5× faster” sits in tension with the RK4 column, where the published means give 4.95 / 2.2 = 2.25×. The `verified` verdict covers the Euler runtime and stored-state comparison. The paper gives the checkpoint scaling as \(c\sim\sqrt{n}\). Our explanatory estimate \(\sqrt{2n}\approx44\) at \(n=1{,}000\) puts the setting in context. [Paper, Section 3.1 and Table 1](https://arxiv.org/html/2410.11648v2#S3.SS1)

All six `best_loss` values match the bundled Euler logs to all eight printed decimal places. Both mean post-update losses fall within half the last reported digit (`5e-6`) of the Section 3.1 reference `9e-5`. The paired post-update MSE gap (recursive minus reversible) averaged `1.30e-6` with a sample SD of `1.01e-6`. Each method follows the pinned source's target generation, so this gap combines the effects of training and target discretization. The 22× ratio applies to stored solver states. Peak JAX GPU allocator usage was 4.7% higher for reversible Euler (108,032 B vs 103,168 B), and host process RSS ranged from 1.05 to 1.07 GiB across both methods. The JAX counter was sampled after the timed loop and before final evaluation.

The pilot's scalar gradient comparison passed on the L4. The maximum forward and gradient errors were `8.57e-8` and `1.19e-7` in float32 (tolerance `2e-6`), and `1.67e-16` and `2.22e-16` in float64 (tolerance `2e-12`). The scope is eight coupled Euler steps on the test equation.

The sum of Modal's `execution_time_seconds` for the three fresh pairs was 1,225.849412 s (408.353739 + 409.190254 + 408.305419). This is the manifest's `runtime_s`. The [completion marker](claims/white_dwarf_euler/logs/sweep-complete.json) sums the timers inside the workers to 1,225.846644189 s, a 2.767811 ms difference across the three calls. With the pilot, Modal recorded 1,647.047509 s of GPU function execution (0.457513 GPU-hours). [Per-fit results](claims/white_dwarf_euler/results.json)

## Secondary High-Dimensional Scaling & Precision Crossover Audit (`scaling-crossover-v1`)

The [scaling benchmark](reversible_scaling.py) uses a coupled nonlinear damped oscillator with dimensions 2, 32, 128, and 512, batch size 256, and 1,000 steps at `dt=0.005`. Each point is a single run with seed 0 and 50 timed AdamW updates after one warm-up. Modal L4 run `scaling-crossover-v1` produced 28 training benchmarks and 32 gradient comparisons. Its controller reported 2,719.477 s in the Volume completion marker and Modal recorded $1.01813686 for app `ap-t66FLQ7eHJ3ZAHNty8bryF`.

| Dimension & Precision (`SaveAt(t1=True)`) | Reversible VRAM (MiB) | Recursive-44 VRAM (MiB) | Recursive-1000 VRAM (MiB) | Full / Rev VRAM | Rev / Rec-44 / Rec-Full (`ms/update`) | Speedup vs Rec-44 |
|---|---:|---:|---:|---:|---|---:|
| `D=2, float32` | `64.08` | `80.11` | `64.08` | `1.00×` | `150.81 / 353.59 / 90.83` | `2.34×` |
| `D=32, float32` | `64.22` | `80.22` | `64.22` | `1.00×` | `128.17 / 299.29 / 91.20` | `2.34×` |
| `D=128, float32` | `65.38` | `81.38` | `129.20` | `1.98×` | `160.87 / 331.89 / 108.31` | `2.06×` |
| `D=512, float32` | `77.02` | `92.00` | **`529.03`** | **`6.87×`** | `294.30 / 402.25 / 167.84` | `1.37×` |
| `D=2, float64` | `0.323` | `0.490` | `8.029` | `24.88×` | `515.63 / 524.68 / 269.91` | `1.02×` |
| `D=32, float64` | `1.070` | `8.300` | `64.300` | **`60.12×`** | `560.73 / 519.03 / 297.93` | **`0.93×`** |
| `D=128, float64` | `6.000` | `34.502` | `258.514` | `43.09×` | `994.51 / 788.52 / 481.49` | **`0.79×`** |
| `D=512, float64` | **`46.066`** | `165.048` | **`1,061.048`** | **`23.03×`** (`3.58×` vs 44) | `8,594.66 / 5,699.21 / 3,744.30` | **`0.66×`** |

- **`SaveAt(steps=True)` contrast (`float64`):** Materializing all `1,000` intermediate states eliminates adjoint memory savings—at `D=2`, both `reversible` and `recursive_44` plateau at `20.028` vs `20.029 MiB`; at `D=512`, full trajectory buffers push allocator usage to `4,056.12 MiB` (`reversible`) vs `3,100.11 MiB` (`recursive_44`), with `11.87–11.88 GiB` (`12.75–12.76 GB`) host RSS.
- **Precision and horizon audit.** For each dimension and precision, compare the reversible adjoint with direct `jax.lax.scan` autodiff at that same precision for 8, 100, 500, and 1,000 steps. The batch size is 16, the coupling is 0.999, and initialization uses the same seed-0 scheme in each run. All 48 comparisons returned finite gradients. On L4 the archived `default_tf32` runs had `3.01e-4–5.20e-4` relative L2 error at eight steps for dimensions 32–512 and stayed at the same order of magnitude through 1,000 steps. The new `highest_fp32` runs yielded `1.96e-7–2.05e-7` at eight steps and `9.73e-6–1.73e-5` at 1,000 steps over the same dimensions. This supports TF32 matmul as the source of the elevated short-horizon error and shows the remaining horizon-dependent error under IEEE FP32 matmul. The archived `float64` runs stayed within `2.19e-16–4.09e-15` over the entire grid. [Gradient figure](figures/reversible_precision_gradient_drift.png) · [CSV](figures/reversible_precision_gradient_drift.csv)

The two figure CSVs contain the inputs to the reported ratios and ranges. For runtime and allocator ratios, divide the recursive value by the reversible value at the same dimension, dtype, and save mode. For gradient ranges, group `rel_grad_l2_err` by `matmul_precision`, dimension, and horizon. To rebuild the historical tables from the point JSONs in the Modal Volume, run `python reversible_scaling.py aggregate --run-dir outputs/scaling-crossover-v1` with the downloaded `points/` directory under that run directory. The published gradient CSV appends the 16 `highest_fp32` rows from run `scaling-fp32-highest-v1` in the same schema. That follow-up used 72.359219 s of Modal function execution and cost $0.02102004 (app `ap-wI9l3n494mpF64i5zni5V6`). Run `python plot_reversible_scaling.py` offline with Matplotlib to render both figures. [Runtime and allocator CSV](figures/reversible_scaling_vram_runtime.csv) · [Gradient CSV](figures/reversible_precision_gradient_drift.csv)
