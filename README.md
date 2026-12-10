---
title: NeurIPS26 repro 2410.11648
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: static
license: apache-2.0
tags:
  - neurips2026-repro
  - paper-2410.11648
---

# Reversible Euler for the white-dwarf Neural ODE

**Verified on NVIDIA L4 for the Table 1 Euler pair**

This workspace reproduces the Euler pair from Section 3.1 and Table 1 of [Efficient, Accurate and Stable Gradients for Neural ODEs](https://arxiv.org/html/2410.11648v2#S3.SS1). It compares reversible Euler (two augmented solver states) with recursive checkpointing (44 checkpoints), using seeds 0, 1, and 2. Each fit uses `dt=0.005`, `T=5`, float64, one warm-up update, and 1,000 synchronized timed updates.

- Experiment code is fetched at build time from [`reversible-solvers@344f914399ed4cd4d823d18e0a12d67ba5a75c88`](https://github.com/sammccallum/reversible-solvers/tree/344f914399ed4cd4d823d18e0a12d67ba5a75c88). The pinned revision has no license file. Keep the fetched checkout local and out of submission uploads.
- The environment installs the archived [`diffrax@759aaa65be98804d031cebf4e5cb25b2dec96126`](https://github.com/sammccallum/diffrax/tree/759aaa65be98804d031cebf4e5cb25b2dec96126), which provides `ReversibleAdjoint`.

## Three-seed results

Reversible Euler averaged **92.96 ± 0.71 s** per timed fit with two stored states. Recursive Euler averaged **295.72 ± 0.99 s** with 44 checkpoints. The mean paired speedup was **3.18 ± 0.03×**. The first update, including JIT, averaged 1.78 s and 3.16 s respectively. Values with uncertainty are means and sample SDs across seeds 0, 1, and 2.

Mean post-update MSE was 8.65 × 10⁻⁵ for reversible Euler and 8.78 × 10⁻⁵ for recursive Euler. Each method used its own source-generated target trajectory. Process RSS peaks were 1.05–1.07 GiB across the six fits. The 22× ratio measures stored solver states (44 vs two). The peak JAX GPU allocator count was 4.7% higher for reversible Euler (108,032 B vs 103,168 B).

| Metric (3 seeds `0, 1, 2`, float64, NVIDIA L4) | Paper (Table 1 / Sec. 3.1) | Reproduced (mean ± sample SD) |
|---|---:|---:|
| Reversible Euler timed training (`1,000` updates) | 90 s | 92.96 ± 0.71 s |
| Recursive Euler (44 checkpoints) timed training | 312 s | 295.72 ± 0.99 s |
| Paired speedup (recursive / reversible) | ≥ 2.5× | 3.18 ± 0.03× |
| Stored solver states (reversible vs recursive) | 2 vs 44 | 2 vs 44 |
| Post-update MSE (reversible / recursive) | ~9.0 × 10⁻⁵ | 8.65 × 10⁻⁵ / 8.78 × 10⁻⁵ |

- [Runtime and stored states](figures/white_dwarf_runtime_vs_states.png) · [CSV](figures/white_dwarf_runtime_vs_states.csv)
- [Convergence and endpoint MSE](figures/white_dwarf_loss_comparison.png) · [CSV](figures/white_dwarf_loss_comparison.csv)
- [Results and audit metrics](claims/white_dwarf_euler/results.json) · [Completed run logs](claims/white_dwarf_euler/logs/)

## Local replay

From this directory, use Bash, Git, and Python 3.12. Activate a virtual environment before installing. The CPU install works for the unit tests and the small gradient audit. On Linux with a supported NVIDIA driver, use the CUDA install for GPU timing.

```bash
# Set up once with network access.
python -m pip install -r env/requirements.txt pytest
# On Linux/NVIDIA, use this install command for CUDA instead.
# python -m pip install -r env/requirements.txt 'jax[cuda12]==0.4.38' pytest
bash data/fetch.sh

# Run offline.
python -m pytest -q tests
JAX_PLATFORMS=cpu bash claims/white_dwarf_euler/run.sh --audit-only
set -o pipefail
mkdir -p outputs && bash claims/white_dwarf_euler/run.sh --memory 2>&1 | tee outputs/paired.log
```

Set `JAX_PLATFORMS=cuda` to require a GPU. Use `--seed 0` for one pair or add `--method reversible` or `--method recursive` for one fit. The entrypoint writes JSON Lines to stdout. Compare `timed_training_s`, `best_loss`, and `final_loss` from each completed fit. The fast unit suite needs only NumPy and pytest.

## Modal

With a configured Modal account and the Modal CLI installed, run from this directory. Use a unique run ID for a fresh sweep.

```bash
run_id=white-dwarf-replay-1
modal run --detach modal_app.py::orchestrate_sweep --run-id "$run_id"
modal volume ls neurips26-reversible-odes-logs "/$run_id"
modal volume get neurips26-reversible-odes-logs "/$run_id/sweep-complete.json" ./sweep-complete.json
```

The cloud controller runs a seed-0 pilot on an L4, checks the time and estimated cost against an $8 envelope, then runs six fresh fits. The controller has a 12-hour timeout. Each pair has a 30-minute timeout and one configured retry. The GPU worker runs with network access blocked and commits each completed step to the volume. A retry skips complete steps and restarts any interrupted fit. The controller writes `sweep-complete.json` after all six fits have completed. Download log files individually on Windows.

For a standalone pilot, run `modal run modal_app.py`.

Consent, Apache-2.0 license, and agent trace linkage are recorded in [submission.yaml](submission.yaml). See the [formula-to-code audit](NOTES.md) for the complete check log.

## Secondary High-Dimensional Scaling & Precision Crossover Audit (`scaling-crossover-v1`)

The [scaling suite](reversible_scaling.py) measures runtime, allocator usage, and gradient parity on NVIDIA L4 for dimensions 2, 32, 128, and 512. Each point is a single run with seed 0.
- **JAX allocator memory vs compute crossover (`SaveAt(t1=True)`):** At `D=512 float64`, `reversible` keeps peak JAX GPU allocator memory at **`46.07 MiB`** vs `recursive_44` `165.05 MiB` (`3.58×`) and `recursive_full` `1,061.05 MiB` (`23.03×`), and in `float32` keeps `77.02 MiB` vs `recursive_44` `92.00 MiB` (`1.19×`) and `recursive_full` `529.03 MiB` (`6.87×`)—whereas `SaveAt(steps=True)` hides those savings behind `3,100–4,056 MiB (3.03–3.96 GiB)` JAX trajectory buffers. On L4, `reversible` beats `recursive_44` in `float32` runtime across all tested `D` (`2.34× -> 1.37×`), but reverses under `float64` recomputation overhead for `D >= 32` (`1.02× -> 0.93× -> 0.79× -> 0.66×`).
- **Precision parity:** At dimensions 32–512 the default float32 matmul path already had `3.01e-4–5.20e-4` relative L2 gradient error after eight steps. On L4, requesting IEEE FP32 matmuls (`--matmul-precision highest`) reduced that to `1.96e-7–2.05e-7` at eight steps and gave `9.73e-6–1.73e-5` at 1,000 steps. This supports TF32 as the source of the elevated short-horizon error. Float64 stayed within `2.19e-16–4.09e-15` across all dimensions and horizons. [Gradient figure](figures/reversible_precision_gradient_drift.png) · [CSV](figures/reversible_precision_gradient_drift.csv) · [Audit notes](NOTES.md#secondary-high-dimensional-scaling--precision-crossover-audit-scaling-crossover-v1)

Install Matplotlib during setup with `python -m pip install matplotlib`. Then run `python plot_reversible_scaling.py` offline to render both scaling figures from their CSVs. [Runtime and allocator figure](figures/reversible_scaling_vram_runtime.png) · [CSV](figures/reversible_scaling_vram_runtime.csv)
