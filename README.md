# Reversible Euler for the white-dwarf Neural ODE

**Verified on NVIDIA L4 for the Table 1 Euler pair**

This workspace reproduces the Euler pair from Section 3.1 and Table 1 of [Efficient, Accurate and Stable Gradients for Neural ODEs](https://arxiv.org/html/2410.11648v2#S3.SS1). It compares reversible Euler (two augmented solver states) with recursive checkpointing (44 checkpoints), using seeds 0, 1, and 2. Each fit uses `dt=0.005`, `T=5`, float64, one warm-up update, and 1,000 synchronized timed updates.

- Experiment code is fetched at build time from [`reversible-solvers@344f914399ed4cd4d823d18e0a12d67ba5a75c88`](https://github.com/sammccallum/reversible-solvers/tree/344f914399ed4cd4d823d18e0a12d67ba5a75c88). The pinned revision has no license file. Keep the fetched checkout local and out of submission uploads.
- The environment installs the archived [`diffrax@759aaa65be98804d031cebf4e5cb25b2dec96126`](https://github.com/sammccallum/diffrax/tree/759aaa65be98804d031cebf4e5cb25b2dec96126), which provides `ReversibleAdjoint`.

## Three-seed results

Reversible Euler averaged **92.96 ± 0.71 s** per timed fit with two stored states. Recursive Euler averaged **295.72 ± 0.99 s** with 44 checkpoints. The mean paired speedup was **3.18 ± 0.03×**. The first update, including JIT, averaged 1.78 s and 3.16 s respectively. Values with uncertainty are means and sample SDs across seeds 0, 1, and 2.

Mean post-update MSE was 8.65 × 10⁻⁵ for reversible Euler and 8.78 × 10⁻⁵ for recursive Euler. Each method used its own source-generated target trajectory. Process RSS peaks were 1.05–1.07 GiB across the six fits. The state counts describe the adjoints' solver state retention.

- [Runtime and stored states](figures/white_dwarf_runtime_vs_states.png) · [CSV](figures/white_dwarf_runtime_vs_states.csv)
- [Convergence and endpoint MSE](figures/white_dwarf_loss_comparison.png) · [CSV](figures/white_dwarf_loss_comparison.csv)
- [Results and audit metrics](claims/white_dwarf_euler/results.json) · [Completed run logs](claims/white_dwarf_euler/logs/)

## Local replay

From this directory, use Bash, Git, and Python 3.12. Activate a virtual environment before installing. The CPU install works for the unit tests and the small gradient audit. On Linux with a supported NVIDIA driver, use the CUDA install for GPU timing.

```bash
# Set up once with network access.
python -m pip install -r env/requirements.txt
# On Linux/NVIDIA, use this install command for CUDA instead.
# python -m pip install -r env/requirements.txt 'jax[cuda12]==0.4.38'
bash data/fetch.sh

# Run offline.
JAX_PLATFORMS=cpu bash claims/white_dwarf_euler/run.sh --audit-only
set -o pipefail
bash claims/white_dwarf_euler/run.sh --memory 2>&1 | tee claims/white_dwarf_euler/logs/paired.log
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

The submission manifest remains a draft pending consent, license selection, and trace linkage. See the [formula-to-code audit](NOTES.md) and the [submission manifest](submission.yaml).
