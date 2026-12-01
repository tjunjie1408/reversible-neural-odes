# Reversible Euler for the white-dwarf Neural ODE

**Initialized — experiments not run yet**

This workspace reproduces the Euler pair from Section 3.1 and Table 1 of [Efficient, Accurate and Stable Gradients for Neural ODEs](https://arxiv.org/html/2410.11648v2#S3.SS1). It compares reversible Euler (two augmented solver states) with recursive checkpointing (44 checkpoints), using seeds 0, 1, and 2. Each fit uses `dt=0.005`, `T=5`, float64, one warm-up update, and 1,000 synchronized timed updates.

- Experiment code is fetched at build time from [`reversible-solvers@344f914399ed4cd4d823d18e0a12d67ba5a75c88`](https://github.com/sammccallum/reversible-solvers/tree/344f914399ed4cd4d823d18e0a12d67ba5a75c88). The pinned revision has no license file. Keep the fetched checkout local and out of submission uploads.
- The environment installs the archived [`diffrax@759aaa65be98804d031cebf4e5cb25b2dec96126`](https://github.com/sammccallum/diffrax/tree/759aaa65be98804d031cebf4e5cb25b2dec96126), which provides `ReversibleAdjoint`.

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

With a configured Modal account and the Modal CLI installed, run from this directory.

```bash
modal run modal_app.py
modal run modal_app.py --sweep
# Set run_id to the identifier printed by the run.
modal volume get neurips26-reversible-odes-logs "/$run_id" "./outputs/$run_id"
```

The default runs the gradient audit and both methods for seed 0 on an L4. The `--sweep` command starts its own pilot, then runs six fresh fits if the pilot wall time leaves sufficient headroom. The wrapper uses per-pair timeouts, zero configured retries, and a conservative **$8 estimated run budget**. Confirm workspace pricing and actual spend in Modal. Each invocation prints its unique log directory.

See [NOTES.md](NOTES.md) for the formula-to-code audit and loss definitions. The [submission manifest](submission.yaml) is a draft pending fit evidence and submitter consent.
