from pathlib import Path
import subprocess
import time
from uuid import uuid4

import modal

ROOT = Path(__file__).resolve().parent
WORKDIR = "/reproduction"
ENTRYPOINT = "claims/white_dwarf_euler/run.sh"
SOURCE = "claims/white_dwarf_euler/src/benchmark_white_dwarf.py"
OUTPUT = Path("/run-logs")
GPU = "L4"
CPU = 2
MEMORY_MIB = 8192
PAIR_TIMEOUT_S = 1800
BUDGET_USD = 8.0
# Base rates per second from modal.com/pricing. Price two physical cores conservatively.
ESTIMATED_USD_PER_S = 0.000222 + CPU * 0.0000131 + (MEMORY_MIB / 1024) * 0.00000222
SETUP_RESERVE_USD = 1.0

app = modal.App("neurips26-reversible-odes")
volume = modal.Volume.from_name("neurips26-reversible-odes-logs", create_if_missing=True)
image = (
    modal.Image.from_registry(
        "python:3.12-bookworm@sha256:5f0cc9bc924d72614831d2b1575de5d7c4114609a0d42ca60dfc2f0abca10dd6"
    )
    .workdir(WORKDIR)
    .add_local_file(ROOT / "env/requirements.txt", f"{WORKDIR}/env/requirements.txt", copy=True)
    .run_commands("python -m pip install -r env/requirements.txt 'jax[cuda12]==0.4.38'")
    .add_local_file(ROOT / "data/fetch.sh", f"{WORKDIR}/data/fetch.sh", copy=True)
    .run_commands("bash data/fetch.sh")
    .add_local_file(ROOT / ENTRYPOINT, f"{WORKDIR}/{ENTRYPOINT}", copy=True)
    .add_local_file(ROOT / SOURCE, f"{WORKDIR}/{SOURCE}", copy=True)
    .env({"JAX_PLATFORMS": "cuda", "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "PYTHONDONTWRITEBYTECODE": "1"})
)


@app.function(
    image=image, gpu=GPU, cpu=CPU, memory=MEMORY_MIB, timeout=PAIR_TIMEOUT_S,
    retries=0, block_network=True, volumes={str(OUTPUT): volume},
)
def run_pair(seed: int, run_id: str, pilot: bool = False) -> float:
    start = time.monotonic()
    deadline = start + PAIR_TIMEOUT_S - 60
    stage = "pilot" if pilot else "sweep"
    folder = OUTPUT / run_id / stage
    folder.mkdir(parents=True, exist_ok=True)
    fits = [
        (method, ["--seed", str(seed), "--method", method, "--memory"])
        for method in ("reversible", "recursive")
    ]
    commands = [("gradient", ["--audit-only"]), *fits] if pilot else fits
    order = commands if seed % 2 == 0 else list(reversed(commands))
    try:
        for label, args in order:
            log_path = folder / f"seed-{seed}-{label}.log"
            with log_path.open("x", encoding="utf-8") as log:
                subprocess.run(
                    ["bash", ENTRYPOINT, *args], cwd=WORKDIR,
                    stdout=log, stderr=subprocess.STDOUT, check=True,
                    timeout=max(0, deadline - time.monotonic()),
                )
    finally:
        volume.commit()
    return time.monotonic() - start


@app.local_entrypoint()
def main(sweep: bool = False):
    """Run one paired pilot, optionally followed by three fresh seed pairs."""
    pair_count = 4 if sweep else 1
    worst_case = SETUP_RESERVE_USD + pair_count * PAIR_TIMEOUT_S * ESTIMATED_USD_PER_S
    if worst_case > BUDGET_USD:
        raise RuntimeError(f"Timeout-based estimate ${worst_case:.2f} exceeds ${BUDGET_USD:.2f}")

    run_id = uuid4().hex
    print(f"Modal volume directory: /{run_id}")
    pilot_s = run_pair.remote(0, run_id, pilot=True)
    if sweep:
        projected_pair_s = 1.5 * pilot_s
        projected_cost = SETUP_RESERVE_USD + (pilot_s + 3 * projected_pair_s) * ESTIMATED_USD_PER_S
        if projected_pair_s > PAIR_TIMEOUT_S - 60 or projected_cost > BUDGET_USD:
            raise RuntimeError("Pilot wall time leaves insufficient headroom for the sweep")
        for seed in (0, 1, 2):
            run_pair.remote(seed, run_id)
