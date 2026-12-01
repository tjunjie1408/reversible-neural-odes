import json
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
SWEEP_TIMEOUT_S = 12 * 3600
BUDGET_USD = 8.0
PAIR_RETRIES = 1
SWEEP_SEEDS = (0, 1, 2)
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


def step_completed(log_path, label):
    if not log_path.is_file():
        return False
    try:
        with log_path.open(encoding="utf-8") as log:
            events = [json.loads(line) for line in log if line.strip()]
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not events or not all(isinstance(event, dict) for event in events):
        return False
    final = events[-1]
    if label == "gradient":
        return final.get("event") == "discrete_gradient_audit" and final.get("passed") is True
    return final.get("event") == "fit_complete"


@app.function(
    image=image, gpu=GPU, cpu=CPU, memory=MEMORY_MIB, timeout=PAIR_TIMEOUT_S,
    retries=modal.Retries(max_retries=PAIR_RETRIES, initial_delay=5.0),
    block_network=True, volumes={str(OUTPUT): volume},
)
def run_pair(seed: int, run_id: str, pilot: bool = False) -> float:
    start = time.monotonic()
    deadline = start + PAIR_TIMEOUT_S - 60
    volume.reload()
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
            if step_completed(log_path, label):
                continue
            tmp_path = log_path.with_suffix(".log.tmp")
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Pair deadline reached before {label}")
                with tmp_path.open("w", encoding="utf-8") as log:
                    subprocess.run(
                        ["bash", ENTRYPOINT, *args], cwd=WORKDIR,
                        stdout=log, stderr=subprocess.STDOUT, check=True,
                        timeout=remaining,
                    )
                if not step_completed(tmp_path, label):
                    raise RuntimeError(f"{label} exited without a valid completion event")
                tmp_path.replace(log_path)
                volume.commit()
            except Exception:
                if tmp_path.is_file():
                    print(tmp_path.read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
                raise
            finally:
                tmp_path.unlink(missing_ok=True)
    finally:
        volume.commit()
    return time.monotonic() - start


def check_budget(pair_count):
    max_gpu_s = pair_count * (1 + PAIR_RETRIES) * PAIR_TIMEOUT_S
    worst_case = SETUP_RESERVE_USD + max_gpu_s * ESTIMATED_USD_PER_S
    if worst_case > BUDGET_USD:
        raise RuntimeError(f"Timeout-based estimate ${worst_case:.2f} exceeds ${BUDGET_USD:.2f}")

@app.function(
    image=image, cpu=0.5, memory=512, timeout=SWEEP_TIMEOUT_S,
    volumes={str(OUTPUT): volume},
)
def orchestrate_sweep(run_id: str = "white-dwarf-sweep-v1") -> dict:
    """Run the pilot and paired sweep, then publish a completion marker."""
    if not run_id or run_id in (".", "..") or any(ch in run_id for ch in ("/", "\\")):
        raise ValueError("run_id must be a single directory name")
    check_budget(1 + len(SWEEP_SEEDS))
    volume.reload()
    marker = OUTPUT / run_id / "sweep-complete.json"
    if marker.is_file():
        return json.loads(marker.read_text(encoding="utf-8"))

    call_id = modal.current_function_call_id()
    print(f"Sweep {run_id}: {call_id}", flush=True)
    pilot_start = time.monotonic()
    pilot_s = run_pair.remote(0, run_id, pilot=True)
    pilot_wall_s = time.monotonic() - pilot_start
    projected_pair_s = 1.5 * pilot_s
    projected_cost = SETUP_RESERVE_USD + (
        pilot_s + len(SWEEP_SEEDS) * projected_pair_s
    ) * ESTIMATED_USD_PER_S
    if projected_pair_s > PAIR_TIMEOUT_S - 60 or projected_cost > BUDGET_USD:
        raise RuntimeError(
            f"Pilot {pilot_s:.2f}s leaves insufficient headroom "
            f"(projected pair {projected_pair_s:.2f}s, projected cost ${projected_cost:.2f})"
        )

    pair_durations = {str(seed): run_pair.remote(seed, run_id, pilot=False) for seed in SWEEP_SEEDS}
    summary = {
        "run_id": run_id,
        "orchestrator_call_id": call_id,
        "pilot_s": pilot_s,
        "pilot_remote_wall_s": pilot_wall_s,
        "pair_durations_s": pair_durations,
        "projected_cost_usd": projected_cost,
    }
    volume.reload()
    tmp_marker = marker.with_suffix(".json.tmp")
    try:
        tmp_marker.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp_marker.replace(marker)
    finally:
        tmp_marker.unlink(missing_ok=True)
        volume.commit()
    return summary


@app.local_entrypoint()
def main(sweep: bool = False):
    """Run a pilot, or submit a sweep through the cloud orchestrator."""
    run_id = uuid4().hex
    print(f"Modal volume directory: /{run_id}")
    if sweep:
        orchestrate_sweep.remote(run_id)
    else:
        check_budget(1)
        run_pair.remote(0, run_id, pilot=True)
