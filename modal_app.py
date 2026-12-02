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


SCALING_MEMORY_MIB = 16384
SCALING_BUDGET_USD = 6.0
SCALING_USD_PER_S = 0.000222 + CPU * 0.0000131 + (SCALING_MEMORY_MIB / 1024) * 0.00000222
scaling_image = image.add_local_file(
    ROOT / "reversible_scaling.py", f"{WORKDIR}/reversible_scaling.py", copy=True
)


def _run_scaling_subcommand(args, x64_flag, timeout=None):
    import os

    env = dict(os.environ, JAX_ENABLE_X64="1" if x64_flag else "0", PYTHONUNBUFFERED="1")
    subprocess.run(
        ["python", "-u", "reversible_scaling.py", *args],
        cwd=WORKDIR, env=env, check=True, timeout=timeout,
    )


GRAD_AUDIT_TIMEOUT_S = 119


@app.function(
    image=scaling_image.env({"JAX_DEFAULT_MATMUL_PRECISION": "highest"}),
    gpu=GPU, cpu=CPU, memory=SCALING_MEMORY_MIB, timeout=GRAD_AUDIT_TIMEOUT_S,
    max_containers=1, retries=0, block_network=True, volumes={str(OUTPUT): volume},
)
def run_grad_audit_fp32_highest(run_id: str = "scaling-fp32-highest-v1") -> dict:
    """Measure the existing gradient grid in full float32 on one L4."""
    import sys

    if not run_id or run_id in (".", "..") or any(ch in run_id for ch in ("/", "\\")):
        raise ValueError("run_id must be a single directory name")
    if WORKDIR not in sys.path:
        sys.path.insert(0, WORKDIR)
    from reversible_scaling import DIMS, GRAD_FIELDS, GRAD_HORIZONS, grad_tag, read_grad_records, write_csv, write_json

    start = time.monotonic()
    deadline = start + GRAD_AUDIT_TIMEOUT_S - 5
    volume.reload()
    run_dir = OUTPUT / run_id
    marker = run_dir / "grad-audit-complete.json"
    if marker.is_file():
        return json.loads(marker.read_text(encoding="utf-8"))

    records = []
    try:
        for dim in DIMS:
            path = run_dir / "points" / f"{grad_tag(dim, 'float32')}.json"
            if not path.is_file():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Gradient audit deadline reached before D={dim}")
                _run_scaling_subcommand([
                    "grad-audit", "--dim", str(dim), "--dtype", "float32",
                    "--matmul-precision", "highest", "--out", str(path),
                ], False, timeout=remaining)
            group = read_grad_records(path)
            if [row["n_steps"] for row in group] != list(GRAD_HORIZONS) or any(
                row["dim"] != dim or row["dtype"] != "float32"
                or row["device_kind"] != "NVIDIA L4" or row["platform"] != "gpu"
                or row["matmul_precision"] != "highest_fp32" or not row["finite"]
                for row in group
            ):
                raise ValueError(f"Invalid L4 highest-precision audit group at D={dim}")
            records.extend(group)
            volume.commit()

        write_csv(run_dir / "precision_gradient_drift.csv", GRAD_FIELDS, records)
        summary = {
            "run_id": run_id,
            "function_call_id": modal.current_function_call_id(),
            "wall_seconds": time.monotonic() - start,
            "grad_audit_points": len(records),
            "grad_audits": records,
        }
        write_json(marker, summary)
        return summary
    finally:
        volume.commit()


@app.function(
    image=scaling_image,
    gpu=GPU,
    cpu=CPU,
    memory=SCALING_MEMORY_MIB,
    timeout=PAIR_TIMEOUT_S,
    retries=modal.Retries(max_retries=1, initial_delay=5.0),
    max_containers=4,
    block_network=True,
    volumes={str(OUTPUT): volume},
)
def run_scaling_group(run_id: str, dim: int, dtype_name: str) -> dict:
    import sys

    if WORKDIR not in sys.path:
        sys.path.insert(0, WORKDIR)
    from reversible_scaling import METHODS, SAVE_STEPS_CONTRAST_POINTS, SAVE_STEPS_METHODS, grad_tag, point_tag

    start = time.monotonic()
    volume.reload()
    points_dir = OUTPUT / run_id / "points"
    points_dir.mkdir(parents=True, exist_ok=True)
    x64 = dtype_name == "float64"

    tasks = [("t1", method) for method in METHODS]
    if (dim, dtype_name) in SAVE_STEPS_CONTRAST_POINTS:
        tasks.extend(("steps", method) for method in SAVE_STEPS_METHODS)

    try:
        for save_mode, method in tasks:
            out_file = points_dir / f"{point_tag(dim, dtype_name, method, save_mode)}.json"
            if out_file.is_file():
                continue
            _run_scaling_subcommand(
                ["benchmark", "--dim", str(dim), "--dtype", dtype_name, "--method", method, "--save-mode", save_mode, "--out", str(out_file)],
                x64,
            )
            volume.commit()

        grad_file = points_dir / f"{grad_tag(dim, dtype_name)}.json"
        if not grad_file.is_file():
            _run_scaling_subcommand(
                ["grad-audit", "--dim", str(dim), "--dtype", dtype_name, "--out", str(grad_file)],
                x64,
            )
            volume.commit()
    finally:
        volume.commit()

    return {"dim": dim, "dtype": dtype_name, "seconds": time.monotonic() - start}


@app.function(
    image=scaling_image,
    cpu=0.5,
    memory=512,
    timeout=SWEEP_TIMEOUT_S,
    block_network=False,
    volumes={str(OUTPUT): volume},
)
def orchestrate_scaling(run_id: str = "scaling-crossover-v1") -> dict:
    import math
    import sys

    if not run_id or run_id in (".", "..") or any(ch in run_id for ch in ("/", "\\")):
        raise ValueError("run_id must be a single directory name")
    if WORKDIR not in sys.path:
        sys.path.insert(0, WORKDIR)
    from reversible_scaling import DIMS, DTYPES, METHODS, aggregate_scaling, grad_tag, point_tag

    started = time.monotonic()
    volume.reload()
    run_dir = OUTPUT / run_id
    marker = run_dir / "scaling-complete.json"
    if marker.is_file():
        return json.loads(marker.read_text(encoding="utf-8"))

    groups = [(dim, dtype_name) for dim in DIMS for dtype_name in DTYPES]
    pilot_group = (2, "float64")
    pilot_res = run_scaling_group.remote(run_id, *pilot_group)
    volume.reload()
    pilot_s = pilot_res["seconds"]

    # Validate all three primary methods and grad audit on the pilot group.
    points_dir = run_dir / "points"
    for method in METHODS:
        rec = json.loads((points_dir / f"{point_tag(2, 'float64', method, 't1')}.json").read_text(encoding="utf-8"))
        if rec["status"] != "ok" or not math.isfinite(rec["ms_per_update"]):
            raise RuntimeError(f"Pilot scaling method failed: {rec}")
    grad_group = json.loads((points_dir / f"{grad_tag(2, 'float64')}.json").read_text(encoding="utf-8"))
    if any(not row["finite"] for row in grad_group["records"]):
        raise RuntimeError(f"Pilot grad audit failed: {grad_group}")

    projected_cost = 1.0 + len(groups) * max(pilot_s * 2.0, pilot_s) * SCALING_USD_PER_S
    pilot_gate = {
        "pilot_group": list(pilot_group),
        "pilot_seconds": pilot_s,
        "projected_cost_usd": projected_cost,
        "passed": pilot_s < PAIR_TIMEOUT_S and projected_cost <= SCALING_BUDGET_USD,
    }
    print(f"Scaling pilot gate: {pilot_gate}", flush=True)
    if not pilot_gate["passed"]:
        raise RuntimeError(f"Scaling pilot gate exceeded envelope: {pilot_gate}")

    remaining = [(run_id, dim, dtype_name) for dim, dtype_name in groups if (dim, dtype_name) != pilot_group]
    group_results = [pilot_res, *run_scaling_group.starmap(remaining, order_outputs=True)]
    volume.reload()
    summary = aggregate_scaling(run_dir)
    completion = {
        "run_id": run_id,
        "orchestrator_call_id": modal.current_function_call_id(),
        "wall_seconds": time.monotonic() - started,
        "pilot_gate": pilot_gate,
        "groups": group_results,
        "benchmark_points": summary["benchmark_points"],
        "grad_audit_points": summary["grad_audit_points"],
    }
    marker.write_text(json.dumps(completion, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    volume.commit()
    return completion
