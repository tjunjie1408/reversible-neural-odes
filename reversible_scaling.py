"""Original high-dimensional scaling and precision crossover suite for Reversible ODEs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np


DIMS = (2, 32, 128, 512)
DTYPES = ("float32", "float64")
METHODS = ("reversible", "recursive_44", "recursive_full")
SAVE_STEPS_CONTRAST_POINTS = ((2, "float64"), (512, "float64"))
SAVE_STEPS_METHODS = ("reversible", "recursive_44")
GRAD_HORIZONS = (8, 100, 500, 1000)
MATMUL_PRECISIONS = ("default", "highest")
BENCH_FIELDS = (
    "kind", "dim", "dtype", "method", "save_mode", "batch_size", "n_steps",
    "timed_updates", "hidden_dim", "stored_states", "device_kind", "platform",
    "status", "first_update_s", "timed_updates_s", "ms_per_update",
    "initial_loss", "final_loss", "peak_process_rss_bytes",
    "jax_allocator_peak_bytes", "peak_vram_mib",
)
GRAD_FIELDS = (
    "kind", "dim", "dtype", "n_steps", "coupling", "batch_size", "device_kind",
    "platform", "matmul_precision", "finite", "ref_loss", "rev_loss",
    "max_forward_abs_err", "max_grad_abs_err", "rel_grad_l2_err",
    "grad_cosine_similarity",
)

BATCH_SIZE = 256
GRAD_BATCH_SIZE = 16
T1 = 5.0
DT = 0.005
N_STEPS = 1000
TIMED_UPDATES = 50
COUPLING = 0.999
SEED = 0
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 1e-5
GRAD_INIT_SCALE = 0.2


def expected_scaling_points():
    points = [
        {"kind": "benchmark", "dim": dim, "dtype": dtype, "method": method, "save_mode": "t1"}
        for dim in DIMS
        for dtype in DTYPES
        for method in METHODS
    ]
    for dim, dtype in SAVE_STEPS_CONTRAST_POINTS:
        for method in SAVE_STEPS_METHODS:
            points.append({
                "kind": "benchmark", "dim": dim, "dtype": dtype, "method": method, "save_mode": "steps",
            })
    return points


def expected_grad_audit_points():
    return [
        {"kind": "grad_audit", "dim": dim, "dtype": dtype, "n_steps": n_steps}
        for dim in DIMS
        for dtype in DTYPES
        for n_steps in GRAD_HORIZONS
    ]


def point_tag(dim, dtype, method, save_mode):
    return f"bench_d{dim}_{dtype}_{method}_{save_mode}"


def grad_tag(dim, dtype):
    return f"grad_d{dim}_{dtype}"


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, fields, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def grad_precision_label(dtype_name, device_kind, matmul_precision):
    if dtype_name == "float64":
        return "float64"
    if matmul_precision == "highest":
        return "highest_fp32"
    if device_kind == "NVIDIA L4":
        return "default_tf32"
    return "default"


def read_grad_records(path):
    group = json.loads(Path(path).read_text(encoding="utf-8"))
    for row in group["records"]:
        device_kind = row.get("device_kind")
        # The original L4 records predate the platform and precision fields.
        if device_kind == "NVIDIA L4":
            row.setdefault("platform", "gpu")
        row.setdefault("matmul_precision", grad_precision_label(row["dtype"], device_kind, "default"))
    return group["records"]


def coupled_oscillator_numpy(states, coupling=0.15, damping=0.25, tanh_coeff=0.1):
    """D-dimensional coupled nonlinear damped oscillator ODE (D even)."""
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] < 2 or arr.shape[-1] % 2 != 0:
        raise ValueError("State dimension D must be even and >= 2")
    half = arr.shape[-1] // 2
    positions = arr[..., :half]
    velocities = arr[..., half:]
    neighbor_laplacian = np.roll(positions, 1, axis=-1) - 2.0 * positions + np.roll(positions, -1, axis=-1)
    accel = -np.sin(positions) - damping * velocities + coupling * neighbor_laplacian - tanh_coeff * np.tanh(velocities)
    return np.concatenate([velocities, accel], axis=-1)


def coupled_euler_numpy(vf_fn, y0, t0, dt, n_steps, coupling=COUPLING):
    """Forward coupled Euler scan mirror for NumPy verification."""
    y = np.asarray(y0, dtype=np.float64).copy()
    z = y.copy()
    for step in range(n_steps):
        t_n = t0 + step * dt
        next_y = coupling * y + (1.0 - coupling) * z + dt * vf_fn(t_n, z)
        next_z = z + dt * vf_fn(t_n + dt, next_y)
        y, z = next_y, next_z
    return y, z


def invert_coupled_euler_numpy(y_final, z_final, vf_fn, t0, dt, n_steps, coupling=COUPLING):
    """Exact algebraic reverse pass of the coupled Euler scheme."""
    y = np.asarray(y_final, dtype=np.float64).copy()
    z = np.asarray(z_final, dtype=np.float64).copy()
    for step in range(n_steps - 1, -1, -1):
        t_n = t0 + step * dt
        prev_z = z - dt * vf_fn(t_n + dt, y)
        prev_y = (y - (1.0 - coupling) * prev_z - dt * vf_fn(t_n, prev_z)) / coupling
        y, z = prev_y, prev_z
    return y, z


def _configure_jax(dtype_name):
    import jax

    want_x64 = dtype_name == "float64"
    jax.config.update("jax_enable_x64", want_x64)
    import jax.numpy as jnp

    jnp_dtype = jnp.float64 if want_x64 else jnp.float32
    return jax, jnp, jnp_dtype


def _build_field_model(dim, hidden_dim, init_scale, key, jnp, jnp_dtype):
    import equinox as eqx
    import jax

    class CoupledFieldMLP(eqx.Module):
        w1: jax.Array
        b1: jax.Array
        w2: jax.Array
        b2: jax.Array

        def __init__(self, state_dim, hidden, scale, prng_key):
            k1, k2 = jax.random.split(prng_key, 2)
            s1 = scale / math.sqrt(state_dim + 1)
            s2 = scale / math.sqrt(hidden)
            self.w1 = jax.random.normal(k1, (state_dim + 1, hidden), dtype=jnp_dtype) * s1
            self.b1 = jnp.zeros((hidden,), dtype=jnp_dtype)
            self.w2 = jax.random.normal(k2, (hidden, state_dim), dtype=jnp_dtype) * s2
            self.b2 = jnp.zeros((state_dim,), dtype=jnp_dtype)

        def __call__(self, t, y, args):
            t_arr = jnp.asarray(t, dtype=y.dtype)
            t_col = jnp.broadcast_to(t_arr[..., None], y.shape[:-1] + (1,))
            features = jnp.concatenate([t_col, y], axis=-1)
            hidden_act = jnp.tanh(features @ self.w1 + self.b1)
            return hidden_act @ self.w2 + self.b2

    return CoupledFieldMLP(dim, hidden_dim, init_scale, key)


def _coupled_oscillator_jax(t, y, args, jnp):
    half = y.shape[-1] // 2
    positions = y[..., :half]
    velocities = y[..., half:]
    lap = jnp.roll(positions, 1, axis=-1) - 2.0 * positions + jnp.roll(positions, -1, axis=-1)
    accel = -jnp.sin(positions) - 0.25 * velocities + 0.15 * lap - 0.1 * jnp.tanh(velocities)
    return jnp.concatenate([velocities, accel], axis=-1)


def _memory_metrics(device):
    peak_rss_bytes = None
    if sys.platform.startswith("linux"):
        import resource

        peak_rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    stats = device.memory_stats() or {}
    peak_bytes = stats.get("peak_bytes_in_use")
    return {
        "peak_process_rss_bytes": peak_rss_bytes,
        "jax_allocator_peak_bytes": int(peak_bytes) if peak_bytes is not None else None,
        "peak_vram_mib": (float(peak_bytes) / (1024.0**2)) if peak_bytes is not None else None,
    }


def _adjoint_for_method(dfx, method):
    if method == "reversible":
        return dfx.ReversibleAdjoint(l=COUPLING), 2
    if method == "recursive_44":
        return dfx.RecursiveCheckpointAdjoint(checkpoints=44), 44
    if method == "recursive_full":
        return dfx.RecursiveCheckpointAdjoint(checkpoints=N_STEPS), N_STEPS
    raise ValueError(f"Unknown method: {method}")


def run_benchmark_point(dim, dtype_name, method, save_mode, out_path):
    base_record = {
        "kind": "benchmark",
        "dim": int(dim),
        "dtype": dtype_name,
        "method": method,
        "save_mode": save_mode,
        "batch_size": BATCH_SIZE,
        "n_steps": N_STEPS,
        "timed_updates": TIMED_UPDATES,
        "hidden_dim": max(32, int(dim)),
    }
    try:
        jax, jnp, jnp_dtype = _configure_jax(dtype_name)
        import diffrax as dfx
        import equinox as eqx
        import optax

        devices = jax.devices()
        device = devices[0]
        adjoint, stored_states = _adjoint_for_method(dfx, method)
        base_record["stored_states"] = stored_states
        base_record["device_kind"] = device.device_kind
        base_record["platform"] = device.platform

        key = jax.random.PRNGKey(SEED)
        data_key, model_key = jax.random.split(key, 2)
        y0 = jax.random.uniform(data_key, (BATCH_SIZE, dim), minval=-0.8, maxval=0.8, dtype=jnp_dtype)
        saveat = dfx.SaveAt(t1=True) if save_mode == "t1" else dfx.SaveAt(steps=True)

        target_term = dfx.ODETerm(lambda t, y, args: _coupled_oscillator_jax(t, y, args, jnp))
        target_sol = dfx.diffeqsolve(
            target_term,
            dfx.Euler(),
            t0=0.0,
            t1=T1,
            dt0=DT,
            y0=y0,
            saveat=saveat,
            adjoint=dfx.RecursiveCheckpointAdjoint(checkpoints=N_STEPS),
            max_steps=N_STEPS,
        )
        target_ys = target_sol.ys[-1] if save_mode == "t1" else target_sol.ys

        model = _build_field_model(dim, max(32, int(dim)), 1.0, model_key, jnp, jnp_dtype)
        optimizer = optax.adamw(learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

        def forward_solve(candidate):
            sol = dfx.diffeqsolve(
                dfx.ODETerm(candidate),
                dfx.Euler(),
                t0=0.0,
                t1=T1,
                dt0=DT,
                y0=y0,
                saveat=saveat,
                adjoint=adjoint,
                max_steps=N_STEPS,
            )
            return sol.ys[-1] if save_mode == "t1" else sol.ys

        def loss_fn(candidate):
            pred = forward_solve(candidate)
            return jnp.mean(jnp.square(pred - target_ys))

        value_and_grad = eqx.filter_value_and_grad(loss_fn)

        @eqx.filter_jit
        def update_step(candidate, state):
            loss, grads = value_and_grad(candidate)
            updates, next_state = optimizer.update(grads, state, candidate)
            return eqx.apply_updates(candidate, updates), next_state, loss

        jax.block_until_ready((y0, target_ys, model, opt_state))
        t_start = time.perf_counter()
        model, opt_state, first_loss = jax.block_until_ready(update_step(model, opt_state))
        first_update_s = time.perf_counter() - t_start
        initial_loss = float(first_loss)
        if not math.isfinite(initial_loss):
            raise FloatingPointError(f"Nonfinite initial loss: {initial_loss}")

        timed_start = time.perf_counter()
        last_loss = first_loss
        for _ in range(TIMED_UPDATES):
            model, opt_state, last_loss = jax.block_until_ready(update_step(model, opt_state))
        timed_updates_s = time.perf_counter() - timed_start
        final_loss = float(last_loss)
        if not math.isfinite(final_loss):
            raise FloatingPointError(f"Nonfinite final loss: {final_loss}")

        mem = _memory_metrics(device)
        payload = {
            **base_record,
            "status": "ok",
            "first_update_s": first_update_s,
            "timed_updates_s": timed_updates_s,
            "ms_per_update": 1000.0 * timed_updates_s / TIMED_UPDATES,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            **mem,
        }
    except Exception as exc:
        msg = str(exc)
        is_oom = any(token in msg.lower() for token in ("resource_exhausted", "out of memory", "cuda_error_out_of_memory"))
        if not is_oom:
            raise
        payload = {
            **base_record,
            "status": "oom",
            "error": msg[:1000],
            "first_update_s": None,
            "timed_updates_s": None,
            "ms_per_update": None,
            "initial_loss": None,
            "final_loss": None,
            "peak_process_rss_bytes": None,
            "jax_allocator_peak_bytes": None,
            "peak_vram_mib": None,
        }

    write_json(out_path, payload)
    return payload


def run_grad_audit_group(dim, dtype_name, out_path, matmul_precision="default"):
    jax, jnp, jnp_dtype = _configure_jax(dtype_name)
    jax.config.update("jax_default_matmul_precision", matmul_precision)
    import diffrax as dfx
    import equinox as eqx

    device = jax.devices()[0]
    precision_label = grad_precision_label(dtype_name, device.device_kind, matmul_precision)
    key = jax.random.PRNGKey(SEED + dim)
    data_key, model_key = jax.random.split(key, 2)
    y0 = jax.random.uniform(data_key, (GRAD_BATCH_SIZE, dim), minval=-0.5, maxval=0.5, dtype=jnp_dtype)
    model = _build_field_model(dim, max(32, int(dim)), GRAD_INIT_SCALE, model_key, jnp, jnp_dtype)

    def scan_forward(candidate, n_steps):
        def body(carry, step_idx):
            y_cur, z_cur = carry
            t_cur = jnp.asarray(step_idx * DT, dtype=jnp_dtype)
            next_y = COUPLING * y_cur + (1.0 - COUPLING) * z_cur + DT * candidate(t_cur, z_cur, None)
            next_z = z_cur + DT * candidate(t_cur + DT, next_y, None)
            return (next_y, next_z), None

        (y_end, _), _ = jax.lax.scan(body, (y0, y0), jnp.arange(n_steps))
        return y_end

    def rev_forward(candidate, n_steps):
        sol = dfx.diffeqsolve(
            dfx.ODETerm(candidate),
            dfx.Euler(),
            t0=0.0,
            t1=n_steps * DT,
            dt0=DT,
            y0=y0,
            saveat=dfx.SaveAt(t1=True),
            adjoint=dfx.ReversibleAdjoint(l=COUPLING),
            max_steps=n_steps,
        )
        return sol.ys[-1]

    records = []
    for n_steps in GRAD_HORIZONS:
        ref_y = jax.block_until_ready(scan_forward(model, n_steps))
        rev_y = jax.block_until_ready(rev_forward(model, n_steps))
        max_forward_abs_err = float(jnp.max(jnp.abs(rev_y - ref_y)))

        target = jnp.zeros_like(y0)

        def loss_scan(candidate):
            return jnp.mean(jnp.square(scan_forward(candidate, n_steps) - target))

        def loss_rev(candidate):
            return jnp.mean(jnp.square(rev_forward(candidate, n_steps) - target))

        l_ref, g_ref = eqx.filter_value_and_grad(loss_scan)(model)
        l_rev, g_rev = eqx.filter_value_and_grad(loss_rev)(model)
        jax.block_until_ready((l_ref, g_ref, l_rev, g_rev))

        ref_vec = np.concatenate([np.asarray(arr, dtype=np.float64).ravel() for arr in (g_ref.w1, g_ref.b1, g_ref.w2, g_ref.b2)])
        rev_vec = np.concatenate([np.asarray(arr, dtype=np.float64).ravel() for arr in (g_rev.w1, g_rev.b1, g_rev.w2, g_rev.b2)])
        finite = bool(np.all(np.isfinite(ref_vec)) and np.all(np.isfinite(rev_vec)) and math.isfinite(max_forward_abs_err))
        if finite:
            diff = rev_vec - ref_vec
            max_grad_abs_err = float(np.max(np.abs(diff)))
            ref_norm = float(np.linalg.norm(ref_vec))
            rev_norm = float(np.linalg.norm(rev_vec))
            rel_grad_l2_err = float(np.linalg.norm(diff) / max(ref_norm, 1e-12))
            denom = ref_norm * rev_norm
            cosine_sim = float(np.dot(rev_vec, ref_vec) / denom) if denom > 0 else 1.0
        else:
            max_grad_abs_err = None
            rel_grad_l2_err = None
            cosine_sim = None

        records.append({
            "kind": "grad_audit",
            "dim": int(dim),
            "dtype": dtype_name,
            "n_steps": int(n_steps),
            "coupling": COUPLING,
            "batch_size": GRAD_BATCH_SIZE,
            "device_kind": device.device_kind,
            "platform": device.platform,
            "matmul_precision": precision_label,
            "finite": finite,
            "ref_loss": float(l_ref),
            "rev_loss": float(l_rev),
            "max_forward_abs_err": max_forward_abs_err,
            "max_grad_abs_err": max_grad_abs_err,
            "rel_grad_l2_err": rel_grad_l2_err,
            "grad_cosine_similarity": cosine_sim,
        })

    payload = {"dim": int(dim), "dtype": dtype_name, "matmul_precision": precision_label, "records": records}
    write_json(out_path, payload)
    return payload


def aggregate_scaling(run_dir):
    run_dir = Path(run_dir)
    points_dir = run_dir / "points"

    benchmarks = []
    for spec in expected_scaling_points():
        path = points_dir / f"{point_tag(spec['dim'], spec['dtype'], spec['method'], spec['save_mode'])}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing scaling point: {path}")
        benchmarks.append(json.loads(path.read_text(encoding="utf-8")))

    grad_records = []
    for dim in DIMS:
        for dtype_name in DTYPES:
            path = points_dir / f"{grad_tag(dim, dtype_name)}.json"
            if not path.is_file():
                raise FileNotFoundError(f"Missing gradient audit group: {path}")
            grad_records.extend(read_grad_records(path))
    if len(grad_records) != len(expected_grad_audit_points()):
        raise ValueError(f"Expected {len(expected_grad_audit_points())} grad audit records, got {len(grad_records)}")

    by_key = {(row["dim"], row["dtype"], row["save_mode"], row["method"]): row for row in benchmarks}
    pairs = []
    for dim in DIMS:
        for dtype_name in DTYPES:
            rev = by_key[(dim, dtype_name, "t1", "reversible")]
            rec44 = by_key[(dim, dtype_name, "t1", "recursive_44")]
            recfull = by_key[(dim, dtype_name, "t1", "recursive_full")]
            if rev["status"] == "ok" and recfull["status"] == "ok":
                vram_ratio = recfull["peak_vram_mib"] / rev["peak_vram_mib"]
                speedup_vs_full = recfull["ms_per_update"] / rev["ms_per_update"]
            else:
                vram_ratio = None
                speedup_vs_full = None
            speedup_vs_44 = (
                rec44["ms_per_update"] / rev["ms_per_update"]
                if rev["status"] == "ok" and rec44["status"] == "ok"
                else None
            )
            vram_ratio_44 = (
                rec44["peak_vram_mib"] / rev["peak_vram_mib"]
                if rev["status"] == "ok" and rec44["status"] == "ok"
                else None
            )
            pairs.append({
                "dim": dim,
                "dtype": dtype_name,
                "reversible_vram_mib": rev["peak_vram_mib"],
                "recursive_44_vram_mib": rec44["peak_vram_mib"],
                "recursive_full_vram_mib": recfull["peak_vram_mib"],
                "vram_ratio_rec44_over_rev": vram_ratio_44,
                "vram_ratio_recfull_over_rev": vram_ratio,
                "reversible_ms_per_update": rev["ms_per_update"],
                "recursive_44_ms_per_update": rec44["ms_per_update"],
                "recursive_full_ms_per_update": recfull["ms_per_update"],
                "speedup_vs_rec44": speedup_vs_44,
                "speedup_vs_recfull": speedup_vs_full,
            })

    write_csv(run_dir / "scaling_vram_runtime.csv", BENCH_FIELDS, benchmarks)
    write_csv(run_dir / "precision_gradient_drift.csv", GRAD_FIELDS, grad_records)

    summary = {
        "benchmark_points": len(benchmarks),
        "grad_audit_points": len(grad_records),
        "benchmarks": benchmarks,
        "paired_comparisons": pairs,
        "grad_audits": grad_records,
    }
    write_json(run_dir / "scaling_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    bench = subparsers.add_parser("benchmark")
    bench.add_argument("--dim", type=int, choices=DIMS, required=True)
    bench.add_argument("--dtype", choices=DTYPES, required=True)
    bench.add_argument("--method", choices=METHODS, required=True)
    bench.add_argument("--save-mode", choices=("t1", "steps"), required=True)
    bench.add_argument("--out", type=Path, required=True)

    grad = subparsers.add_parser("grad-audit")
    grad.add_argument("--dim", type=int, choices=DIMS, required=True)
    grad.add_argument("--dtype", choices=DTYPES, required=True)
    grad.add_argument("--matmul-precision", choices=MATMUL_PRECISIONS, default="default")
    grad.add_argument("--out", type=Path, required=True)

    agg = subparsers.add_parser("aggregate")
    agg.add_argument("--run-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "benchmark":
        run_benchmark_point(args.dim, args.dtype, args.method, args.save_mode, args.out)
    elif args.command == "grad-audit":
        run_grad_audit_group(args.dim, args.dtype, args.out, args.matmul_precision)
    else:
        aggregate_scaling(args.run_dir)


if __name__ == "__main__":
    main()
