"""Run the pinned white-dwarf setup and audit the fork's discrete adjoint."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
import time

SEEDS = (0, 1, 2)
TIMED_UPDATES = 1_000
SOURCE_BEST_INITIAL = 100.0
UPSTREAM = Path("data/upstream/reversible-solvers/dynamical_systems")


@dataclass(frozen=True)
class Method:
    stored_states: int
    recursive_checkpoints: int | None = None


METHODS = {"reversible": Method(2), "recursive": Method(44, 44)}


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def summarize_fit(first_update_s, training_s, timed_losses, final_loss):
    """Use the source minimum over timed pre-update losses, including its initial cap."""
    if not timed_losses:
        raise ValueError("A fit must contain at least one timed update")
    if any(not math.isfinite(t) or t < 0 for t in (first_update_s, training_s)):
        raise ValueError("Fit timings must be finite and nonnegative")
    if not all(map(math.isfinite, [*timed_losses, final_loss])):
        raise ValueError("Fit losses must be finite")
    return {
        "first_update_s": first_update_s,
        "timed_training_s": training_s,
        "timed_updates": len(timed_losses),
        "best_loss": min(SOURCE_BEST_INITIAL, min(timed_losses)),
        "last_timed_pre_update_loss": timed_losses[-1],
        "final_loss": final_loss,
    }


def load_experiment():
    source = UPSTREAM / "experiments/white_dwarf/white_dwarf.py"
    if not source.is_file():
        raise FileNotFoundError("The pinned experiment is missing. Run bash data/fetch.sh at build time.")
    sys.path.insert(0, str(UPSTREAM.resolve()))
    try:
        return runpy.run_path(str(source))
    finally:
        sys.path.pop(0)


def memory_snapshot(device):
    try:
        import resource
    except ImportError:
        peak_rss_bytes = None
    else:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_bytes = rss if sys.platform == "darwin" else rss * 1024
    stats = device.memory_stats() or {}
    return {
        "peak_process_rss_bytes": peak_rss_bytes,
        "jax_allocator_peak_bytes": stats.get("peak_bytes_in_use"),
    }


def fit(seed, method_name, measure_memory):
    import diffrax as dfx
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import optax

    source = load_experiment()
    method = METHODS[method_name]
    if method.recursive_checkpoints is None:
        adjoint = dfx.ReversibleAdjoint()
    else:
        adjoint = dfx.RecursiveCheckpointAdjoint(checkpoints=method.recursive_checkpoints)
    solver = dfx.Euler()
    y0 = jnp.array([1.0, 0.0], dtype=jnp.float64)
    if y0.dtype != jnp.float64:
        raise RuntimeError("White-dwarf fits require JAX x64")
    t1, dt, density_constant = 5, 0.005, 0.001
    solve = source["solve"]
    model = source["TimeDependentVectorField"](y_dim=2, hidden_size=10, key=jax.random.PRNGKey(seed))
    _, target = solve(source["white_dwarf"], y0, t1, dt, solver, adjoint, density_constant)
    optimizer = optax.adamw(learning_rate=1e-2, weight_decay=1e-5)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    def trajectory_loss(candidate):
        _, prediction = solve(candidate, y0, t1, dt, solver, adjoint, density_constant)
        return jnp.mean(jnp.square(prediction - target))

    value_and_grad = eqx.filter_value_and_grad(trajectory_loss)

    @eqx.filter_jit
    def update(candidate, state):
        loss, gradient = value_and_grad(candidate)
        changes, next_state = optimizer.update(gradient, state, candidate)
        return eqx.apply_updates(candidate, changes), next_state, loss

    device = target.device
    context = {"seed": seed, "method": method_name}
    emit(
        "fit_start", **context, **asdict(method),
        device=device.device_kind, backend=device.platform, dtype=str(y0.dtype),
        dt=dt, horizon=t1, coupling=getattr(adjoint, "l", None),
        versions={name: version(name) for name in ("jax", "jaxlib", "diffrax", "equinox", "optax")},
    )
    jax.block_until_ready((target, model, opt_state))
    start = time.perf_counter()
    model, opt_state, warmup_loss = jax.block_until_ready(update(model, opt_state))
    first_update_s = time.perf_counter() - start
    if not math.isfinite(float(warmup_loss)):
        raise ValueError("Warm-up loss must be finite")
    emit("warmup_complete", **context, first_update_s=first_update_s, loss=float(warmup_loss))

    losses = []
    start = time.perf_counter()
    for step in range(TIMED_UPDATES):
        model, opt_state, step_loss = jax.block_until_ready(update(model, opt_state))
        loss = float(step_loss)
        if not math.isfinite(loss):
            raise ValueError(f"Nonfinite loss at timed step {step}")
        losses.append(loss)
        if step % 100 == 0 or step == TIMED_UPDATES - 1:
            emit("timed_step", **context, step=step, loss=loss, elapsed_s=time.perf_counter() - start)
    training_s = time.perf_counter() - start
    memory = memory_snapshot(device) if measure_memory else {}
    final_loss = float(eqx.filter_jit(trajectory_loss)(model))
    emit(
        "fit_complete", **context, **asdict(method), **memory,
        **summarize_fit(first_update_s, training_s, losses, final_loss),
    )


def linear_euler_step(y, z, rate, dt, coupling):
    """Coupled Euler update for the independent scalar test equation y' = rate*y."""
    next_y = coupling * y + (1 - coupling + dt * rate) * z
    return next_y, z + dt * rate * next_y


def invert_linear_euler_step(next_y, next_z, rate, dt, coupling):
    z = next_z - dt * rate * next_y
    y = (next_y - (1 - coupling + dt * rate) * z) / coupling
    return y, z


def audit_discrete_gradient():
    import diffrax as dfx
    import jax
    import jax.numpy as jnp

    if not jax.config.x64_enabled:
        raise RuntimeError("Enable JAX x64 to compare both audit precisions")
    steps, dt, coupling = 8, 0.125, 0.999
    term = dfx.ODETerm(lambda t, y, rate: rate * y)

    def fork_forward(rate, initial):
        return dfx.diffeqsolve(
            term, dfx.Euler(), t0=0, t1=steps * dt, dt0=dt, y0=initial, args=rate,
            adjoint=dfx.ReversibleAdjoint(l=coupling), saveat=dfx.SaveAt(steps=True),
            max_steps=steps,
        ).ys

    def direct_forward(rate, initial):
        y = z = initial
        trajectory = []
        for _ in range(steps):
            y, z = linear_euler_step(y, z, rate, dt, coupling)
            trajectory.append(y)
        return jnp.stack(trajectory)

    def loss(forward, rate, initial):
        return jnp.mean(jnp.square(forward(rate, initial) - 0.2))

    for dtype, tolerance in ((jnp.float32, 2e-6), (jnp.float64, 2e-12)):
        rate, initial = jnp.asarray(-0.4, dtype=dtype), jnp.asarray(0.7, dtype=dtype)
        fork = jax.grad(lambda r, y: loss(fork_forward, r, y), argnums=(0, 1))(rate, initial)
        direct = jax.grad(lambda r, y: loss(direct_forward, r, y), argnums=(0, 1))(rate, initial)
        forward_error = float(jnp.max(jnp.abs(fork_forward(rate, initial) - direct_forward(rate, initial))))
        gradient_error = float(jnp.max(jnp.abs(jnp.asarray(fork) - jnp.asarray(direct))))
        passed = forward_error <= tolerance and gradient_error <= tolerance
        emit(
            "discrete_gradient_audit", dtype=str(rate.dtype), tolerance=tolerance,
            max_forward_abs_error=forward_error, max_gradient_abs_error=gradient_error,
            reversible_gradient=list(map(float, fork)), direct_gradient=list(map(float, direct)),
            passed=passed,
        )
        if not passed:
            raise RuntimeError("Reversible Euler discrete-gradient audit failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--memory", action="store_true", help="Record process and JAX allocator peaks where available")
    parser.add_argument("--audit-only", action="store_true", help="Compare tiny discrete gradients without fitting")
    options = parser.parse_args()
    if options.audit_only:
        audit_discrete_gradient()
        return
    if options.seed is not None and len(options.seed) == 1 and options.method is not None:
        fit(options.seed[0], options.method, options.memory)
        return

    # Each fit gets a fresh process and JIT cache, even when replaying all pairs.
    for seed in options.seed or SEEDS:
        for method in (options.method,) if options.method else METHODS:
            command = [sys.executable, __file__, "--seed", str(seed), "--method", method]
            if options.memory:
                command.append("--memory")
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
