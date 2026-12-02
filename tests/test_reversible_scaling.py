import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import reversible_scaling as scaling  # noqa: E402


@pytest.mark.parametrize("dim", scaling.DIMS)
def test_coupled_oscillator_numpy_shapes_and_energy_damping(dim):
    rng = np.random.default_rng(dim)
    states = rng.normal(scale=0.5, size=(12, dim))
    deriv = scaling.coupled_oscillator_numpy(states)
    assert deriv.shape == (12, dim)
    assert np.all(np.isfinite(deriv))

    # Zero velocity gives dq/dt = 0.
    half = dim // 2
    zero_vel = np.concatenate([states[:, :half], np.zeros((12, half))], axis=-1)
    deriv_zv = scaling.coupled_oscillator_numpy(zero_vel)
    np.testing.assert_allclose(deriv_zv[:, :half], 0.0, rtol=0, atol=0)


def test_coupled_euler_numpy_round_trip_dim32():
    dim = 32
    rng = np.random.default_rng(123)
    w = rng.normal(scale=0.05, size=(dim, dim))

    def linear_field(t, y):
        return y @ w.T + 0.01 * np.sin(t)

    y0 = rng.uniform(-0.5, 0.5, size=(4, dim))
    y_end, z_end = scaling.coupled_euler_numpy(linear_field, y0, t0=0.0, dt=0.005, n_steps=16, coupling=0.999)
    y_rec, z_rec = scaling.invert_coupled_euler_numpy(
        y_end, z_end, linear_field, t0=0.0, dt=0.005, n_steps=16, coupling=0.999,
    )
    np.testing.assert_allclose(y_rec, y0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(z_rec, y0, rtol=0, atol=1e-13)


def test_scaling_grid_counts_and_aggregation(tmp_path):
    bench_points = scaling.expected_scaling_points()
    grad_points = scaling.expected_grad_audit_points()
    assert len(bench_points) == 28
    assert len(grad_points) == 32

    points_dir = tmp_path / "points"
    points_dir.mkdir()
    for spec in bench_points:
        tag = scaling.point_tag(spec["dim"], spec["dtype"], spec["method"], spec["save_mode"])
        ms = 10.0 if spec["method"] == "reversible" else (25.0 if spec["method"] == "recursive_44" else 35.0)
        vram = 20.0 if spec["method"] == "reversible" else (40.0 if spec["method"] == "recursive_44" else 200.0)
        stored = 2 if spec["method"] == "reversible" else (44 if spec["method"] == "recursive_44" else 1000)
        (points_dir / f"{tag}.json").write_text(json.dumps({
            **spec,
            "status": "ok",
            "stored_states": stored,
            "batch_size": 256,
            "n_steps": 1000,
            "timed_updates": 50,
            "hidden_dim": max(32, spec["dim"]),
            "first_update_s": 1.0,
            "timed_updates_s": ms * 50 / 1000.0,
            "ms_per_update": ms,
            "initial_loss": 0.1,
            "final_loss": 0.05,
            "peak_vram_mib": vram,
            "jax_allocator_peak_bytes": int(vram * 1024 * 1024),
            "peak_process_rss_bytes": 1_000_000_000,
        }), encoding="utf-8")

    for dim in scaling.DIMS:
        for dtype_name in scaling.DTYPES:
            tag = scaling.grad_tag(dim, dtype_name)
            recs = [
                {
                    "kind": "grad_audit",
                    "dim": dim,
                    "dtype": dtype_name,
                    "n_steps": n_steps,
                    "coupling": 0.999,
                    "batch_size": 16,
                    "finite": True,
                    "ref_loss": 0.01,
                    "rev_loss": 0.01,
                    "max_forward_abs_err": 1e-6 if dtype_name == "float32" else 1e-15,
                    "max_grad_abs_err": 1e-5 if dtype_name == "float32" else 1e-14,
                    "rel_grad_l2_err": 1e-4 if dtype_name == "float32" else 1e-13,
                    "grad_cosine_similarity": 1.0,
                }
                for n_steps in scaling.GRAD_HORIZONS
            ]
            (points_dir / f"{tag}.json").write_text(json.dumps({
                "dim": dim, "dtype": dtype_name, "records": recs,
            }), encoding="utf-8")

    summary = scaling.aggregate_scaling(tmp_path)
    assert summary["benchmark_points"] == 28
    assert summary["grad_audit_points"] == 32
    assert (tmp_path / "scaling_vram_runtime.csv").is_file()
    assert (tmp_path / "precision_gradient_drift.csv").is_file()
    assert (tmp_path / "scaling_summary.json").is_file()
    pair = summary["paired_comparisons"][-1]
    assert pair["vram_ratio_recfull_over_rev"] == pytest.approx(10.0)
    assert pair["speedup_vs_recfull"] == pytest.approx(3.5)
