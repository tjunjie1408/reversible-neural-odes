import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "claims/white_dwarf_euler/src"
sys.path.insert(0, str(SOURCE))
try:
    audit = importlib.import_module("benchmark_white_dwarf")
finally:
    sys.path.pop(0)


def test_fit_summary_preserves_source_loss_and_timing(capsys):
    summary = audit.summarize_fit(12.5, 2.75, [0.6, 0.2, 0.4], 0.3)
    audit.emit("fit_complete", **summary)
    assert json.loads(capsys.readouterr().out) == {
        "event": "fit_complete",
        "first_update_s": 12.5,
        "timed_training_s": 2.75,
        "timed_updates": 3,
        "best_loss": 0.2,
        "last_timed_pre_update_loss": 0.4,
        "final_loss": 0.3,
    }
    assert audit.summarize_fit(0, 0, [135, 115], 120)["best_loss"] == 100


@pytest.mark.parametrize(
    "first_update_s, training_s, losses, final_loss",
    [(0, 1, [], 0.2), (-1, 1, [0.3], 0.2), (0, float("inf"), [0.3], 0.2),
     (0, 1, [float("nan")], 0.2), (0, 1, [0.3], float("inf"))],
)
def test_fit_summary_rejects_invalid_observations(first_update_s, training_s, losses, final_loss):
    with pytest.raises(ValueError):
        audit.summarize_fit(first_update_s, training_s, losses, final_loss)


def test_reported_state_counts_and_adjoint_configurations():
    assert audit.METHODS["reversible"] == audit.Method(stored_states=2)
    assert audit.METHODS["recursive"] == audit.Method(stored_states=44, recursive_checkpoints=44)


def test_coupled_euler_round_trip():
    state = (np.array([0.4, 0.7]), np.array([0.9, -1.2]))
    parameters = (-0.4, 0.125, 0.999)
    advanced = audit.linear_euler_step(*state, *parameters)
    reconstructed = audit.invert_linear_euler_step(*advanced, *parameters)
    np.testing.assert_allclose(reconstructed, state, rtol=0, atol=3e-16)


def test_reconstructed_adjoint_matches_direct_autodiff_and_finite_difference():
    rate, dt, coupling = -0.4, 0.125, 0.999
    steps, initial, target = 8, 0.7, 0.2

    def matrix(a):
        scaled = dt * a
        mixed = 1 - coupling + scaled
        return np.array([[coupling, mixed], [scaled * coupling, 1 + scaled * mixed]])

    def objective(a):
        state = np.full(2, initial)
        losses = []
        for _ in range(steps):
            state = matrix(a) @ state
            losses.append((state[0] - target) ** 2)
        return np.mean(losses)

    transition = matrix(rate)
    derivative = dt * np.array([[0, 1], [coupling, 1 - coupling + 2 * dt * rate]])
    state = np.full(2, initial)
    tangent = np.zeros_like(state)
    direct = 0.0
    for _ in range(steps):
        tangent = transition @ tangent + derivative @ state
        state = transition @ state
        direct += (2 / steps) * (state[0] - target) * tangent[0]

    cotangent = np.zeros_like(state)
    reconstructed = 0.0
    for _ in range(steps):
        cotangent[0] += (2 / steps) * (state[0] - target)
        state = np.array(audit.invert_linear_euler_step(*state, rate, dt, coupling))
        reconstructed += cotangent @ derivative @ state
        cotangent = transition.T @ cotangent

    epsilon = 1e-6
    finite_difference = (objective(rate + epsilon) - objective(rate - epsilon)) / (2 * epsilon)
    np.testing.assert_allclose(reconstructed, direct, rtol=0, atol=2e-15)
    np.testing.assert_allclose(reconstructed, finite_difference, rtol=0, atol=1e-9)
