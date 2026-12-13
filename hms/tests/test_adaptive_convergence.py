"""Adaptive outer-loop convergence tests for embedded HMM training."""

import numpy as np
import pytest

from hms.core.gmm import DiagGMM
from hms.core.hmm import LeftToRightHMM
from hms.core.trainer import TrainingConfig


def data(seed=71):
    rng = np.random.default_rng(seed)
    sequences = []
    for lengths in ((8, 14), (9, 13), (7, 15)):
        sequences.append(np.concatenate([
            rng.normal(-2.0, 0.35, (lengths[0], 2)),
            rng.normal(2.0, 0.35, (lengths[1], 2)),
        ]))
    return sequences


def arrays_equal(left, right):
    return all(np.array_equal(left[key], right[key])
               for key in left)


def test_viterbi_stops_before_mstep_on_stable_assignments():
    sequences = data()
    adaptive = LeftToRightHMM(2)
    fixed = LeftToRightHMM(2)
    adaptive.train(sequences, n_iterations=6, seed=2, early_stopping=True,
                   min_iterations=1)
    adaptive_iterations = adaptive.training_diagnostics["iterations_performed"]
    fixed.train(sequences, n_iterations=adaptive_iterations + 1, seed=2,
                early_stopping=False)

    assert adaptive.training_diagnostics["converged"]
    assert 1 < adaptive_iterations < 6
    # The fixed run's final M-step consumes already-stable assignments; for
    # one-component GMMs it leaves the adaptive model unchanged.
    assert arrays_equal(adaptive.to_arrays(), fixed.to_arrays())


def two_component_data():
    rng = np.random.default_rng(112)
    return np.concatenate([
        rng.normal([-1.0, 0.0], 1.2, (35, 2)),
        rng.normal([1.0, 0.0], 1.2, (35, 2)),
    ])


def test_multicomponent_identical_assignments_reuse_initialization(monkeypatch):
    """Repeated hard assignments reuse their k-means++ seed before stopping."""
    sequence = two_component_data()
    seed_a = DiagGMM.fit(sequence, n_components=2, seed=100)
    seed_b = DiagGMM.fit(sequence, n_components=2, seed=200)
    # The legacy per-iteration seed can produce measurably different fitted
    # parameters despite the exact same one-state assignment.
    assert not np.array_equal(seed_a.means, seed_b.means)

    original_fit = DiagGMM.fit.__func__
    fit_seeds = []

    def record_fit(cls, X, *args, **kwargs):
        fit_seeds.append(kwargs["seed"])
        return original_fit(cls, X, *args, **kwargs)

    monkeypatch.setattr(DiagGMM, "fit", classmethod(record_fit))
    model = LeftToRightHMM(1)
    model.train([sequence], n_components=2, n_iterations=6, seed=0,
                early_stopping=True, min_iterations=2)

    assert fit_seeds == [100, 100]
    assert model.training_diagnostics["converged"]
    assert model.training_diagnostics["iterations_performed"] == 2


def test_identical_assignments_do_not_converge_while_gmms_change(monkeypatch):
    """The parameter criterion blocks assignment-only convergence."""
    original_fit = DiagGMM.fit.__func__
    calls = 0

    def changing_fit(cls, X, *args, **kwargs):
        nonlocal calls
        calls += 1
        fitted = original_fit(cls, X, *args, **kwargs)
        # Deliberately model an unstable initializer even when its seed and
        # assigned observations repeat. The convergence check must observe it.
        fitted.means = fitted.means + calls * 0.02
        return fitted

    monkeypatch.setattr(DiagGMM, "fit", classmethod(changing_fit))
    model = LeftToRightHMM(1)
    model.train([two_component_data()], n_components=2, n_iterations=4,
                seed=8, early_stopping=True, min_iterations=1)

    assert calls == 4
    assert model.training_diagnostics["iterations_performed"] == 4
    assert not model.training_diagnostics["converged"]


def test_multicomponent_adaptive_training_is_deterministic():
    sequence = two_component_data()
    first, second = LeftToRightHMM(1), LeftToRightHMM(1)
    for model in (first, second):
        model.train([sequence], n_components=2, n_iterations=6, seed=29,
                    early_stopping=True)
    assert arrays_equal(first.to_arrays(), second.to_arrays())
    assert first.training_diagnostics == second.training_diagnostics


def test_viterbi_minimum_iteration_count_and_multiple_sequences():
    sequences = data()
    sequences.insert(1, np.zeros((0, 2)))
    sequences.append(np.array([[0.1, -0.2]]))
    hmm = LeftToRightHMM(3)
    hmm.train(sequences, n_components=2, n_iterations=7, seed=3,
              early_stopping=True, min_iterations=3)
    assert hmm.training_diagnostics["iterations_performed"] >= 3
    assert hmm.training_diagnostics["iterations_performed"] <= 7
    assert hmm.is_trained()


def test_viterbi_limit_and_disabled_early_stopping():
    sequences = data()
    limited = LeftToRightHMM(2)
    limited.train(sequences, n_iterations=1, seed=5)
    assert limited.training_diagnostics["iterations_performed"] == 1
    assert not limited.training_diagnostics["converged"]

    fixed = LeftToRightHMM(2)
    fixed.train(sequences, n_iterations=4, seed=5, early_stopping=False)
    assert fixed.training_diagnostics["iterations_performed"] == 4
    assert not fixed.training_diagnostics["converged"]


def test_viterbi_repeated_training_is_deterministic():
    first, second = LeftToRightHMM(2), LeftToRightHMM(2)
    first.train(data(), n_iterations=6, seed=19, early_stopping=True)
    second.train(data(), n_iterations=6, seed=19, early_stopping=True)
    assert arrays_equal(first.to_arrays(), second.to_arrays())
    assert first.training_diagnostics == second.training_diagnostics


def test_baum_welch_convergence_tracks_total_likelihood():
    hmm = LeftToRightHMM(2)
    sequences = data()
    sequences.insert(0, np.zeros((0, 2)))
    hmm.train(sequences, method="baum_welch", n_iterations=8, seed=4,
              early_stopping=True, min_iterations=2, convergence_tol=1e9)
    diagnostics = hmm.training_diagnostics
    assert diagnostics["iterations_performed"] == 2
    assert diagnostics["converged"]
    assert np.isfinite(diagnostics["final_log_likelihood"])
    assert diagnostics["method"] == "baum_welch"


def test_baum_welch_non_finite_likelihood_fails_loudly(monkeypatch):
    hmm = LeftToRightHMM(2)
    monkeypatch.setattr(hmm, "log_likelihood", lambda _sequence: float("nan"))
    with pytest.raises(FloatingPointError, match="non-finite"):
        hmm.train(data(), method="baum_welch", n_iterations=3)


def test_training_config_validates_convergence_settings_and_old_defaults():
    assert TrainingConfig.from_dict({"n_iterations": 1}).early_stopping
    with pytest.raises(ValueError, match="min_iterations"):
        TrainingConfig(min_iterations=0)
    with pytest.raises(ValueError, match="finite"):
        TrainingConfig(convergence_tol=float("nan"))
    with pytest.raises(ValueError, match="early_stopping"):
        TrainingConfig(early_stopping=1)
