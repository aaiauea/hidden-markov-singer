"""Phase-3 tests for independent HSMM-GMM hard-EM training."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hms.core.gmm import DiagGMM
from hms.core.hsmm_duration import DiscreteLogNormalDuration
from hms.core.hsmm_training import HSMMGMMTrainer


def separated_two_state_sequences(seed=23):
    rng = np.random.default_rng(seed)
    sequences = []
    durations = []
    for d0, d1 in [(4, 8), (5, 7), (6, 9), (5, 8), (4, 7), (6, 8)]:
        x0 = rng.normal(-4.0, 0.08, size=(d0, 2))
        x1 = rng.normal(4.0, 0.08, size=(d1, 2))
        sequences.append(np.concatenate([x0, x1]))
        durations.append((d0, d1))
    return sequences, durations


def test_hard_em_recovers_separated_state_durations_and_emissions():
    sequences, truth = separated_two_state_sequences()
    trainer = HSMMGMMTrainer(
        n_states=2, n_components=1, n_iterations=6, seed=7,
        early_stopping=True, min_iterations=2)
    unit = trainer.fit(sequences)

    assert unit.training_diagnostics.method == "viterbi_hard_em"
    assert unit.n_states == 2
    assert unit.states[0].gmm.means[:, 0].mean() < -3.5
    assert unit.states[1].gmm.means[:, 0].mean() > 3.5
    expected0 = np.exp(np.mean(np.log([pair[0] for pair in truth])))
    expected1 = np.exp(np.mean(np.log([pair[1] for pair in truth])))
    assert np.exp(unit.states[0].duration.distribution.mu) == pytest.approx(
        expected0, abs=1.0)
    assert np.exp(unit.states[1].duration.distribution.mu) == pytest.approx(
        expected1, abs=1.2)
    assert [state.duration.count for state in unit.states] == [len(truth)] * 2
    assert np.allclose(unit.transitions[0:3].sum(axis=1), 1.0)
    assert np.array_equal(unit.transitions[1, 2:3], np.array([1.0]))
    assert np.array_equal(unit.transitions[2, 3:4], np.array([1.0]))


def test_transition_estimates_are_normalized_and_obey_skip_topology():
    sequences, _ = separated_two_state_sequences()
    # A third state allows the first state to advance or skip state 1.
    rng = np.random.default_rng(9)
    three_state = []
    for _ in range(6):
        three_state.append(np.concatenate([
            rng.normal(-5.0, 0.1, (4, 1)),
            rng.normal(0.0, 0.1, (4, 1)),
            rng.normal(5.0, 0.1, (4, 1)),
        ]))
    prior = [DiscreteLogNormalDuration(math.log(4), 0.5)] * 3
    unit = HSMMGMMTrainer(
        3, allow_skip=True, duration_priors=prior,
        min_duration_samples=2, n_iterations=2, seed=4).fit(three_state)
    matrix = unit.transitions
    assert np.allclose(matrix[:-1].sum(axis=1), 1.0)
    assert matrix[1, 2] > 0.0 and matrix[1, 3] > 0.0
    assert matrix[1, 1] == 0.0
    assert matrix[2, 3] == 1.0
    assert matrix[3, 4] == 1.0
    assert np.count_nonzero(matrix[4]) == 0


def test_emission_likelihoods_match_the_fitted_diag_gmms():
    sequences, _ = separated_two_state_sequences()
    unit = HSMMGMMTrainer(2, n_iterations=3, seed=8).fit(sequences)
    X = sequences[0]
    actual = unit.emission_log_likelihood(X)
    expected = np.column_stack([state.gmm.log_likelihood(X)
                                for state in unit.states])
    assert np.allclose(actual, expected)
    assert all(isinstance(state.gmm, DiagGMM) for state in unit.states)
    assert unit.viterbi(X).state_path.shape == (len(X),)


def test_sparse_duration_state_requires_or_uses_explicit_prior():
    sequences = [np.array([[0.0], [1.0]])]
    with pytest.raises(ValueError, match="below min_samples"):
        HSMMGMMTrainer(2, n_iterations=1, min_duration_samples=2).fit(sequences)

    prior = DiscreteLogNormalDuration(math.log(1.5), 0.5)
    unit = HSMMGMMTrainer(
        2, duration_priors=[prior, prior], min_duration_samples=2,
        n_iterations=1, seed=3).fit(sequences)
    assert [state.duration.source for state in unit.states] == ["prior", "prior"]
    assert [state.duration.count for state in unit.states] == [1, 1]


def test_unobserved_skipped_state_is_explicitly_bootstrapped_and_prior_backed():
    sequences = [np.array([[-4.0], [4.0]]) for _ in range(3)]
    prior = DiscreteLogNormalDuration(math.log(1.0), 0.5)
    unit = HSMMGMMTrainer(
        3, allow_skip=True, duration_priors=[prior] * 3,
        min_duration_samples=2, n_iterations=2, seed=12).fit(sequences)
    assert unit.states[1].emission_source in ("pooled_bootstrap", "carried")
    assert unit.states[1].duration.source == "prior"
    assert unit.states[1].duration.count == 0
    assert any("state 1 GMM initialized" in note
               for note in unit.training_diagnostics.notes)
    assert unit.training_diagnostics.state_occurrence_counts[1] == 0
    assert np.allclose(unit.transitions[:-1].sum(axis=1), 1.0)


def test_impossible_short_training_sequence_is_rejected_not_truncated():
    sequences = [np.ones((2, 1))]
    with pytest.raises(ValueError, match="no complete START-to-END path"):
        HSMMGMMTrainer(3, allow_skip=False, n_iterations=1).fit(sequences)


def test_unobserved_multiway_transition_row_without_prior_is_rejected():
    # With five states and three frames, the longest legal initialized path is
    # 0 -> 2 -> 4. State 1 is never visited, so its two-way outgoing row has
    # no transition observations; alpha=0 must not invent a normalization.
    sequences = [np.array([[-4.0], [0.0], [4.0]]) for _ in range(3)]
    prior = DiscreteLogNormalDuration(math.log(1.0), 0.5)
    with pytest.raises(ValueError, match="no observations and no smoothing prior"):
        HSMMGMMTrainer(5, allow_skip=True, transition_prior=0.0,
                       duration_priors=[prior] * 5,
                       min_duration_samples=1, n_iterations=1).fit(sequences)


def test_training_is_seeded_and_reports_hard_path_scores_not_likelihood():
    sequences, _ = separated_two_state_sequences(seed=88)
    first = HSMMGMMTrainer(2, n_iterations=5, seed=90).fit(sequences)
    second = HSMMGMMTrainer(2, n_iterations=5, seed=90).fit(sequences)
    assert first.training_diagnostics.method == "viterbi_hard_em"
    assert first.training_diagnostics.to_dict() == second.training_diagnostics.to_dict()
    assert first.training_diagnostics.final_best_path_score is not None
    assert len(first.training_diagnostics.best_path_score_history) == (
        first.training_diagnostics.iterations_performed + 1)
    assert first.training_diagnostics.converged
    assert "log_likelihood" not in first.training_diagnostics.to_dict()
    for state_a, state_b in zip(first.states, second.states):
        assert np.array_equal(state_a.gmm.means, state_b.gmm.means)
        assert state_a.duration == state_b.duration


def test_constant_features_keep_finite_gmms_and_duration_parameters():
    sequences = [np.full((4, 2), 1.25) for _ in range(4)]
    unit = HSMMGMMTrainer(1, n_iterations=3, seed=5).fit(sequences)
    state = unit.states[0]
    assert np.isfinite(state.gmm.means).all()
    assert np.isfinite(state.gmm.variances).all()
    assert (state.gmm.variances > 0.0).all()
    assert math.isfinite(state.duration.distribution.mu)
    assert math.isfinite(state.duration.distribution.sigma)
    assert state.duration.distribution.sigma > 0.0


def test_training_validates_sequences_and_voicing_geometry():
    trainer = HSMMGMMTrainer(1, n_iterations=1)
    with pytest.raises(ValueError, match="at least one sequence"):
        trainer.fit([])
    with pytest.raises(ValueError, match="non-finite"):
        trainer.fit([np.array([[np.nan]])])
    with pytest.raises(ValueError, match="incorrect frame count"):
        trainer.fit([np.ones((3, 1))], voiced=[np.ones(2, dtype=bool)])


def test_per_state_duration_bounds_are_enforced_in_training():
    sequences = [np.concatenate([
        np.full((2, 1), -4.0), np.full((3, 1), 4.0)]) for _ in range(3)]
    unit = HSMMGMMTrainer(
        2, min_durations=[2, 2], max_durations=[3, 3],
        n_iterations=2, seed=11).fit(sequences)
    result = unit.viterbi(sequences[0])
    assert result.segment_durations.min() >= 2
    assert result.segment_durations.max() <= 3


def test_invalid_trainer_settings_fail_early():
    with pytest.raises(ValueError, match="covariance_type"):
        HSMMGMMTrainer(2, covariance_type="full")
    with pytest.raises(ValueError, match="transition_prior"):
        HSMMGMMTrainer(2, transition_prior=-0.1)
    with pytest.raises(ValueError, match="min_iterations"):
        HSMMGMMTrainer(2, n_iterations=2, min_iterations=3)
