"""Phase-2 tests for duration-aware HSMM Viterbi inference."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hms.core.gmm import DiagGMM
from hms.core.hmm import HMMState, LeftToRightHMM
from hms.core.hsmm import ExplicitDurationHSMM, ImpossiblePathError
from hms.core.hsmm_duration import DiscreteLogNormalDuration


class CategoricalDuration:
    """Tiny exact PMF used for hand calculations and exhaustive oracles."""

    def __init__(self, probabilities):
        self.probabilities = dict(probabilities)

    def log_pmf(self, durations):
        values = np.asarray(durations)
        if values.ndim == 0:
            return math.log(self.probabilities[int(values)]) \
                if int(values) in self.probabilities else -math.inf
        return np.asarray([
            math.log(self.probabilities[int(d)])
            if int(d) in self.probabilities else -math.inf
            for d in values.flat], dtype=np.float64).reshape(values.shape)

    def log_table(self, max_duration):
        return self.log_pmf(np.arange(1, max_duration + 1))


def chain_transitions(n_states):
    """Deterministic START -> 0 -> ... -> final -> END topology."""
    matrix = np.zeros((n_states + 2, n_states + 2), dtype=np.float64)
    matrix[0, 1] = 1.0
    for state in range(n_states - 1):
        matrix[state + 1, state + 2] = 1.0
    matrix[n_states, n_states + 1] = 1.0
    return matrix


def enumerate_paths(emissions, durations, transitions,
                    min_durations=None, max_durations=None):
    """Brute-force joint score for every legal duration segmentation."""
    n_frames, n_states = emissions.shape
    minimum = min_durations or [1] * n_states
    maximum = max_durations or [n_frames] * n_states
    start = transitions[0, 1:n_states + 1]
    end_index = n_states + 1
    results = []

    def visit(state, frame, path, segment_states, segment_durations, score):
        limit = min(maximum[state], n_frames - frame)
        for duration in range(minimum[state], limit + 1):
            log_duration = durations[state].log_pmf(duration)
            if not math.isfinite(log_duration):
                continue
            emission_score = float(emissions[frame:frame + duration, state].sum())
            segment_score = score + log_duration + emission_score
            next_path = path + [state] * duration
            next_states = segment_states + [state]
            next_durations = segment_durations + [duration]
            for nxt in range(state + 1, n_states):
                probability = transitions[state + 1, nxt + 1]
                if probability > 0.0:
                    visit(nxt, frame + duration, next_path, next_states,
                          next_durations, segment_score + math.log(probability))
            if transitions[state + 1, end_index] > 0.0 \
                    and frame + duration == n_frames:
                results.append((segment_score + math.log(
                    transitions[state + 1, end_index]), next_path,
                    next_states, next_durations))

    for first_state in range(n_states):
        probability = start[first_state]
        if probability > 0.0:
            visit(first_state, 0, [], [], [], math.log(probability))
    return results


def test_hand_calculated_two_state_segmentation_and_traceback():
    duration0 = CategoricalDuration({1: 0.25, 2: 0.75})
    duration1 = CategoricalDuration({1: 0.6, 2: 0.4})
    decoder = ExplicitDurationHSMM([duration0, duration1], chain_transitions(2))
    result = decoder.viterbi(np.zeros((3, 2)))

    assert result.score == pytest.approx(math.log(0.75 * 0.6))
    assert result.state_path.tolist() == [0, 0, 1]
    assert result.segment_states.tolist() == [0, 1]
    assert result.segment_durations.tolist() == [2, 1]
    assert result.boundaries.tolist() == [0, 2, 3]
    assert result.n_frames == 3 and result.n_segments == 2


def test_viterbi_matches_exhaustive_enumeration_with_skip_edge():
    durations = [
        CategoricalDuration({1: 0.2, 2: 0.5, 3: 0.3}),
        CategoricalDuration({1: 0.6, 2: 0.4}),
        CategoricalDuration({1: 0.3, 2: 0.4, 3: 0.3}),
    ]
    transitions = np.zeros((5, 5), dtype=np.float64)
    transitions[0, 1] = 1.0
    transitions[1, 2] = 0.4
    transitions[1, 3] = 0.6
    transitions[2, 3] = 1.0
    transitions[3, 4] = 1.0
    emissions = np.array([
        [0.1, -0.7, 0.0],
        [0.3, 0.0, -0.4],
        [-0.2, 0.4, 0.2],
        [0.0, -0.3, 0.7],
        [0.5, 0.2, -0.1],
    ])
    candidates = enumerate_paths(emissions, durations, transitions)
    expected = max(candidates, key=lambda item: item[0])
    result = ExplicitDurationHSMM(durations, transitions).viterbi(emissions)
    assert result.score == pytest.approx(expected[0])
    assert result.state_path.tolist() == expected[1]
    assert result.segment_states.tolist() == expected[2]
    assert result.segment_durations.tolist() == expected[3]


def test_viterbi_matches_exhaustive_enumeration_for_multiple_sequences():
    durations = [
        CategoricalDuration({1: 0.4, 2: 0.6}),
        CategoricalDuration({1: 0.3, 2: 0.7}),
    ]
    transitions = chain_transitions(2)
    decoder = ExplicitDurationHSMM(durations, transitions)
    rng = np.random.default_rng(71)
    for n_frames in range(2, 7):
        for _ in range(4):
            emissions = rng.normal(size=(n_frames, 2))
            candidates = enumerate_paths(emissions, durations, transitions)
            if not candidates:
                with pytest.raises(ImpossiblePathError):
                    decoder.viterbi(emissions)
                continue
            expected = max(candidates, key=lambda item: item[0])
            result = decoder.viterbi(emissions)
            assert result.score == pytest.approx(expected[0])
            assert result.state_path.tolist() == expected[1]


def test_deterministic_tie_break_prefers_shorter_final_segment():
    duration = CategoricalDuration({1: 0.5, 2: 0.5})
    result = ExplicitDurationHSMM([duration, duration], chain_transitions(2)) \
        .viterbi(np.zeros((3, 2)))
    # Both [1,2] and [2,1] segment lengths score the same. Candidate durations
    # are visited ascending, so the final state's one-frame segment wins.
    assert result.segment_durations.tolist() == [2, 1]
    assert result.state_path.tolist() == [0, 0, 1]


def test_start_and_end_boundaries_may_be_configured_explicitly():
    # State 1 is a legal terminal for this one-frame sequence even though it is
    # not the last state; state 2 is unreachable from START.
    transitions = np.zeros((4, 4), dtype=np.float64)
    transitions[0, 1] = 1.0
    transitions[1, 3] = 1.0
    transitions[2, 3] = 1.0
    durations = [CategoricalDuration({1: 1.0}),
                 CategoricalDuration({1: 1.0})]
    result = ExplicitDurationHSMM(durations, transitions).viterbi(
        np.array([[0.0, -100.0]]))
    assert result.state_path.tolist() == [0]
    assert result.boundaries.tolist() == [0, 1]
    assert result.score == pytest.approx(0.0)


def test_duration_bounds_are_inclusive_per_state_and_not_renormalized():
    durations = [CategoricalDuration({1: 0.2, 2: 0.3, 3: 0.5}),
                 CategoricalDuration({1: 0.4, 2: 0.6})]
    decoder = ExplicitDurationHSMM(
        durations, chain_transitions(2), min_durations=[2, 1],
        max_durations=[3, 1])
    result = decoder.viterbi(np.zeros((3, 2)))
    assert result.segment_durations.tolist() == [2, 1]
    assert result.score == pytest.approx(math.log(0.3 * 0.4))


def test_impossible_length_and_duration_support_raise():
    durations = [CategoricalDuration({1: 1.0}),
                 CategoricalDuration({1: 1.0})]
    decoder = ExplicitDurationHSMM(
        durations, chain_transitions(2), max_durations=1)
    with pytest.raises(ImpossiblePathError, match="no legal HSMM path"):
        decoder.viterbi(np.zeros((3, 2)))
    with pytest.raises(ImpossiblePathError):
        decoder.viterbi(np.zeros((1, 2)))

    # Enough frames in principle, but neither state PMF supports duration 2.
    unsupported = ExplicitDurationHSMM(
        [CategoricalDuration({1: 1.0}), CategoricalDuration({1: 1.0})],
        chain_transitions(2))
    with pytest.raises(ImpossiblePathError):
        unsupported.viterbi(np.zeros((4, 2)))


def test_impossible_emission_segment_is_not_used():
    durations = [CategoricalDuration({1: 0.5, 2: 0.5}),
                 CategoricalDuration({1: 1.0})]
    result = ExplicitDurationHSMM(durations, chain_transitions(2)).viterbi(
        np.array([[0.0, -np.inf], [0.0, 0.0], [0.0, 0.0]]))
    assert result.state_path.tolist() == [0, 0, 1]
    with pytest.raises(ImpossiblePathError):
        ExplicitDurationHSMM(
            [CategoricalDuration({1: 1.0})], chain_transitions(1)).viterbi(
                np.array([[-np.inf]]))


def test_numerical_stability_with_large_negative_emission_scores():
    duration = CategoricalDuration({1: 0.2, 2: 0.3, 3: 0.5})
    decoder = ExplicitDurationHSMM([duration], chain_transitions(1))
    result = decoder.viterbi(np.full((3, 1), -1e200))
    assert math.isfinite(result.score)
    assert result.score == pytest.approx(-3e200)
    assert result.state_path.tolist() == [0, 0, 0]


def test_phase1_discrete_lognormal_duration_api_is_used_directly():
    durations = [DiscreteLogNormalDuration(math.log(2.0), 0.3),
                 DiscreteLogNormalDuration(math.log(1.5), 0.4)]
    result = ExplicitDurationHSMM(durations, chain_transitions(2)).viterbi(
        np.zeros((3, 2)))
    assert result.segment_durations.sum() == 3
    assert result.state_path.shape == (3,)


def test_duration_fit_wrapper_is_unwrapped():
    from hms.core.hsmm_duration import fit_state_duration

    prior = DiscreteLogNormalDuration(math.log(2.0), 0.5)
    fit = fit_state_duration([1], prior=prior, min_samples=2)
    decoder = ExplicitDurationHSMM([fit], chain_transitions(1))
    result = decoder.viterbi(np.zeros((1, 1)))
    assert result.state_path.tolist() == [0]


def test_existing_hmm_gmm_emissions_work_without_changing_v1():
    hmm = LeftToRightHMM(n_states=2)
    hmm.states = [
        HMMState(DiagGMM.single_gaussian(np.array([0.0]), np.array([0.2]))),
        HMMState(DiagGMM.single_gaussian(np.array([3.0]), np.array([0.2]))),
    ]
    before = hmm.self_loops.copy()
    decoder = ExplicitDurationHSMM(
        [CategoricalDuration({1: 0.5, 2: 0.5}),
         CategoricalDuration({1: 0.5, 2: 0.5})], chain_transitions(2))
    result = decoder.decode_observations(
        np.array([[0.0], [0.1], [3.0]]), hmm)
    assert result.state_path.tolist() == [0, 0, 1]
    assert np.array_equal(hmm.self_loops, before)


def test_invalid_transition_topologies_are_rejected():
    duration = CategoricalDuration({1: 1.0})
    base = chain_transitions(2)

    bad = base.copy()
    bad[1, 1] = 0.2
    bad[1, 2] = 0.8
    with pytest.raises(ValueError, match="self-loops"):
        ExplicitDurationHSMM([duration, duration], bad)

    bad = base.copy()
    bad[2, 1] = 1.0
    bad[2, 3] = 0.0
    with pytest.raises(ValueError, match="strictly forward"):
        ExplicitDurationHSMM([duration, duration], bad)

    bad = base.copy()
    bad[0, 1] = 0.5
    with pytest.raises(ValueError, match="sum to one"):
        ExplicitDurationHSMM([duration, duration], bad)

    bad = base.copy()
    bad[3, 1] = 1.0
    with pytest.raises(ValueError, match="outgoing transitions"):
        ExplicitDurationHSMM([duration, duration], bad)


def test_invalid_emission_matrices_are_rejected():
    decoder = ExplicitDurationHSMM(
        [CategoricalDuration({1: 1.0})], chain_transitions(1))
    for matrix in (np.zeros(1), np.zeros((2, 2)),
                   np.array([[np.nan]]), np.array([[np.inf]]),
                   np.zeros((0, 1))):
        with pytest.raises(ValueError):
            decoder.viterbi(matrix)


def test_invalid_duration_bounds_are_rejected():
    duration = CategoricalDuration({1: 1.0})
    with pytest.raises(ValueError, match="below minimum"):
        ExplicitDurationHSMM([duration], chain_transitions(1),
                             min_durations=2, max_durations=1)
    with pytest.raises(ValueError, match="entries"):
        ExplicitDurationHSMM([duration, duration], chain_transitions(2),
                             min_durations=[1])
