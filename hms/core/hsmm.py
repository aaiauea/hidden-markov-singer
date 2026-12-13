"""Explicit-duration left-to-right HSMM inference for HMS v2.

This module is independent of the v1 HMM implementation. It consumes
frame/state emission log likelihoods (or calls an existing HMM's unchanged
``emission_log_likelihood`` method) and Phase-1 duration distributions, then
runs completed-segment Viterbi with strict START/END boundaries.

The transition matrix uses indices ``START=0``, ``state i = i+1``, and
``END=S+1``. It must describe a normalized, forward-only acyclic topology;
state self loops are forbidden because residence time is represented by the
explicit duration PMF. Duration bounds restrict admissible candidates but do
not renormalize the underlying PMF.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

from hms.core.hsmm_duration import DiscreteLogNormalDuration, DurationFit


class ImpossiblePathError(ValueError):
    """Raised when no legal state-duration path explains the whole sequence."""


@dataclass(frozen=True)
class HSMMDecodeResult:
    """Viterbi path and complete segment traceback for one observation sequence."""

    state_path: np.ndarray
    segment_states: np.ndarray
    segment_durations: np.ndarray
    boundaries: np.ndarray
    score: float

    @property
    def n_frames(self) -> int:
        return int(len(self.state_path))

    @property
    def n_segments(self) -> int:
        return int(len(self.segment_states))


DurationDistribution = Union[DiscreteLogNormalDuration, DurationFit]


def _integer_bound(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        result = int(value)
        valid = np.isfinite(value) and result == value and result >= minimum
    except (TypeError, ValueError, OverflowError):
        valid = False
        result = minimum
    if not valid:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


def _per_state_bounds(value: Any, n_states: int, name: str,
                      default: Optional[int]) -> Tuple[Optional[int], ...]:
    if value is None:
        return tuple(default for _ in range(n_states))
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        item = _integer_bound(value, name)
        return tuple(item for _ in range(n_states))
    if isinstance(value, (float, np.floating)):
        item = _integer_bound(value, name)
        return tuple(item for _ in range(n_states))
    try:
        values = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer or one value per state") from exc
    if len(values) != n_states:
        raise ValueError(f"{name} must have {n_states} entries, got {len(values)}")
    result = []
    for index, item in enumerate(values):
        if item is None and default is None:
            result.append(None)
        else:
            result.append(_integer_bound(item, f"{name}[{index}]"))
    return tuple(result)


def _coerce_emissions(emissions: Any, n_states: int) -> np.ndarray:
    try:
        values = np.asarray(emissions, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("emission scores must be a numeric (frames, states) matrix") from exc
    if values.ndim != 2 or values.shape[1] != n_states or values.shape[0] == 0:
        raise ValueError(
            f"emission scores must have shape (T, {n_states}) with T > 0; "
            f"got {values.shape}")
    if np.isnan(values).any() or np.isposinf(values).any():
        raise ValueError("emission scores may be finite or -inf, not NaN or +inf")
    return values


class ExplicitDurationHSMM:
    """Viterbi decoder for a forward-only explicit-duration state model.

    Parameters
    ----------
    durations:
        One Phase-1 ``DiscreteLogNormalDuration`` or ``DurationFit`` per state.
        A small object implementing ``log_pmf`` is also accepted to permit
        categorical test distributions and future interchangeable PMFs.
    transitions:
        Probability matrix of shape ``(S+2, S+2)`` with START at index 0,
        states at ``1..S`` and END at ``S+1``. Each START/state row sums to one.
        State transitions may only move to a later state or END; self-loops,
        backward edges, transitions into START, and transitions out of END are
        rejected.
    min_durations, max_durations:
        Inclusive per-state candidate bounds. Scalars apply to every state;
        sequences specify one value per state. ``max_durations=None`` means
        unbounded above. Bounds do not renormalize the supplied PMFs.
    """

    START = 0

    def __init__(self, durations: Sequence[DurationDistribution],
                 transitions: np.ndarray, min_durations: Any = 1,
                 max_durations: Any = None) -> None:
        self.durations = tuple(
            item.distribution if isinstance(item, DurationFit) else item
            for item in durations)
        self.n_states = len(self.durations)
        if self.n_states < 1:
            raise ValueError("an HSMM needs at least one state")
        for index, distribution in enumerate(self.durations):
            if not callable(getattr(distribution, "log_pmf", None)):
                raise TypeError(f"duration distribution {index} must provide log_pmf")

        self.min_durations = _per_state_bounds(
            min_durations, self.n_states, "min_durations", 1)
        self.max_durations = _per_state_bounds(
            max_durations, self.n_states, "max_durations", None)
        for index, (lower, upper) in enumerate(zip(self.min_durations,
                                                   self.max_durations)):
            if upper is not None and upper < lower:
                raise ValueError(
                    f"max_durations[{index}]={upper} is below minimum {lower}")

        self.transitions = self._validate_transitions(transitions)
        with np.errstate(divide="ignore"):
            self.log_transitions = np.log(self.transitions)
        # Precompute sparse incoming edges once. Scanning every state for each
        # (frame, destination) would add avoidable O(T*S^2) Python work even
        # for the ordinary chain, whose edge count is only O(S).
        self._incoming_sources = tuple(
            tuple(([self.START] if self.transitions[0, state + 1] > 0.0 else [])
                  + [i + 1 for i in range(self.n_states)
                     if self.transitions[i + 1, state + 1] > 0.0])
            for state in range(self.n_states))

    def _validate_transitions(self, transitions: np.ndarray) -> np.ndarray:
        try:
            matrix = np.asarray(transitions, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("transitions must be a numeric probability matrix") from exc
        expected = self.n_states + 2
        if matrix.shape != (expected, expected):
            raise ValueError(
                f"transitions must have shape ({expected}, {expected}) "
                f"for START, {self.n_states} states, and END; got {matrix.shape}")
        if not np.isfinite(matrix).all() or (matrix < 0.0).any():
            raise ValueError("transition probabilities must be finite and non-negative")
        if (matrix > 1.0 + 1e-12).any():
            raise ValueError("transition probabilities must not exceed one")
        end = self.n_states + 1
        if np.any(matrix[1:, 0] != 0.0):
            raise ValueError("transitions into START are not legal")
        if np.any(matrix[end] != 0.0):
            raise ValueError("END must not have outgoing transitions")
        if matrix[0, end] != 0.0:
            raise ValueError("zero-frame START-to-END paths are not supported")
        if np.any(np.diag(matrix[1:self.n_states + 1, 1:self.n_states + 1]) != 0.0):
            raise ValueError("state self-loops are forbidden; use explicit durations")
        state_edges = matrix[1:self.n_states + 1, 1:self.n_states + 1]
        if np.tril(state_edges).any():
            raise ValueError("state transitions must move strictly forward")
        row_sums = matrix[:end].sum(axis=1)
        if not np.allclose(row_sums, 1.0, rtol=1e-10, atol=1e-12):
            raise ValueError(
                "each START/state transition row must sum to one, including END")
        return matrix.copy()

    def _duration_table(self, state: int, limit: int) -> np.ndarray:
        distribution = self.durations[state]
        if limit <= 0:
            return np.zeros(0, dtype=np.float64)
        if callable(getattr(distribution, "log_table", None)):
            values = np.asarray(distribution.log_table(limit), dtype=np.float64)
        else:
            values = np.asarray(distribution.log_pmf(
                np.arange(1, limit + 1, dtype=np.int64)), dtype=np.float64)
        if values.shape != (limit,):
            raise ValueError(
                f"duration distribution {state} returned table shape {values.shape}, "
                f"expected ({limit},)")
        if np.isnan(values).any() or np.isposinf(values).any():
            raise ValueError("duration log PMFs may be finite or -inf, not NaN or +inf")
        return values

    def viterbi(self, emission_log_likelihoods: np.ndarray) -> HSMMDecodeResult:
        """Decode a ``(T, S)`` emission-log-likelihood matrix.

        Segment emissions are summed with per-state cumulative sums. Any
        segment containing a ``-inf`` emission is impossible; separate prefix
        counts avoid the ``-inf - -inf`` NaN problem. Equal scores are resolved
        deterministically: shortest current duration first, then START before
        lower-index predecessor states, and lower-index terminal state first.
        """
        emissions = _coerce_emissions(emission_log_likelihoods, self.n_states)
        n_frames = len(emissions)
        n_states = self.n_states
        end = n_states + 1

        valid = np.isfinite(emissions)
        safe_emissions = np.where(valid, emissions, 0.0)
        prefix = np.zeros((n_frames + 1, n_states), dtype=np.float64)
        prefix[1:] = np.cumsum(safe_emissions, axis=0, dtype=np.float64)
        if not np.isfinite(prefix).all():
            raise FloatingPointError("emission cumulative sums overflowed float64")
        impossible_prefix = np.zeros((n_frames + 1, n_states), dtype=np.int64)
        impossible_prefix[1:] = np.cumsum(~valid, axis=0, dtype=np.int64)

        duration_logs = []
        for state in range(n_states):
            upper = self.max_durations[state]
            limit = n_frames if upper is None else min(n_frames, upper)
            duration_logs.append(self._duration_table(state, limit))

        # DP columns: virtual START followed by completed states. A START score
        # exists only at boundary 0. State columns hold completed-segment scores.
        scores = np.full((n_frames + 1, n_states + 1), -np.inf,
                         dtype=np.float64)
        scores[0, self.START] = 0.0
        back_state = np.full((n_frames + 1, n_states), -2, dtype=np.int64)
        back_duration = np.zeros((n_frames + 1, n_states), dtype=np.int64)

        for stop in range(1, n_frames + 1):
            for state in range(n_states):
                lower = self.min_durations[state]
                upper = self.max_durations[state]
                max_d = min(stop, upper if upper is not None else stop)
                if max_d < lower:
                    continue
                durations = np.arange(lower, max_d + 1, dtype=np.int64)
                starts = stop - durations
                emissions_sum = prefix[stop, state] - prefix[starts, state]
                has_impossible_emission = (
                    impossible_prefix[stop, state]
                    - impossible_prefix[starts, state]) > 0
                emissions_sum[has_impossible_emission] = -np.inf
                duration_scores = duration_logs[state][durations - 1]

                # Incoming sources are ordered START, then ascending state
                # index, which defines deterministic predecessor tie behavior.
                sources = self._incoming_sources[state]
                if not sources:
                    continue
                predecessor_scores = np.empty((len(sources), len(durations)),
                                              dtype=np.float64)
                for row, source in enumerate(sources):
                    predecessor_scores[row] = (
                        scores[starts, source]
                        + self.log_transitions[source, state + 1])
                source_choice = np.argmax(predecessor_scores, axis=0)
                best_predecessor = predecessor_scores[
                    source_choice, np.arange(len(durations))]
                candidate_scores = duration_scores + emissions_sum + best_predecessor
                best_index = int(np.argmax(candidate_scores))
                best_score = float(candidate_scores[best_index])
                if not np.isfinite(best_score):
                    continue
                scores[stop, state + 1] = best_score
                source = sources[int(source_choice[best_index])]
                back_state[stop, state] = -1 if source == self.START else source - 1
                back_duration[stop, state] = int(durations[best_index])

        terminal_scores = (scores[n_frames, 1:n_states + 1]
                           + self.log_transitions[1:n_states + 1, end])
        final_state = int(np.argmax(terminal_scores))
        best_score = float(terminal_scores[final_state])
        if not np.isfinite(best_score):
            raise ImpossiblePathError(
                f"no legal HSMM path covers all {n_frames} frames and reaches END "
                f"under the configured transitions and duration bounds")

        # Follow completed-segment backpointers from END to START.
        reverse_segments = []
        stop = n_frames
        state = final_state
        while stop > 0:
            duration = int(back_duration[stop, state])
            predecessor = int(back_state[stop, state])
            if duration < 1 or predecessor == -2:
                raise RuntimeError("corrupt HSMM traceback: missing segment backpointer")
            start = stop - duration
            if start < 0:
                raise RuntimeError("corrupt HSMM traceback: duration exceeds boundary")
            reverse_segments.append((state, duration, start, stop))
            stop = start
            if predecessor == -1:
                if stop != 0:
                    raise RuntimeError("corrupt HSMM traceback: START before boundary zero")
                break
            if predecessor < 0 or predecessor >= n_states:
                raise RuntimeError("corrupt HSMM traceback: invalid predecessor state")
            state = predecessor
        if stop != 0:
            raise RuntimeError("corrupt HSMM traceback did not reach START")

        segments = list(reversed(reverse_segments))
        segment_states = np.asarray([item[0] for item in segments], dtype=np.int64)
        segment_durations = np.asarray([item[1] for item in segments], dtype=np.int64)
        boundaries = np.empty(len(segments) + 1, dtype=np.int64)
        boundaries[0] = 0
        boundaries[1:] = np.cumsum(segment_durations)
        if boundaries[-1] != n_frames:
            raise RuntimeError("corrupt HSMM traceback does not cover every frame")
        state_path = np.repeat(segment_states, segment_durations)
        if len(state_path) != n_frames:
            raise RuntimeError("corrupt HSMM traceback has incorrect frame count")
        return HSMMDecodeResult(state_path, segment_states,
                                segment_durations, boundaries, best_score)

    def decode_observations(self, observations: np.ndarray,
                            emission_model: Any) -> HSMMDecodeResult:
        """Decode observations using a compatible existing GMM emission model.

        ``emission_model`` must expose ``emission_log_likelihood(X)`` returning
        ``(T,S)`` scores. This works with v1 ``LeftToRightHMM`` objects without
        changing their transitions, self-loops, methods, or serialization.
        """
        method = getattr(emission_model, "emission_log_likelihood", None)
        if not callable(method):
            raise TypeError("emission_model must provide emission_log_likelihood(X)")
        return self.viterbi(method(observations))
