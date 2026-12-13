"""Viterbi hard-EM training for HMS v2 HSMM-GMM units.

This is an independent per-unit trainer. It consumes labeled phone-bounded
feature sequences, reuses ``DiagGMM.fit`` for emissions, Phase 1 duration fits,
and Phase 2 ``ExplicitDurationHSMM`` for alignment. It does not construct or
modify a v1 ``LeftToRightHMM`` and does not perform synthesis or serialization.

The implemented estimator is explicitly **classification/Viterbi hard EM**:
state paths are chosen by HSMM Viterbi and parameters are refitted from those
hard paths. Its score diagnostics are joint Viterbi best-path scores, not
marginal data likelihoods and not a monotonic-EM guarantee.

Forward-backward is a separate capability, not an alias for this trainer. Its
segmental forward recurrence would replace each max with log-sum-exp:

    alpha[t,j] = logsumexp_d(log p_j(d) + E_j(t-d,t)
                    + logsumexp_i(alpha[t-d,i] + log q_ij))

with the virtual START candidate only at boundary zero. Summing final-state
scores with their END probabilities gives the marginal phone-segment
probability. A backward recurrence then yields posterior segment/duration and
transition counts; frame-state posteriors must weight GMM component
responsibilities. This is a different soft-EM M-step, especially when total
phone length is conditioned on, and is deliberately not implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from hms.core.gmm import COVARIANCE_TYPES, DEFAULT_VAR_FLOOR, DiagGMM
from hms.core.hsmm import ExplicitDurationHSMM, HSMMDecodeResult
from hms.core.hsmm_duration import (DiscreteLogNormalDuration, DurationFit,
                                    fit_state_duration)


@dataclass
class HSMMTrainingDiagnostics:
    """Convergence/support report for one hard-EM training run."""

    method: str = "viterbi_hard_em"
    iterations_performed: int = 0
    converged: bool = False
    assignments_stable: bool = False
    parameters_stable: bool = False
    best_path_score_history: List[float] = field(default_factory=list)
    final_best_path_score: Optional[float] = None
    state_frame_counts: List[int] = field(default_factory=list)
    state_occurrence_counts: List[int] = field(default_factory=list)
    duration_sources: List[str] = field(default_factory=list)
    emission_sources: List[str] = field(default_factory=list)
    transition_counts: Optional[np.ndarray] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "method": self.method,
            "iterations_performed": int(self.iterations_performed),
            "converged": bool(self.converged),
            "assignments_stable": bool(self.assignments_stable),
            "parameters_stable": bool(self.parameters_stable),
            "best_path_score_history": [float(v)
                                         for v in self.best_path_score_history],
            "final_best_path_score": (None if self.final_best_path_score is None
                                       else float(self.final_best_path_score)),
            "state_frame_counts": list(self.state_frame_counts),
            "state_occurrence_counts": list(self.state_occurrence_counts),
            "duration_sources": list(self.duration_sources),
            "emission_sources": list(self.emission_sources),
            "transition_counts": (None if self.transition_counts is None else
                                  self.transition_counts.tolist()),
            "notes": list(self.notes),
        }


@dataclass
class HSMMGMMState:
    """One independent HSMM state: GMM emission plus explicit duration fit."""

    gmm: DiagGMM
    duration: DurationFit
    voiced_prob: Optional[float] = None
    support_frames: int = 0
    support_occurrences: int = 0
    emission_source: str = "local"

    @property
    def n_free_params(self) -> int:
        return self.gmm.n_free_params + 2


@dataclass
class HSMMGMMUnit:
    """Trained per-phone/context acoustic unit with HSMM-only semantics."""

    states: List[HSMMGMMState]
    transitions: np.ndarray
    min_durations: Tuple[int, ...]
    max_durations: Tuple[Optional[int], ...]
    allow_skip: bool
    covariance_type: str
    training_diagnostics: HSMMTrainingDiagnostics

    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def feature_dim(self) -> int:
        return self.states[0].gmm.dim

    @property
    def n_free_params(self) -> int:
        transition_params = sum(
            max(int(np.count_nonzero(row)) - 1, 0)
            for row in self.transitions[:-1])
        return sum(state.n_free_params for state in self.states) + transition_params

    def emission_log_likelihood(self, observations: np.ndarray) -> np.ndarray:
        """Return existing diagonal-GMM emission scores with shape ``(T,S)``."""
        X = np.asarray(observations, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if X.ndim != 2 or X.shape[1] != self.feature_dim:
            raise ValueError(
                f"observations must have shape (T, {self.feature_dim}), got {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError("observations must contain only finite values")
        return np.column_stack([state.gmm.log_likelihood(X)
                                for state in self.states])

    def decoder(self) -> ExplicitDurationHSMM:
        """Build the phase-2 decoder for this unit's trained parameters."""
        return ExplicitDurationHSMM(
            [state.duration for state in self.states], self.transitions,
            min_durations=self.min_durations,
            max_durations=self.max_durations)

    def viterbi(self, observations: np.ndarray) -> HSMMDecodeResult:
        """Align one phone-bounded observation sequence with this HSMM unit."""
        return self.decoder().decode_observations(observations, self)


@dataclass
class _AlignmentBatch:
    paths: List[HSMMDecodeResult]
    scores: List[float]
    signatures: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...]
    frames_by_state: List[List[np.ndarray]]
    voiced_by_state: List[List[np.ndarray]]
    durations_by_state: List[List[int]]
    transition_counts: np.ndarray


class HSMMGMMTrainer:
    """Train one left-to-right HSMM-GMM unit with deterministic hard EM.

    ``duration_priors`` are explicit per-state fallback/shrinkage priors. They
    must be structurally chosen by the caller; this trainer does not pool state
    positions across phone classes or contexts. When a state has fewer than
    ``min_duration_samples`` aligned runs and no supplied prior (or prior from
    a previous alignment iteration) exists, training fails clearly.

    Short labeled sequences use the longest legal state path that fits their
    total length and configured duration bounds. If no complete START-to-END
    path fits, that example is rejected rather than skipped or given a
    nonterminal state prefix.
    """

    def __init__(self, n_states: int, *, n_components: int = 1,
                 covariance_type: str = "diag", allow_skip: bool = False,
                 transition_prior: float = 0.5,
                 duration_priors: Optional[
                     Sequence[DiscreteLogNormalDuration]] = None,
                 min_duration_samples: int = 2,
                 duration_prior_strength: float = 5.0,
                 min_durations: object = 1,
                 max_durations: object = None,
                 var_floor_ratio: float = DEFAULT_VAR_FLOOR,
                 gmm_iterations: int = 25, n_iterations: int = 5,
                 early_stopping: bool = True,
                 min_iterations: Optional[int] = None,
                 convergence_tol: float = 1e-4, seed: int = 0) -> None:
        self.n_states = self._positive_int(n_states, "n_states")
        self.n_components = self._positive_int(n_components, "n_components")
        if covariance_type not in COVARIANCE_TYPES:
            raise ValueError(f"covariance_type must be one of {COVARIANCE_TYPES}")
        if not isinstance(allow_skip, (bool, np.bool_)):
            raise ValueError("allow_skip must be boolean")
        if not np.isfinite(transition_prior) or transition_prior < 0.0:
            raise ValueError("transition_prior must be finite and non-negative")
        self.transition_prior = float(transition_prior)
        if isinstance(min_duration_samples, (bool, np.bool_)) \
                or int(min_duration_samples) != min_duration_samples \
                or min_duration_samples < 1:
            raise ValueError("min_duration_samples must be an integer >= 1")
        if not np.isfinite(duration_prior_strength) or duration_prior_strength < 0.0:
            raise ValueError("duration_prior_strength must be finite and non-negative")
        if not np.isfinite(var_floor_ratio) or var_floor_ratio < 0.0:
            raise ValueError("var_floor_ratio must be finite and non-negative")
        self.var_floor_ratio = float(var_floor_ratio)
        self.covariance_type = covariance_type
        self.allow_skip = bool(allow_skip)
        self.min_duration_samples = int(min_duration_samples)
        self.duration_prior_strength = float(duration_prior_strength)
        self.gmm_iterations = self._positive_int(gmm_iterations, "gmm_iterations")
        self.n_iterations = self._positive_int(n_iterations, "n_iterations")
        self.min_iterations = (min(2, self.n_iterations) if min_iterations is None
                               else self._positive_int(min_iterations,
                                                       "min_iterations"))
        if self.min_iterations > self.n_iterations:
            raise ValueError("min_iterations must be <= n_iterations")
        if not isinstance(early_stopping, (bool, np.bool_)):
            raise ValueError("early_stopping must be boolean")
        if not np.isfinite(convergence_tol) or convergence_tol < 0.0:
            raise ValueError("convergence_tol must be finite and non-negative")
        self.early_stopping = bool(early_stopping)
        self.convergence_tol = float(convergence_tol)
        self.seed = int(seed)
        self.min_durations = self._bounds(min_durations, "min_durations", 1)
        self.max_durations = self._bounds(max_durations, "max_durations", None)
        for index, (lower, upper) in enumerate(zip(self.min_durations,
                                                   self.max_durations)):
            if upper is not None and upper < lower:
                raise ValueError(f"max_durations[{index}] is below its minimum")
        if duration_priors is not None:
            if len(duration_priors) != self.n_states:
                raise ValueError("duration_priors must have one entry per state")
            if not all(isinstance(item, DiscreteLogNormalDuration)
                       for item in duration_priors):
                raise TypeError("duration_priors must be Phase-1 duration distributions")
            self.duration_priors = tuple(duration_priors)
        else:
            self.duration_priors = (None,) * self.n_states
        self.allowed_transitions = self._build_topology()

    @staticmethod
    def _positive_int(value: object, name: str) -> int:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a positive integer")
        try:
            integer = int(value)
            valid = np.isfinite(value) and integer == value and integer >= 1
        except (TypeError, ValueError, OverflowError):
            valid, integer = False, 0
        if not valid:
            raise ValueError(f"{name} must be a positive integer")
        return integer

    def _bounds(self, values: object, name: str,
                default: Optional[int]) -> Tuple[Optional[int], ...]:
        if values is None:
            return tuple(default for _ in range(self.n_states))
        if isinstance(values, (int, float, np.integer, np.floating)) \
                and not isinstance(values, (bool, np.bool_)):
            items = [values] * self.n_states
        else:
            try:
                items = list(values)  # type: ignore[arg-type]
            except TypeError as exc:
                raise ValueError(f"{name} must be a scalar or per-state sequence") from exc
        if len(items) != self.n_states:
            raise ValueError(f"{name} must have {self.n_states} entries")
        result = []
        for index, item in enumerate(items):
            if item is None and default is None:
                result.append(None)
                continue
            if isinstance(item, (bool, np.bool_)):
                raise ValueError(f"{name}[{index}] must be a positive integer")
            try:
                integer = int(item)
                valid = np.isfinite(item) and integer == item and integer >= 1
            except (TypeError, ValueError, OverflowError):
                valid, integer = False, 0
            if not valid:
                raise ValueError(f"{name}[{index}] must be a positive integer")
            result.append(integer)
        return tuple(result)

    def _build_topology(self) -> np.ndarray:
        n = self.n_states
        end = n + 1
        allowed = np.zeros((n + 2, n + 2), dtype=bool)
        allowed[0, 1] = True
        for state in range(n - 1):
            allowed[state + 1, state + 2] = True
            if self.allow_skip and state < n - 2:
                allowed[state + 1, state + 3] = True
        allowed[n, end] = True
        return allowed

    def _initial_path(self, n_frames: int) -> Tuple[List[int], List[int]]:
        """Find a deterministic legal initialization satisfying duration bounds."""
        n = self.n_states
        min_sum = sum(self.min_durations)
        max_sum = sum(n_frames if value is None else min(n_frames, value)
                      for value in self.max_durations)
        if (min_sum <= n_frames <= max_sum
                and self._has_full_chain()):
            states = list(range(n))
            return states, self._allocate_initial_durations(n_frames, states)

        @lru_cache(maxsize=None)
        def suffix(state: int, remaining: int):
            lower = self.min_durations[state]
            configured_upper = self.max_durations[state]
            upper = min(remaining, configured_upper
                        if configured_upper is not None else remaining)
            if remaining < lower or upper < lower:
                return None
            candidates = []
            # Completing from this state is legal only if its duration consumes
            # every remaining frame.
            if self.allowed_transitions[state + 1, n + 1] and lower <= remaining <= upper:
                candidates.append(((state,), (remaining,)))
            for next_state in range(state + 1, n):
                if not self.allowed_transitions[state + 1, next_state + 1]:
                    continue
                for duration in range(lower, upper + 1):
                    rest = suffix(next_state, remaining - duration)
                    if rest is not None:
                        candidates.append(((state,) + rest[0],
                                           (duration,) + rest[1]))
            if not candidates:
                return None
            # Prefer the most populated legal path, then lower state IDs and
            # lower initial durations for deterministic tie resolution.
            return min(candidates, key=lambda item: (-len(item[0]),
                                                      item[0], item[1]))

        first = suffix(0, n_frames)
        if first is None:
            raise ValueError(
                f"training sequence with {n_frames} frames has no complete "
                "START-to-END path under configured duration bounds")
        return list(first[0]), list(first[1])

    def _has_full_chain(self) -> bool:
        return all(self.allowed_transitions[state + 1, state + 2]
                   for state in range(self.n_states - 1))

    def _allocate_initial_durations(self, total: int,
                                    states: Sequence[int]) -> List[int]:
        counts = [self.min_durations[state] for state in states]
        remaining = total - sum(counts)
        while remaining > 0:
            active = [position for position, state in enumerate(states)
                      if self.max_durations[state] is None
                      or counts[position] < self.max_durations[state]]
            if not active:
                raise ValueError("initial state path exceeds maximum duration support")
            share = max(1, remaining // len(active))
            for position in active:
                state = states[position]
                cap = (remaining if self.max_durations[state] is None
                       else self.max_durations[state] - counts[position])
                increment = min(share, cap, remaining)
                counts[position] += increment
                remaining -= increment
                if remaining == 0:
                    break
        return counts

    def _validate_data(self, sequences: Sequence[np.ndarray],
                       voiced: Optional[Sequence[np.ndarray]]
                       ) -> Tuple[List[np.ndarray], Optional[List[np.ndarray]], int]:
        if not sequences:
            raise ValueError("HSMM training requires at least one sequence")
        validated = []
        dim = None
        for index, sequence in enumerate(sequences):
            X = np.asarray(sequence, dtype=np.float64)
            if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
                raise ValueError(
                    f"training sequence {index} must have non-empty shape (T,D)")
            if not np.isfinite(X).all():
                raise ValueError(f"training sequence {index} contains non-finite features")
            if dim is None:
                dim = X.shape[1]
            if X.shape[1] != dim:
                raise ValueError("all HSMM training sequences must share feature dimension")
            validated.append(X)
        voiced_arrays = None
        if voiced is not None:
            if len(voiced) != len(validated):
                raise ValueError("voiced must contain one sequence per feature sequence")
            voiced_arrays = []
            for index, (flags, X) in enumerate(zip(voiced, validated)):
                value = np.asarray(flags, dtype=bool).reshape(-1)
                if len(value) != len(X):
                    raise ValueError(f"voiced sequence {index} has incorrect frame count")
                voiced_arrays.append(value)
        return validated, voiced_arrays, int(dim)

    def _initial_alignments(self, sequences: Sequence[np.ndarray],
                             voiced: Optional[Sequence[np.ndarray]]) -> _AlignmentBatch:
        frames_by_state: List[List[np.ndarray]] = [[] for _ in range(self.n_states)]
        voiced_by_state: List[List[np.ndarray]] = [[] for _ in range(self.n_states)]
        durations_by_state: List[List[int]] = [[] for _ in range(self.n_states)]
        counts = np.zeros_like(self.allowed_transitions, dtype=np.int64)
        paths: List[HSMMDecodeResult] = []
        signatures = []
        for index, X in enumerate(sequences):
            state_ids, frame_counts = self._initial_path(len(X))
            states = np.repeat(np.asarray(state_ids, dtype=np.int64), frame_counts)
            boundaries = np.concatenate(([0], np.cumsum(frame_counts))).astype(np.int64)
            result = HSMMDecodeResult(
                state_path=states,
                segment_states=np.asarray(state_ids, dtype=np.int64),
                segment_durations=np.asarray(frame_counts, dtype=np.int64),
                boundaries=boundaries, score=0.0)
            paths.append(result)
            signatures.append((tuple(state_ids), tuple(frame_counts)))
            counts[0, state_ids[0] + 1] += 1
            for position, (state, duration) in enumerate(zip(state_ids, frame_counts)):
                lo, hi = int(boundaries[position]), int(boundaries[position + 1])
                frames_by_state[state].append(X[lo:hi])
                durations_by_state[state].append(int(duration))
                if voiced is not None:
                    voiced_by_state[state].append(voiced[index][lo:hi])
                if position:
                    counts[state_ids[position - 1] + 1, state + 1] += 1
            counts[state_ids[-1] + 1, self.n_states + 1] += 1
        return _AlignmentBatch(paths, [0.0] * len(paths), tuple(signatures),
                               frames_by_state, voiced_by_state,
                               durations_by_state, counts)

    def _align(self, unit: HSMMGMMUnit, sequences: Sequence[np.ndarray],
               voiced: Optional[Sequence[np.ndarray]]) -> _AlignmentBatch:
        frames_by_state: List[List[np.ndarray]] = [[] for _ in range(self.n_states)]
        voiced_by_state: List[List[np.ndarray]] = [[] for _ in range(self.n_states)]
        durations_by_state: List[List[int]] = [[] for _ in range(self.n_states)]
        counts = np.zeros_like(self.allowed_transitions, dtype=np.int64)
        paths: List[HSMMDecodeResult] = []
        scores = []
        signatures = []
        decoder = unit.decoder()
        for index, X in enumerate(sequences):
            try:
                result = decoder.decode_observations(X, unit)
            except ImpossiblePathError as exc:
                raise ValueError(
                    f"training sequence {index} cannot be aligned by the current "
                    f"HSMM parameters: {exc}") from exc
            paths.append(result)
            scores.append(float(result.score))
            signature = (tuple(int(v) for v in result.segment_states),
                         tuple(int(v) for v in result.segment_durations))
            signatures.append(signature)
            first = int(result.segment_states[0])
            counts[0, first + 1] += 1
            for position, (state_value, duration_value) in enumerate(
                    zip(result.segment_states, result.segment_durations)):
                state = int(state_value)
                duration = int(duration_value)
                lo, hi = int(result.boundaries[position]), int(result.boundaries[position + 1])
                frames_by_state[state].append(X[lo:hi])
                durations_by_state[state].append(duration)
                if voiced is not None:
                    voiced_by_state[state].append(voiced[index][lo:hi])
                if position:
                    previous = int(result.segment_states[position - 1])
                    counts[previous + 1, state + 1] += 1
            last = int(result.segment_states[-1])
            counts[last + 1, self.n_states + 1] += 1
        return _AlignmentBatch(paths, scores, tuple(signatures), frames_by_state,
                               voiced_by_state, durations_by_state, counts)

    def _estimate_transitions(self, counts: np.ndarray) -> np.ndarray:
        transitions = np.zeros_like(self.allowed_transitions, dtype=np.float64)
        for row in range(self.n_states + 1):
            destinations = np.flatnonzero(self.allowed_transitions[row])
            if len(destinations) == 0:
                continue
            if len(destinations) == 1:
                transitions[row, destinations[0]] = 1.0
                continue
            row_counts = counts[row, destinations].astype(np.float64)
            smoothed = row_counts + self.transition_prior
            total = float(smoothed.sum())
            if total <= 0.0:
                raise ValueError(
                    f"transition row {row} has no observations and no smoothing prior")
            transitions[row, destinations] = smoothed / total
        return transitions

    def _fit_duration(self, state: int, samples: Sequence[int],
                      fallback: Optional[DiscreteLogNormalDuration]
                      ) -> DurationFit:
        prior = self.duration_priors[state] or fallback
        return fit_state_duration(
            samples, prior=prior, min_samples=self.min_duration_samples,
            prior_strength=(self.duration_prior_strength
                            if self.duration_priors[state] is not None else 0.0))

    def _make_initial_unit(self, sequences: Sequence[np.ndarray],
                           voiced: Optional[Sequence[np.ndarray]], dim: int,
                           batch: _AlignmentBatch) -> HSMMGMMUnit:
        pooled = np.concatenate(sequences, axis=0)
        pooled_voiced = (np.concatenate(voiced) if voiced is not None else None)
        states = []
        for state in range(self.n_states):
            chunks = batch.frames_by_state[state]
            source = "local"
            if chunks:
                frames = np.concatenate(chunks, axis=0)
            else:
                frames = pooled
                source = "pooled_bootstrap"
            gmm = DiagGMM.fit(
                frames, n_components=self.n_components,
                covariance_type=self.covariance_type,
                var_floor_ratio=self.var_floor_ratio,
                n_iterations=self.gmm_iterations,
                seed=self.seed + state)
            duration = self._fit_duration(
                state, batch.durations_by_state[state], fallback=None)
            state_voiced = (float(np.mean(np.concatenate(batch.voiced_by_state[state])))
                            if batch.voiced_by_state[state] else
                            (float(np.mean(pooled_voiced))
                             if pooled_voiced is not None else None))
            states.append(HSMMGMMState(
                gmm=gmm, duration=duration, voiced_prob=state_voiced,
                support_frames=int(sum(len(chunk) for chunk in chunks)),
                support_occurrences=len(batch.durations_by_state[state]),
                emission_source=source))
        transitions = self._estimate_transitions(batch.transition_counts)
        notes = []
        for index, state in enumerate(states):
            if state.emission_source != "local":
                notes.append(f"state {index} GMM initialized from pooled frames")
            if state.duration.source == "prior":
                notes.append(f"state {index} duration initialized from explicit prior")
        return HSMMGMMUnit(
            states=states, transitions=transitions,
            min_durations=tuple(int(v) for v in self.min_durations),
            max_durations=self.max_durations, allow_skip=self.allow_skip,
            covariance_type=self.covariance_type,
            training_diagnostics=HSMMTrainingDiagnostics(notes=notes))

    def _maximization(self, unit: HSMMGMMUnit, sequences: Sequence[np.ndarray],
                      voiced: Optional[Sequence[np.ndarray]],
                      batch: _AlignmentBatch, iteration: int) -> HSMMGMMUnit:
        pooled = np.concatenate(sequences, axis=0)
        pooled_voiced = (np.concatenate(voiced) if voiced is not None else None)
        states = []
        for state in range(self.n_states):
            chunks = batch.frames_by_state[state]
            duration_samples = batch.durations_by_state[state]
            if chunks:
                frames = np.concatenate(chunks, axis=0)
                gmm = DiagGMM.fit(
                    frames, n_components=self.n_components,
                    covariance_type=self.covariance_type,
                    var_floor_ratio=self.var_floor_ratio,
                    n_iterations=self.gmm_iterations,
                    seed=self.seed + 10_000 * (iteration + 1) + state)
                emission_source = "local"
            else:
                frames = np.zeros((0, unit.feature_dim), dtype=np.float64)
                gmm = unit.states[state].gmm
                emission_source = "carried"
            fallback = (self.duration_priors[state]
                        if self.duration_priors[state] is not None
                        else unit.states[state].duration.distribution)
            duration = self._fit_duration(state, duration_samples, fallback)
            if batch.voiced_by_state[state]:
                state_voiced = float(np.mean(
                    np.concatenate(batch.voiced_by_state[state])))
            elif unit.states[state].voiced_prob is not None:
                state_voiced = unit.states[state].voiced_prob
            elif pooled_voiced is not None:
                state_voiced = float(np.mean(pooled_voiced))
            else:
                state_voiced = None
            states.append(HSMMGMMState(
                gmm=gmm, duration=duration, voiced_prob=state_voiced,
                support_frames=len(frames),
                support_occurrences=len(duration_samples),
                emission_source=emission_source))
        transitions = self._estimate_transitions(batch.transition_counts)
        return HSMMGMMUnit(
            states=states, transitions=transitions,
            min_durations=unit.min_durations,
            max_durations=unit.max_durations,
            allow_skip=unit.allow_skip,
            covariance_type=unit.covariance_type,
            training_diagnostics=unit.training_diagnostics)

    @staticmethod
    def _parameters_stable(before: HSMMGMMUnit, after: HSMMGMMUnit,
                           tolerance: float) -> bool:
        if before.n_states != after.n_states:
            return False
        arrays_before = [before.transitions]
        arrays_after = [after.transitions]
        for left, right in zip(before.states, after.states):
            arrays_before.extend((left.gmm.weights, left.gmm.means,
                                  left.gmm.variances,
                                  np.asarray([left.duration.distribution.mu,
                                              left.duration.distribution.sigma])))
            arrays_after.extend((right.gmm.weights, right.gmm.means,
                                 right.gmm.variances,
                                 np.asarray([right.duration.distribution.mu,
                                             right.duration.distribution.sigma])))
        for left, right in zip(arrays_before, arrays_after):
            if left.shape != right.shape or not np.isfinite(left).all() \
                    or not np.isfinite(right).all():
                return False
            scale = np.maximum(1.0, np.abs(left))
            if np.any(np.abs(right - left) > tolerance * scale):
                return False
        return True

    def fit(self, sequences: Sequence[np.ndarray], *,
            voiced: Optional[Sequence[np.ndarray]] = None) -> HSMMGMMUnit:
        """Fit one phone/context unit from its labeled occurrence sequences."""
        sequences, voiced_arrays, dim = self._validate_data(sequences, voiced)
        initial = self._initial_alignments(sequences, voiced_arrays)
        unit = self._make_initial_unit(sequences, voiced_arrays, dim, initial)
        previous_signatures = None

        for iteration in range(self.n_iterations):
            aligned = self._align(unit, sequences, voiced_arrays)
            unit.training_diagnostics.best_path_score_history.append(
                float(sum(aligned.scores)))
            updated = self._maximization(unit, sequences, voiced_arrays,
                                         aligned, iteration)
            assignments_stable = (previous_signatures is not None
                                  and aligned.signatures == previous_signatures)
            parameters_stable = self._parameters_stable(
                unit, updated, self.convergence_tol)
            updated.training_diagnostics.iterations_performed = iteration + 1
            updated.training_diagnostics.assignments_stable = assignments_stable
            updated.training_diagnostics.parameters_stable = parameters_stable
            updated.training_diagnostics.state_frame_counts = [
                int(sum(len(chunk) for chunk in chunks))
                for chunks in aligned.frames_by_state]
            updated.training_diagnostics.state_occurrence_counts = [
                len(items) for items in aligned.durations_by_state]
            updated.training_diagnostics.duration_sources = [
                state.duration.source for state in updated.states]
            updated.training_diagnostics.emission_sources = [
                state.emission_source for state in updated.states]
            updated.training_diagnostics.transition_counts = \
                aligned.transition_counts.copy()
            unit = updated
            previous_signatures = aligned.signatures
            if (self.early_stopping and assignments_stable and parameters_stable
                    and iteration + 1 >= self.min_iterations):
                unit.training_diagnostics.converged = True
                break

        final = self._align(unit, sequences, voiced_arrays)
        final_score = float(sum(final.scores))
        unit.training_diagnostics.best_path_score_history.append(final_score)
        unit.training_diagnostics.final_best_path_score = final_score
        unit.training_diagnostics.state_frame_counts = [
            int(sum(len(chunk) for chunk in chunks))
            for chunks in final.frames_by_state]
        unit.training_diagnostics.state_occurrence_counts = [
            len(items) for items in final.durations_by_state]
        unit.training_diagnostics.duration_sources = [
            state.duration.source for state in unit.states]
        unit.training_diagnostics.emission_sources = [
            state.emission_source for state in unit.states]
        unit.training_diagnostics.transition_counts = final.transition_counts.copy()
        return unit
