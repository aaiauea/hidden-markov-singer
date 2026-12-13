"""Score-conditioned state-duration allocation for HMS v2 synthesis.

Unlike acoustic Viterbi alignment, this routine has no observations or GMM
emissions. The score (or the phone-total model in ``duration_mode=model``)
fixes a phone's total frame budget. We then find the legal state path and
integer state durations maximizing the HSMM transition/duration probability
conditional on that fixed total.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from hms.core.hsmm_training import HSMMGMMUnit


@dataclass(frozen=True)
class StateDurationAllocation:
    state_path: np.ndarray
    segment_states: np.ndarray
    segment_durations: np.ndarray
    boundaries: np.ndarray
    log_joint_duration_score: float


def allocate_state_durations(unit: HSMMGMMUnit, total_frames: int
                             ) -> StateDurationAllocation:
    """Allocate exactly ``total_frames`` with legal HSMM edges and durations.

    Dynamic programming maximizes the product of state-duration PMFs and
    START/state/END transition probabilities over all complete legal paths
    whose durations sum to the requested phone total. It neither reads acoustic
    observations nor invokes the observed-sequence HSMM Viterbi decoder.
    Duration bounds filter candidates without renormalizing PMFs. The fixed
    total is conditioned on, so a separate phone-total duration factor is not
    multiplied into this allocation objective.
    """
    if isinstance(total_frames, (bool, np.bool_)):
        raise ValueError("total_frames must be a positive integer")
    try:
        T = int(total_frames)
        valid = np.isfinite(total_frames) and T == total_frames and T > 0
    except (TypeError, ValueError, OverflowError):
        valid, T = False, 0
    if not valid:
        raise ValueError("total_frames must be a positive integer")

    S = unit.n_states
    transitions = np.asarray(unit.transitions, dtype=np.float64)
    end_index = S + 1
    if transitions.shape != (S + 2, S + 2):
        raise ValueError("unit transition matrix has an incompatible shape")
    with np.errstate(divide="ignore"):
        log_trans = np.log(transitions)
    duration_tables = []
    for state, state_model in enumerate(unit.states):
        limit = T if unit.max_durations[state] is None else min(
            T, int(unit.max_durations[state]))
        duration_tables.append(state_model.duration.distribution.log_table(limit))

    # best[t,j] is the best duration/transition score of a legal prefix that
    # ends in state j exactly at frame t. Backpointers retain the prior state
    # and the current state's duration for deterministic traceback.
    best = np.full((T + 1, S), -np.inf, dtype=np.float64)
    back_source = np.full((T + 1, S), -2, dtype=np.int32)
    back_duration = np.zeros((T + 1, S), dtype=np.int32)
    # The topology is a DAG, so calculate each destination state's entire
    # frame frontier after its predecessor frontiers are complete. For each
    # candidate duration, NumPy evaluates all possible start/end boundaries at
    # once; this avoids a nested Python loop over every frame/state pair.
    for j in range(S):
        lower = int(unit.min_durations[j])
        upper = min(T, T if unit.max_durations[j] is None
                    else int(unit.max_durations[j]))
        if upper < lower:
            continue
        sources = ([-1] if transitions[0, j + 1] > 0.0 else []) + [
            i for i in range(j) if transitions[i + 1, j + 1] > 0.0]
        for source in sources:
            edge_log = log_trans[0, j + 1] if source < 0 else \
                log_trans[source + 1, j + 1]
            for duration in range(lower, upper + 1):
                duration_log = float(duration_tables[j][duration - 1])
                if source < 0:
                    candidate = edge_log + duration_log
                    if candidate > best[duration, j]:
                        best[duration, j] = candidate
                        back_source[duration, j] = -1
                        back_duration[duration, j] = duration
                    continue
                starts = np.arange(0, T - duration + 1, dtype=np.int64)
                ends = starts + duration
                candidates = best[starts, source] + edge_log + duration_log
                improve = candidates > best[ends, j]
                if improve.any():
                    best[ends[improve], j] = candidates[improve]
                    back_source[ends[improve], j] = source
                    back_duration[ends[improve], j] = duration

    terminal = best[T] + log_trans[1:S + 1, end_index]
    if not np.isfinite(terminal).any():
        raise ValueError(
            f"phone total of {T} frame(s) has no complete legal HSMM "
            "state-duration allocation")
    state = int(np.argmax(terminal))
    score = float(terminal[state])
    t = T
    reversed_segments = []
    while t > 0:
        duration = int(back_duration[t, state])
        source = int(back_source[t, state])
        if duration < 1 or source == -2:
            raise RuntimeError("invalid HSMM duration-allocation backpointer")
        reversed_segments.append((state, duration))
        t -= duration
        if source < 0:
            if t != 0:
                raise RuntimeError("HSMM allocation terminated before frame zero")
            break
        state = source
    segments = list(reversed(reversed_segments))
    segment_states = np.asarray([s for s, _ in segments], dtype=np.int64)
    segment_durations = np.asarray([d for _, d in segments], dtype=np.int64)
    state_path = np.repeat(segment_states, segment_durations)
    boundaries = np.concatenate(([0], np.cumsum(segment_durations))).astype(np.int64)
    if len(state_path) != T or boundaries[-1] != T:
        raise RuntimeError("HSMM duration allocation did not cover the phone exactly")
    return StateDurationAllocation(state_path, segment_states,
                                   segment_durations, boundaries, score)
