#!/usr/bin/env python3
"""Reproducible CPU/time/memory benchmark for HMS v2 segmental Viterbi.

Example::

    python tools/bench_hsmm_viterbi.py --calls 40 --frames 100 --states 5

The benchmark uses deterministic synthetic state emission scores and the
Phase-1 discretized-lognormal duration PMFs. It reports median/range wall time,
traced Python/NumPy allocation peak for one pass, and a path/score digest.
It is a microbenchmark, not an audio-quality or end-to-end training result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
import tracemalloc

import numpy as np

from hms.core.hsmm import ExplicitDurationHSMM
from hms.core.hsmm_duration import DiscreteLogNormalDuration


def make_decoder(n_states: int, max_duration: int,
                 allow_skip: bool) -> ExplicitDurationHSMM:
    transitions = np.zeros((n_states + 2, n_states + 2), dtype=np.float64)
    transitions[0, 1] = 1.0
    for state in range(n_states - 1):
        if allow_skip and state < n_states - 2:
            transitions[state + 1, state + 2] = 0.8
            transitions[state + 1, state + 3] = 0.2
        else:
            transitions[state + 1, state + 2] = 1.0
    transitions[n_states, n_states + 1] = 1.0
    distributions = [
        DiscreteLogNormalDuration(np.log(4.0 + state), 0.55)
        for state in range(n_states)
    ]
    return ExplicitDurationHSMM(
        distributions, transitions, max_durations=max_duration)


def digest(results) -> str:
    value = hashlib.sha256()
    for result in results:
        value.update(result.state_path.tobytes())
        value.update(result.segment_durations.tobytes())
        value.update(np.float64(result.score).tobytes())
    return value.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=40)
    parser.add_argument("--frames", type=int, default=100,
                        help="base sequence length; calls vary by +/- 20%%")
    parser.add_argument("--states", type=int, default=5)
    parser.add_argument("--max-duration", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--allow-skip", action="store_true")
    args = parser.parse_args(argv)
    if min(args.calls, args.frames, args.states, args.max_duration,
           args.repeats) < 1 or args.warmup < 0:
        parser.error("calls, frames, states, max-duration and repeats must be positive; "
                     "warmup must be non-negative")

    rng = np.random.default_rng(args.seed)
    decoder = make_decoder(args.states, args.max_duration, args.allow_skip)
    lengths = np.maximum(1, args.frames + rng.integers(
        -max(1, args.frames // 5), max(2, args.frames // 5 + 1), args.calls))
    emissions = [rng.normal(size=(int(length), args.states))
                 for length in lengths]

    def run_once():
        return [decoder.viterbi(matrix) for matrix in emissions]

    for _ in range(args.warmup):
        run_once()
    elapsed = []
    results = None
    for _ in range(args.repeats):
        start = time.perf_counter()
        results = run_once()
        elapsed.append(time.perf_counter() - start)

    tracemalloc.start()
    run_once()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_frames = int(sum(lengths))
    print(json.dumps({
        "calls": args.calls,
        "frames": total_frames,
        "states": args.states,
        "max_duration": args.max_duration,
        "allow_skip": args.allow_skip,
        "seconds_median": statistics.median(elapsed),
        "seconds_min": min(elapsed),
        "seconds_max": max(elapsed),
        "peak_traced_bytes_one_pass": int(peak),
        "output_sha256": digest(results),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seed": args.seed,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
