#!/usr/bin/env python3
"""Deterministic synthetic benchmark for HMS v2 HSMM-GMM hard-EM training.

Example::

    python tools/bench_hsmm_training.py --sequences 40 --states 5 --dim 12

Reports training wall time, peak traced allocation, hard-path score, and a
parameter digest. This measures the standalone per-unit trainer, not corpus
analysis, acoustic model evaluation, or audio synthesis.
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

from hms.core.hsmm_training import HSMMGMMTrainer


def make_sequences(seed: int, count: int, n_states: int, dim: int,
                   min_frames: int, max_frames: int):
    rng = np.random.default_rng(seed)
    centers = np.linspace(-2.0, 2.0, n_states)[:, None]
    centers = centers * np.linspace(0.7, 1.3, dim)[None, :]
    sequences = []
    for _ in range(count):
        chunks = []
        for state in range(n_states):
            length = int(rng.integers(min_frames, max_frames + 1))
            chunks.append(rng.normal(centers[state], 0.45, size=(length, dim)))
        sequences.append(np.concatenate(chunks, axis=0))
    return sequences


def unit_digest(unit) -> str:
    value = hashlib.sha256()
    value.update(unit.transitions.tobytes())
    for state in unit.states:
        value.update(state.gmm.weights.tobytes())
        value.update(state.gmm.means.tobytes())
        value.update(state.gmm.variances.tobytes())
        value.update(np.asarray([
            state.duration.distribution.mu,
            state.duration.distribution.sigma], dtype=np.float64).tobytes())
    return value.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", type=int, default=40)
    parser.add_argument("--states", type=int, default=5)
    parser.add_argument("--dim", type=int, default=12)
    parser.add_argument("--min-frames-per-state", type=int, default=3)
    parser.add_argument("--max-frames-per-state", type=int, default=8)
    parser.add_argument("--components", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    if min(args.sequences, args.states, args.dim, args.min_frames_per_state,
           args.max_frames_per_state, args.components, args.iterations,
           args.repeats) < 1 or args.warmup < 0:
        parser.error("count/dimension/duration/iteration arguments must be positive")
    if args.min_frames_per_state > args.max_frames_per_state:
        parser.error("min-frames-per-state must be <= max-frames-per-state")

    sequences = make_sequences(args.seed, args.sequences, args.states, args.dim,
                               args.min_frames_per_state,
                               args.max_frames_per_state)

    def run_once():
        trainer = HSMMGMMTrainer(
            args.states, n_components=args.components,
            n_iterations=args.iterations, seed=args.seed,
            early_stopping=False)
        return trainer.fit(sequences)

    for _ in range(args.warmup):
        run_once()
    timings = []
    unit = None
    for _ in range(args.repeats):
        start = time.perf_counter()
        unit = run_once()
        timings.append(time.perf_counter() - start)

    tracemalloc.start()
    memory_unit = run_once()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_frames = int(sum(len(sequence) for sequence in sequences))
    print(json.dumps({
        "sequences": args.sequences,
        "frames": total_frames,
        "states": args.states,
        "feature_dim": args.dim,
        "components": args.components,
        "iterations": args.iterations,
        "seconds_median": statistics.median(timings),
        "seconds_min": min(timings),
        "seconds_max": max(timings),
        "peak_traced_bytes_one_fit": int(peak),
        "final_best_path_score": memory_unit.training_diagnostics.final_best_path_score,
        "parameter_sha256": unit_digest(unit),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seed": args.seed,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
