"""Reproducible fixed-iteration versus adaptive HMM training benchmark.

Run from the repository root with::

    HMS_NO_AUTO_BUILD=1 python hms/benchmarks/adaptive_convergence.py

This microbenchmark uses deterministic synthetic labelled occurrences. Peak
memory is Python-traced allocation (tracemalloc), not process RSS, so native
allocator overhead may be under-reported.
"""

from __future__ import annotations

import json
import time
import tracemalloc

import numpy as np

from hms.core.hmm import LeftToRightHMM


def make_data(seed: int = 2026, sequences: int = 24):
    rng = np.random.default_rng(seed)
    result = []
    for index in range(sequences):
        lengths = (26 + index % 5, 42 + index % 7, 24 + index % 3)
        pieces = [rng.normal(center, 0.55, size=(length, 8))
                  for center, length in zip((-2.0, 0.5, 3.0), lengths)]
        result.append(np.concatenate(pieces, axis=0))
    return result


def run(sequences, early_stopping):
    model = LeftToRightHMM(3, covariance_type="diag")
    tracemalloc.start()
    started = time.perf_counter()
    model.train(sequences, n_components=2, covariance_type="diag",
                n_iterations=8, seed=123, method="viterbi",
                early_stopping=early_stopping, min_iterations=2,
                convergence_tol=1e-4)
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    likelihood = float(sum(model.log_likelihood(sequence)
                           for sequence in sequences))
    return model, {
        "wall_seconds": elapsed,
        "iterations": model.training_diagnostics["iterations_performed"],
        "max_iterations": model.training_diagnostics["max_iterations"],
        "converged": model.training_diagnostics["converged"],
        "final_log_likelihood": likelihood,
        "peak_traced_memory_bytes": peak,
    }


def main():
    data = make_data()
    fixed, fixed_stats = run(data, False)
    adaptive, adaptive_stats = run(data, True)
    differences = [np.max(np.abs(a - b))
                   for a, b in zip(fixed.to_arrays().values(),
                                  adaptive.to_arrays().values())]
    output = {
        "dataset": {"seed": 2026, "sequences": len(data),
                    "frames": sum(map(len, data)), "feature_dim": data[0].shape[1]},
        "configuration": {"seed": 123, "n_states": 3,
                          "n_components": 2, "n_iterations": 8},
        "fixed_iteration": fixed_stats,
        "adaptive": adaptive_stats,
        "comparison": {
            "wall_time_ratio_fixed_over_adaptive": (
                fixed_stats["wall_seconds"] / adaptive_stats["wall_seconds"]),
            "max_absolute_parameter_difference": float(max(differences)),
            "absolute_final_log_likelihood_difference": abs(
                fixed_stats["final_log_likelihood"]
                - adaptive_stats["final_log_likelihood"]),
            "peak_traced_memory_difference_bytes": (
                adaptive_stats["peak_traced_memory_bytes"]
                - fixed_stats["peak_traced_memory_bytes"]),
        },
        "notes": "One local run; timings are environment-dependent. Peak memory "
                 "uses tracemalloc and may omit native NumPy allocator memory.",
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
