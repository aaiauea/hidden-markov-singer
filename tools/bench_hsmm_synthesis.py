#!/usr/bin/env python3
"""Matched v1/v2 training and synthesis comparison on the demo corpus.

This is an objective smoke/throughput comparison, not a perceptual-quality
claim. Both models use the same generated WAVs, labels, FeatureSpec, score,
seed, and builtin vocoder. V2's frame allocation is score-conditioned.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from hms.core import labels as labels_module
from hms.core.synthesizer import SynthesisConfig, synthesizer_for_model
from hms.core.trainer import Trainer, TrainingConfig
from hms.core.phonemes import PhonemeSet
from hms.data.demo_singer import SingerConfig, make_dataset


def objective_summary(result, spec):
    voiced = np.isfinite(result.f0_semitones)
    expected = 12.0 * np.log2(
        labels_module.midi_to_hz(result.notes) / spec.f0_ref_hz)
    f0_error = (np.abs(result.f0_semitones[voiced] - expected[voiced])
                if voiced.any() else np.zeros(0))
    return {
        "synthesis_frames": int(len(result.params)),
        "audio_samples": int(len(result.audio)),
        "audio_seconds": float(len(result.audio) / spec.fs),
        "voiced_frame_fraction": float(voiced.mean()) if len(voiced) else 0.0,
        "score_f0_mae_semitones": (float(f0_error.mean())
                                    if len(f0_error) else None),
        "audio_rms": float(np.sqrt(np.mean(np.asarray(result.audio) ** 2))),
        "audio_peak": float(np.max(np.abs(result.audio))),
        "nonfinite_audio_samples": int((~np.isfinite(result.audio)).sum()),
        "nonfinite_sp_ap_values": int(
            (~np.isfinite(result.params.sp)).sum()
            + (~np.isfinite(result.params.ap)).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--out", type=Path, default=None,
                        help="optional JSON report path")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")

    with tempfile.TemporaryDirectory(prefix="hms-v2-synth-bench-") as tmp:
        dataset = make_dataset(
            Path(tmp) / "corpus", fs=22050,
            singer=SingerConfig(fs=22050, seed=3),
            label_jitter_ms=8.0, seed=3)
        phonemes = PhonemeSet.default()
        common = dict(label_file=dataset["labels"], wav_dir=dataset["wav_dir"],
                      fs=22050, fft_size=1024, n_mcep=8, n_band=3,
                      use_delta=True, n_iterations=1, min_iterations=1,
                      min_phoneme_frames=4, seed=args.seed)
        models, train_seconds = {}, {}
        for architecture in ("hmm_v1", "hsmm_gmm_v2"):
            config = TrainingConfig(**common, architecture=architecture)
            start = time.perf_counter()
            models[architecture] = Trainer(config, phonemes).train()
            train_seconds[architecture] = time.perf_counter() - start

        score = labels_module.load(dataset["score"], time_unit="seconds",
                                   frame_period=models["hmm_v1"].spec.frame_period)
        synth_report = {}
        results = {}
        for architecture, model in models.items():
            config = SynthesisConfig(vocoder="builtin", duration_mode="score",
                                     f0_source="score", vibrato=False,
                                     seed=args.seed)
            synthesizer = synthesizer_for_model(model, config)
            timings = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                result = synthesizer.synthesize(score)
                timings.append(time.perf_counter() - start)
            results[architecture] = result
            synth_report[architecture] = {
                **objective_summary(result, model.spec),
                "synthesis_runtime_seconds": timings,
                "synthesis_runtime_median_seconds": statistics.median(timings),
                "training_runtime_seconds": train_seconds[architecture],
            }
        first, second = results["hmm_v1"], results["hsmm_gmm_v2"]
        v1_mcep = first.params.sp
        v2_mcep = second.params.sp
        # Same frame grid/feature geometry by construction; this descriptor
        # quantifies acoustic parameter differences, not quality.
        log_sp1 = 10.0 * np.log10(np.maximum(v1_mcep, 1e-12))
        log_sp2 = 10.0 * np.log10(np.maximum(v2_mcep, 1e-12))
        report = {
            "runtime_environment": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "platform": platform.platform(),
                "cpu": platform.processor() or platform.machine(),
            },
            "corpus": {"utterances": len(score),
                       "training_material": "same generated WAV and label files",
                       "features": models["hmm_v1"].spec.to_dict(),
                       "vocoder": "builtin", "seed": args.seed,
                       "repeats": args.repeats},
            "models": synth_report,
            "paired_parameter_difference": {
                "same_synthesis_frame_count": len(first.params) == len(second.params),
                "mean_absolute_log_spectral_power_difference_db": float(
                    np.mean(np.abs(log_sp1 - log_sp2))),
            },
            "interpretation": "Objective smoke and runtime comparison only; "
                             "not a perceptual-quality evaluation.",
        }
        rendered = json.dumps(report, indent=2, sort_keys=True)
        if args.out:
            args.out.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)


if __name__ == "__main__":
    main()
