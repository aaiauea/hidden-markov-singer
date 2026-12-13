#!/usr/bin/env python3
"""Build a reproducible paired HMS v1/v2 listening and diagnostics bundle.

The default corpus is HMS's deterministic generated demo singer. Both
architectures are trained from the same WAVs/labels/features and rendered
against the same targeted score cases. Original audio arrays are preserved
verbatim as .npy; RMS-matched listening WAVs are separate copies. The randomized
A/B answer key is written outside the blind-listening folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from hms.core import labels as labels_module
from hms.core.listening_eval import (capture_mlpg_trajectories,
                                     collect_aligned_duration_observations,
                                     match_pair_loudness,
                                     randomized_ab_key,
                                     write_duration_pmf_svg)
from hms.core.labels import Score, Segment, Utterance
from hms.core.phonemes import PhonemeSet
from hms.core.synthesizer import SynthesisConfig, synthesizer_for_model
from hms.core.trainer import Trainer, TrainingConfig
from hms.data import wavio
from hms.data.demo_singer import SingerConfig, make_dataset


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _target_cases(score: Score) -> dict:
    cases = {}
    if "vowel_scale_a" in [u.name for u in score]:
        cases["sustained_vowels_note_changes"] = {
            "description": "Repeated sustained /a/ vowels with score note changes",
            "score": Score([score["vowel_scale_a"]]),
        }
    if "syllables_ma" in [u.name for u in score]:
        cases["consonant_vowel_transitions"] = {
            "description": "Repeated short /m/-to-/a/ consonant-vowel transitions",
            "score": Score([score["syllables_ma"]]),
        }
    cases["short_consonant"] = {
        "description": "30 ms /m/ onset followed by a sustained /a/",
        "score": Score([Utterance("case_short_m", [
            Segment("m", 0.0, 0.030, 60.0, "case_short_m"),
            Segment("a", 0.030, 0.280, 60.0, "case_short_m"),
        ])]),
    }
    cases["multi_phone_same_note"] = {
        "description": "Silence, /m/, and /a/ share one note across phone boundaries",
        "score": Score([Utterance("case_multi_phone", [
            Segment("sil", 0.0, 0.080, None, "case_multi_phone"),
            Segment("m", 0.080, 0.160, 60.0, "case_multi_phone"),
            Segment("a", 0.160, 0.460, 60.0, "case_multi_phone"),
        ])]),
    }
    cases["note_boundary_pitch_change"] = {
        "description": "Adjacent /a/ segments cross a 60-to-67 MIDI note boundary",
        "score": Score([Utterance("case_note_change", [
            Segment("a", 0.0, 0.250, 60.0, "case_note_change"),
            Segment("a", 0.250, 0.500, 67.0, "case_note_change"),
        ])]),
    }
    return cases


def _expected_frames(score_case, frame_period):
    return sum(max(1, int(round((u.end - u.start) * 1000.0 / frame_period)))
               for u in score_case)


def _case_summary(result, spec, expected_frames):
    audio = np.asarray(result.audio)
    params = result.params
    voiced = np.isfinite(result.f0_semitones)
    target = 12.0 * np.log2(labels_module.midi_to_hz(result.notes)
                            / spec.f0_ref_hz)
    f0_error = (np.abs(result.f0_semitones[voiced] - target[voiced])
                if voiced.any() else np.zeros(0))
    phones = np.asarray(result.phones, dtype=object)
    phone_switches = int(np.count_nonzero(phones[1:] != phones[:-1]))
    state_switches = int(np.count_nonzero(result.state_ids[1:] != result.state_ids[:-1]))
    return {
        "synthesis_frames": int(len(params)),
        "expected_score_frames": int(expected_frames),
        "score_timing_error_frames": int(len(params) - expected_frames),
        "phone_transition_count": phone_switches,
        "state_transition_count": state_switches,
        "voiced_frame_fraction": float(voiced.mean()) if len(voiced) else 0.0,
        "score_f0_mae_semitones": (float(f0_error.mean()) if len(f0_error) else None),
        "audio_samples": int(len(audio)),
        "audio_duration_seconds": float(len(audio) / spec.fs),
        "audio_rms": float(np.sqrt(np.mean(audio * audio))) if len(audio) else 0.0,
        "audio_peak": float(np.max(np.abs(audio))) if len(audio) else 0.0,
        "invalid_audio_samples": int((~np.isfinite(audio)).sum()),
        "invalid_sp_values": int((~np.isfinite(params.sp)).sum()),
        "invalid_ap_values": int((~np.isfinite(params.ap)).sum()),
        "invalid_f0_values": int((~np.isfinite(params.f0)).sum()),
        "failure": None,
    }


def _write_listening_instructions(folder: Path, pair_count: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "README.md").write_text(
        "# Blind A/B listening set\n\n"
        f"This folder contains {pair_count} randomized pairs. Listen to both "
        "`A.wav` and `B.wav` within each `pair-*` folder, preferably with "
        "headphones and at a comfortable level. Each pair was RMS-matched with "
        "the same attenuate-only/peak-ceiling rule; original model outputs are "
        "stored separately and are not modified.\n\n"
        "The pair IDs and A/B assignments are randomized with the recorded "
        "blind seed. Do not infer architecture from filenames. Record a "
        "preference only if you have one; `no_preference` is valid. The "
        "answer key is outside this folder. Human observations are not "
        "pre-populated and no winner is declared automatically.\n",
        encoding="utf-8")


def _write_human_template(path: Path, key: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pair_id", "preference_A_B_or_none",
                         "temporal_behavior", "phonetic_transition",
                         "acoustic_consistency", "artifact_notes",
                         "listening_conditions"])
        for pair_id in sorted(key):
            writer.writerow([pair_id, "", "", "", "", "", ""])


def _report_text(report: dict) -> str:
    models = report["objective"]["models"]
    failures = report["objective"]["synthesis_failures"]
    duration = report["duration_diagnostics"]["models"]
    lines = [
        "# HMS v1/v2 Listening Evaluation and Diagnostics",
        "",
        "## Objective measurements",
        "",
        f"Matched corpus: {report['corpus']['utterances']} utterances, "
        f"{report['corpus']['seconds']:.2f} s, seed "
        f"{report['corpus']['corpus_seed']}; same labels, acoustic features, "
        f"score cases, synthesis seed, and {report['corpus']['vocoder']} vocoder.",
        "",
        "| measurement | v1 HMM-GMM | v2 HSMM-GMM |",
        "|---|---:|---:|",
    ]
    for field, title, fmt in [
        ("successful_case_count", "successful targeted cases", "d"),
        ("synthesis_runtime_median_seconds", "median full-suite render time (s)", ".3f"),
        ("invalid_outputs", "invalid output values", "d"),
        ("aligned_state_run_count", "diagnostic aligned state runs", "d"),
        ("sparse_or_prior_backed_state_count", "sparse/prior-backed states", "d"),
    ]:
        v1 = (models["hmm_v1"].get(field) if field in models["hmm_v1"]
              else duration["hmm_v1"].get(field))
        v2 = (models["hsmm_gmm_v2"].get(field) if field in models["hsmm_gmm_v2"]
              else duration["hsmm_gmm_v2"].get(field))
        if v1 is not None and v2 is not None:
            lines.append(f"| {title} | {format(v1, fmt)} | {format(v2, fmt)} |")
    if failures:
        lines.extend(["", f"Synthesis failures: {len(failures)} (details in `report.json`)."])
    else:
        lines.extend(["", "Synthesis failures: 0; outputs were checked for finite audio, F0, SP, and AP values."])
    lines.extend([
        "",
        "Per-phone and per-state observed-alignment runs versus predicted "
        "duration distributions are in `diagnostics/durations.json`; the "
        "PMF SVGs mark sparse/prior-backed states. These aligned runs are "
        "model-derived diagnostics, not independent state ground truth.",
        "Pre-MLPG state-GMM means and post-MLPG trajectories are in "
        "`trajectories/` and summarized in `diagnostics/trajectories.json`.",
        "No automatic quality winner is calculated.",
        "",
        "## Human listening observations",
        "",
        "Not collected by this automated run. The randomized, level-matched "
        "blind set is in `blind_listening/`; record observations in "
        "`human_listening_template.csv`. The A/B key is stored separately as "
        "`private_answer_key.json`.",
        "",
        "## Known limitations",
        "",
        "- The evaluation corpus is a generated demo singer, not a representative human corpus.",
        "- State-run observations come from acoustic alignment and are not state-annotated truth.",
        "- Current HSMM training is Viterbi hard-EM; no marginal likelihood or soft-EM is measured.",
        "- V2 lacks context/backoff tiers, learned pitch deviations, GV/GM, and source-aware synthesis.",
        "- Listening assets are prepared, but no human preference or perceptual claim is implied.",
        "",
        "## Possible causes of artifacts",
        "",
        "Sparse/prior-backed state PMFs, constrained-MAP allocation under short "
        "phone budgets, hard-EM state boundaries, MLPG smoothing across phone "
        "transitions, and the shared low-dimensional feature/vocoder setup are "
        "plausible causes to inspect; this report does not attribute any "
        "perceptual artifact without listening evidence.",
        "",
        "## Recommended next experiments",
        "",
        "1. Collect blinded listener ratings on the supplied A/B pairs and report disagreement/no-preference rates.",
        "2. Repeat with held-out real recordings and state/phone boundary annotations.",
        "3. Increase corpus size for sparse-state phones and examine duration calibration by phone class.",
        "4. Compare temporal transitions on matched, manually reviewed consonant/vowel boundaries.",
        "5. Consider forward-backward only if hard-EM alignment diagnostics show a specific instability that soft posteriors could address.",
        "",
    ])
    return "\n".join(lines)


def run_evaluation(out_dir: Path, *, seed: int = 31, blind_seed: int = 971,
                   repeats: int = 3, fs: int = 22050, vocoder: str = "builtin",
                   n_mcep: int = 8, n_band: int = 3,
                   min_support: int = 5) -> dict:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"output directory {out_dir} is not empty; use a new path")
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_root = out_dir / "corpus_source"
    dataset = make_dataset(
        corpus_root, fs=fs, singer=SingerConfig(fs=fs, seed=3),
        label_jitter_ms=8.0, seed=3)
    phonemes = PhonemeSet.default()
    train_config = {
        "label_file": str(dataset["labels"]), "wav_dir": str(dataset["wav_dir"]),
        "fs": fs, "fft_size": 1024 if fs == 22050 else None,
        "n_mcep": n_mcep, "n_band": n_band, "use_delta": True,
        "n_iterations": 1, "min_iterations": 1,
        "min_phoneme_frames": 4, "seed": seed, "vocoder": vocoder,
    }
    models, training_time = {}, {}
    for architecture in ("hmm_v1", "hsmm_gmm_v2"):
        config = TrainingConfig(**train_config, architecture=architecture)
        start = time.perf_counter()
        model = Trainer(config, phonemes).train()
        training_time[architecture] = time.perf_counter() - start
        models[architecture] = model
        model.save(out_dir / "models" / architecture)

    score = labels_module.load(dataset["score"], time_unit="seconds",
                               frame_period=models["hmm_v1"].spec.frame_period)
    cases = _target_cases(score)
    if not cases:
        raise RuntimeError("demo score did not provide any targeted cases")

    cases_root = out_dir / "raw_outputs"
    trajectory_root = out_dir / "trajectories"
    synth_rows = {"hmm_v1": {}, "hsmm_gmm_v2": {}}
    outputs = {}
    case_failures = []
    for architecture, model in models.items():
        config = SynthesisConfig(vocoder=vocoder, duration_mode="score",
                                 f0_source="score", vibrato=False, seed=seed)
        synthesizer = synthesizer_for_model(model, config)
        for case_id, case_info in cases.items():
            try:
                expected = _expected_frames(case_info["score"], model.spec.frame_period)
                wall_times = []
                result = trajectory_summary = trajectories = None
                for _ in range(repeats):
                    started = time.perf_counter()
                    result, trajectory_summary, trajectories = \
                        capture_mlpg_trajectories(synthesizer, case_info["score"])
                    wall_times.append(time.perf_counter() - started)
                summary = _case_summary(result, model.spec, expected)
                summary["synthesis_runtime_seconds"] = wall_times
                summary["synthesis_runtime_median_seconds"] = statistics.median(wall_times)
                summary["mlpg_trajectory"] = trajectory_summary
                synth_rows[architecture][case_id] = summary
                raw_dir = cases_root / case_id / architecture
                raw_dir.mkdir(parents=True, exist_ok=True)
                np.save(raw_dir / "audio_original.npy", np.asarray(result.audio))
                np.savez_compressed(
                    raw_dir / "parameters_original.npz",
                    f0=result.params.f0, sp=result.params.sp, ap=result.params.ap,
                    notes=result.notes, phones=np.asarray(result.phones, dtype="U"),
                    states=result.state_ids, segment_ids=result.durations)
                traj_path = trajectory_root / architecture / f"{case_id}.npz"
                traj_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(traj_path, **trajectories)
                outputs[(case_id, architecture)] = result
            except Exception as exc:  # record path failure without hiding pair gap
                failure = {"case_id": case_id, "architecture": architecture,
                           "error_type": type(exc).__name__, "error": str(exc)}
                case_failures.append(failure)
                synth_rows[architecture][case_id] = {"failure": failure}

    successful_pairs = [
        case_id for case_id in cases
        if all((case_id, arch) in outputs
               and len(outputs[(case_id, arch)].audio) > 0
               and np.isfinite(outputs[(case_id, arch)].audio).all()
               for arch in ("hmm_v1", "hsmm_gmm_v2"))]
    key = randomized_ab_key(successful_pairs, seed=blind_seed)
    blind_dir = out_dir / "blind_listening"
    _write_listening_instructions(blind_dir, len(key))
    private_key = {}
    case_rows = []
    for pair_id, assignment in key.items():
        case_id = assignment["case_id"]
        v1_audio = outputs[(case_id, "hmm_v1")].audio
        v2_audio = outputs[(case_id, "hsmm_gmm_v2")].audio
        audio_by_arch = {"hmm_v1": v1_audio, "hsmm_gmm_v2": v2_audio}
        a_audio, b_audio, loudness = match_pair_loudness(
            audio_by_arch[assignment["A"]], audio_by_arch[assignment["B"]])
        pair_folder = blind_dir / pair_id
        wavio.write_wav(pair_folder / "A.wav", a_audio, fs, bit_depth=16)
        wavio.write_wav(pair_folder / "B.wav", b_audio, fs, bit_depth=16)
        private_key[pair_id] = {
            "case_id": case_id, "description": cases[case_id]["description"],
            "A_architecture": assignment["A"], "B_architecture": assignment["B"],
            "loudness_match": loudness,
        }
        case_rows.append({"pair_id": pair_id, "case_id": case_id,
                          "description": cases[case_id]["description"]})
    _write_json(out_dir / "private_answer_key.json", private_key)
    with (blind_dir / "case_descriptions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pair_id", "case_id", "description"])
        writer.writeheader()
        writer.writerows(case_rows)
    _write_human_template(out_dir / "human_listening_template.csv", key)

    aligned = collect_aligned_duration_observations(
        [models["hmm_v1"], models["hsmm_gmm_v2"]], dataset["labels"],
        dataset["wav_dir"], vocoder=vocoder, time_unit="seconds",
        min_support=min_support)
    duration_folder = out_dir / "diagnostics"
    duration_folder.mkdir(parents=True, exist_ok=True)
    _write_json(duration_folder / "durations.json", aligned)
    trajectory_summaries = {
        architecture: {case_id: row["mlpg_trajectory"]
                       for case_id, row in synth_rows[architecture].items()
                       if row.get("failure") is None and "mlpg_trajectory" in row}
        for architecture in synth_rows}
    _write_json(duration_folder / "trajectories.json", trajectory_summaries)
    for architecture, model in models.items():
        write_duration_pmf_svg(
            aligned["models"][architecture],
            duration_folder / f"duration_pmfs_{architecture}.svg")

    invalid_outputs = {}
    total_runtime = {}
    for architecture in models:
        rows = list(synth_rows[architecture].values())
        valid = [row for row in rows if row.get("failure") is None]
        invalid_outputs[architecture] = sum(
            int(row.get("invalid_audio_samples", 0)
                + row.get("invalid_sp_values", 0)
                + row.get("invalid_ap_values", 0)
                + row.get("invalid_f0_values", 0)
                + row.get("mlpg_trajectory", {}).get("nonfinite_pre", 0)
                + row.get("mlpg_trajectory", {}).get("nonfinite_post", 0))
            for row in valid)
        total_runtime_runs = [
            float(sum(row.get("synthesis_runtime_seconds", [])[repeat]
                      for row in valid
                      if len(row.get("synthesis_runtime_seconds", [])) > repeat))
            for repeat in range(repeats)]
        total_runtime[architecture] = statistics.median(total_runtime_runs) \
            if total_runtime_runs else 0.0
        synth_rows[architecture] = {
            "cases": synth_rows[architecture],
            "successful_case_count": len(valid),
            "synthesis_runtime_median_seconds": total_runtime[architecture],
            "training_runtime_seconds": training_time[architecture],
            "invalid_outputs": invalid_outputs[architecture],
            "aligned_state_run_count": aligned["models"][architecture]["summary"]["aligned_state_run_count"],
            "sparse_or_prior_backed_state_count": aligned["models"][architecture]["sparse_or_prior_backed_state_count"],
            "aligned_segments": aligned["models"][architecture]["aligned_segments"],
            "unsupported_segments": aligned["models"][architecture]["unsupported_segments"],
            "alignment_error_count": len(aligned["models"][architecture]["alignment_errors"]),
        }

    config_record = {
        "corpus_seed": 3, "singer_seed": 3, "label_jitter_ms": 8.0,
        "training_seed": seed, "blind_seed": blind_seed,
        "repeats_per_case": repeats, "sample_rate": fs, "vocoder": vocoder,
        "feature_config": models["hmm_v1"].spec.to_dict(),
        "training_config_common": train_config,
        "case_ids": list(cases),
        "target_cases": {case: data["description"] for case, data in cases.items()},
        "unsupported_feature_paths": {
            "hmm_v1": [],
            "hsmm_gmm_v2": ["learned acoustic/state-mean F0",
                             "GV/GM", "source-aware synthesis",
                             "context and pitch-conditioned acoustic tiers"],
        },
    }
    report = {
        "runtime_environment": {"python": sys.version.split()[0],
                                "numpy": np.__version__,
                                "platform": platform.platform(),
                                "cpu": platform.processor() or platform.machine()},
        "corpus": {"utterances": len(score), "seconds": dataset["seconds"],
                   "corpus_seed": 3, "training_material": "identical generated corpus for v1 and v2",
                   "vocoder": vocoder, "features": models["hmm_v1"].spec.to_dict()},
        "configuration": config_record,
        "objective": {"models": synth_rows,
                      "synthesis_failures": case_failures,
                      "blind_pair_omitted_cases": sorted(set(cases) - set(successful_pairs)),
                      "blind_pair_count": len(key),
                      "automatic_winner": None},
        "duration_diagnostics": aligned,
        "human_listening": {"status": "not_collected",
                             "template": "human_listening_template.csv",
                             "blind_set": "blind_listening/",
                             "winner": None},
    }
    _write_json(out_dir / "report.json", report)
    (out_dir / "REPORT.md").write_text(_report_text(report), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/hms-phase6"))
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--blind-seed", type=int, default=971)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--fs", type=int, default=22050)
    parser.add_argument("--vocoder", choices=["builtin", "native", "pyworld", "mlsa"],
                        default="builtin")
    parser.add_argument("--n-mcep", type=int, default=8)
    parser.add_argument("--n-band", type=int, default=3)
    parser.add_argument("--min-support", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    try:
        report = run_evaluation(
            args.out, seed=args.seed, blind_seed=args.blind_seed,
            repeats=args.repeats, fs=args.fs, vocoder=args.vocoder,
            n_mcep=args.n_mcep, n_band=args.n_band,
            min_support=args.min_support)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Report: {args.out / 'REPORT.md'}")
    print(f"Blind set: {args.out / 'blind_listening'} "
          f"({report['objective']['blind_pair_count']} pairs)")
    print(f"Objective JSON: {args.out / 'report.json'}")


if __name__ == "__main__":
    main()
