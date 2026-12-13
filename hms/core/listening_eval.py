"""Reproducible diagnostics helpers for matched HMS v1/v2 evaluation.

This module only observes model/synthesis outputs; it does not mutate either
model or its render. Listening-level normalization is returned as new arrays,
while original rendered audio can be stored losslessly in NumPy files.
"""
from __future__ import annotations

import html
import importlib
import math
import tempfile
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from hms.core import labels as labels_module
from hms.core.features import add_dynamic_features
from hms.core.generation import unstack_streams
from hms.core.trainer import Corpus, Trainer, TrainingConfig


def match_pair_loudness(audio_a, audio_b, *, target_peak: float = 0.98):
    """Return RMS-matched listening copies and gain metadata.

    The target is the quieter pair RMS, further reduced if needed to keep both
    copies below ``target_peak``. This only attenuates, never boosts, and never
    mutates the original arrays. Store original synthesizer outputs separately.
    """
    if not np.isfinite(target_peak) or not 0.0 < target_peak <= 1.0:
        raise ValueError("target_peak must be finite and in (0, 1]")
    originals = [np.asarray(audio_a, dtype=np.float64),
                 np.asarray(audio_b, dtype=np.float64)]
    if any(x.ndim != 1 or not np.isfinite(x).all() for x in originals):
        raise ValueError("paired audio must be finite mono vectors")
    rms = [float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
           for x in originals]
    peaks = [float(np.max(np.abs(x))) if len(x) else 0.0 for x in originals]
    active_rms = [value for value in rms if value > 0.0]
    target = min(active_rms) if active_rms else 0.0
    for level, peak in zip(rms, peaks):
        if level > 0 and peak > 0:
            target = min(target, target_peak * level / peak)
    gains = [target / level if level > 0 else 1.0 for level in rms]
    copies = [x.copy() * gain for x, gain in zip(originals, gains)]
    metadata = {
        "method": "pairwise RMS match; attenuate-only; peak ceiling",
        "target_peak": float(target_peak),
        "target_rms": float(target),
        "input_rms": rms,
        "input_peak": peaks,
        "gain": [float(value) for value in gains],
        "output_rms": [float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
                        for x in copies],
        "output_peak": [float(np.max(np.abs(x))) if len(x) else 0.0
                        for x in copies],
    }
    return copies[0], copies[1], metadata


def randomized_ab_key(case_ids: Sequence[str], *, seed: int
                      ) -> Dict[str, Dict[str, str]]:
    """Create reproducible random pair IDs and independently randomized A/B."""
    rng = np.random.default_rng(seed)
    result: Dict[str, Dict[str, str]] = {}
    used = set()
    for case in sorted(case_ids):
        while True:
            token = "pair-" + "".join(
                rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789"), size=8))
            if token not in used:
                used.add(token)
                break
        assignment = rng.permutation(["hmm_v1", "hsmm_gmm_v2"])
        result[token] = {"case_id": case, "A": str(assignment[0]),
                         "B": str(assignment[1])}
    return result


def capture_mlpg_trajectories(synthesizer, score, *, default_note: float = 60.0,
                              f0=None):
    """Render and capture pre/post-MLPG trajectories without changing results."""
    architecture = getattr(synthesizer.model, "architecture", "hmm_v1")
    module_name = ("hms.core.hsmm_synthesizer" if architecture == "hsmm_gmm_v2"
                   else "hms.core.synthesizer")
    module = importlib.import_module(module_name)
    original_mlpg = module.mlpg
    captured = {}

    def wrapped_mlpg(means, variances, stream_sizes, **kwargs):
        output = original_mlpg(means, variances, stream_sizes, **kwargs)
        captured["means"] = np.asarray(means).copy()
        captured["variances"] = np.asarray(variances).copy()
        captured["output"] = np.asarray(output).copy()
        return output

    module.mlpg = wrapped_mlpg
    try:
        result = synthesizer.synthesize(score, default_note=default_note, f0=f0)
    finally:
        module.mlpg = original_mlpg
    if not captured:
        raise RuntimeError("synthesis did not invoke MLPG")
    static_dim = synthesizer.model.spec.static_dim
    pre = unstack_streams(captured["means"], len(result.params), static_dim)
    pre_static = pre[:, :static_dim].copy()
    post_static = captured["output"]
    if post_static.shape != pre_static.shape:
        raise ValueError("captured MLPG trajectory shape does not match static means")
    delta = post_static - pre_static
    summary = {
        "frames": int(len(result.params)),
        "static_feature_dim": int(static_dim),
        "pre_mlpg_mean_rms": float(np.sqrt(np.mean(pre_static ** 2))),
        "post_mlpg_rms": float(np.sqrt(np.mean(post_static ** 2))),
        "mean_absolute_mlpg_change": float(np.mean(np.abs(delta))),
        "rms_mlpg_change": float(np.sqrt(np.mean(delta ** 2))),
        "per_feature_mean_absolute_change": np.mean(np.abs(delta), axis=0).tolist(),
        "nonfinite_pre": int((~np.isfinite(pre_static)).sum()),
        "nonfinite_post": int((~np.isfinite(post_static)).sum()),
    }
    trajectories = {
        "pre_mlpg_static_mean": pre_static,
        "pre_mlpg_static_variance": unstack_streams(
            captured["variances"], len(result.params), static_dim)[:, :static_dim].copy(),
        "post_mlpg_static": post_static.copy(),
    }
    return result, summary, trajectories


def _duration_pmf(model, phone: str, state_index: int, max_duration: int,
                  min_support: int):
    architecture = getattr(model, "architecture", "hmm_v1")
    unit = (model.units.get(phone) if architecture == "hsmm_gmm_v2"
            else model.get_or_backoff(phone))
    if unit is None or state_index >= unit.n_states:
        return None, {"source": "missing", "support_count": 0,
                      "poorly_estimated": True}
    if architecture == "hsmm_gmm_v2":
        state = unit.states[state_index]
        duration = state.duration
        pmf = np.asarray(duration.distribution.pmf(
            np.arange(1, max_duration + 1, dtype=np.int64)), dtype=np.float64)
        support = int(duration.count)
        source = duration.source
        mean = float(np.sum(np.arange(1, max_duration + 1) * pmf))
        metadata = {"source": source, "support_count": support,
                    "effective_local_weight": float(duration.effective_local_weight),
                    "emission_source": state.emission_source,
                    "emission_support_frames": int(state.support_frames),
                    "emission_support_occurrences": int(state.support_occurrences),
                    "predicted_mean_frames_truncated": mean,
                    "pmf_mass_shown": float(pmf.sum()),
                    "poorly_estimated": (source != "local" or support < min_support
                                         or state.emission_source != "local")}
    else:
        state = unit.states[state_index]
        if state is None:
            return None, {"source": "untrained", "support_count": 0,
                          "poorly_estimated": True}
        p_self = float(np.clip(unit.self_loops[state_index], 0.0, 1.0))
        d = np.arange(1, max_duration + 1, dtype=np.float64)
        pmf = (1.0 - p_self) * np.power(p_self, d - 1.0)
        support = int(state.duration.count)
        mean = 1.0 / max(1.0 - p_self, 1e-12)
        metadata = {"source": "geometric_self_loop", "support_count": support,
                    "self_loop_probability": p_self,
                    "legacy_log_duration_mean": float(state.duration.mean),
                    "legacy_log_duration_variance": float(state.duration.variance),
                    "predicted_mean_frames": float(mean),
                    "pmf_mass_shown": float(pmf.sum()),
                    "poorly_estimated": support < min_support}
    return pmf, metadata


def _phone_duration_pmf(stats, max_duration: int, *, deterministic_fallback=False):
    """Discrete frame PMF induced by the phone model's log-normal predictor."""
    pmf = np.zeros(max_duration, dtype=np.float64)
    if deterministic_fallback:
        frame = max(1, int(round(float(stats.frames))))
        if frame <= max_duration:
            pmf[frame - 1] = 1.0
        return pmf
    sigma = math.sqrt(max(float(stats.variance), 0.0))
    if sigma <= 0.0:
        frame = max(1, int(round(math.exp(float(stats.mean)))))
        if frame <= max_duration:
            pmf[frame - 1] = 1.0
        return pmf
    root = sigma * math.sqrt(2.0)
    def cdf(value):
        if value <= 0:
            return 0.0
        z = (math.log(value) - float(stats.mean)) / root
        return 0.5 * (1.0 + math.erf(z))
    previous = 0.0
    for frame in range(1, max_duration + 1):
        upper = cdf(frame + 0.5)
        pmf[frame - 1] = max(0.0, upper - previous)
        previous = upper
    return pmf


def model_duration_diagnostics(model, observed_state_runs: Mapping[str, Mapping[int, Sequence[int]]],
                               observed_phone_lengths: Mapping[str, Sequence[int]],
                               *, max_duration: int = 200,
                               min_support: int = 5) -> dict:
    """Compare aligned state-run/phone lengths with model duration estimates.

    State durations come from acoustic alignments of the supplied corpus;
    they are not independent state annotations or ground truth. The ``source``
    and support columns make sparse/prior-backed estimates visible.
    """
    if max_duration < 1 or min_support < 1:
        raise ValueError("max_duration and min_support must be positive")
    architecture = getattr(model, "architecture", "hmm_v1")
    phones = sorted(set(observed_state_runs) | set(observed_phone_lengths))
    state_rows, phone_rows = [], []
    sparse_count = 0
    for phone in phones:
        state_runs = observed_state_runs.get(phone, {})
        unit = (model.units.get(phone) if architecture == "hsmm_gmm_v2"
                else model.get_or_backoff(phone))
        if unit is None:
            continue
        n_states = unit.n_states
        for state_index in range(n_states):
            durations = [int(value) for value in state_runs.get(state_index, [])]
            observed = np.asarray(durations, dtype=np.int64)
            pmf, metadata = _duration_pmf(model, phone, state_index,
                                           max_duration, min_support)
            if pmf is None:
                continue
            histogram = {str(d): int(np.count_nonzero(observed == d))
                         for d in np.unique(observed)}
            row = {"phone": phone, "state": int(state_index),
                   "observed_count": int(len(observed)),
                   "observed_mean_frames": float(observed.mean()) if len(observed) else None,
                   "observed_median_frames": float(np.median(observed)) if len(observed) else None,
                   "observed_min_frames": int(observed.min()) if len(observed) else None,
                   "observed_max_frames": int(observed.max()) if len(observed) else None,
                   "observed_histogram": histogram,
                   "predicted_pmf_frames_1_to_max": pmf.tolist(),
                   **metadata}
            predicted_mean = row.get("predicted_mean_frames_truncated",
                                     row.get("predicted_mean_frames"))
            row["observed_minus_predicted_mean_frames"] = (
                float(observed.mean() - predicted_mean)
                if len(observed) and predicted_mean is not None else None)
            row["poorly_estimated"] = bool(
                row.get("poorly_estimated", False) or len(observed) < min_support)
            if row["poorly_estimated"]:
                sparse_count += 1
            state_rows.append(row)
        lengths = np.asarray(observed_phone_lengths.get(phone, []), dtype=np.int64)
        stats = model.duration_model.stats.get(phone)
        if stats is not None and stats.count:
            predicted_median = float(np.exp(stats.mean))
            predicted_arithmetic_mean = float(np.exp(stats.mean + 0.5 * stats.variance))
            predicted_count = int(stats.count)
            predicted_variance = float(stats.variance)
            phone_pmf = _phone_duration_pmf(stats, max_duration)
            phone_source = "fitted_log_duration"
        else:
            fallback = getattr(model.duration_model, "_fallback", None)
            predicted_median = float(fallback.frames) if fallback is not None else None
            predicted_arithmetic_mean = predicted_median
            predicted_count = 0
            predicted_variance = None
            phone_pmf = (_phone_duration_pmf(fallback, max_duration,
                                             deterministic_fallback=True)
                         if fallback is not None else np.zeros(max_duration))
            phone_source = "deterministic_fallback"
        observed_histogram = {str(d): int(np.count_nonzero(lengths == d))
                              for d in np.unique(lengths)}
        phone_rows.append({
            "phone": phone, "observed_count": int(len(lengths)),
            "observed_durations_frames": lengths.tolist(),
            "observed_histogram": observed_histogram,
            "observed_mean_frames": float(lengths.mean()) if len(lengths) else None,
            "observed_median_frames": float(np.median(lengths)) if len(lengths) else None,
            "predicted_pmf_frames_1_to_max": phone_pmf.tolist(),
            "predicted_pmf_mass_shown": float(phone_pmf.sum()),
            "predicted_median_frames": predicted_median,
            "predicted_arithmetic_mean_frames": predicted_arithmetic_mean,
            "observed_minus_predicted_median_frames": (
                float(np.median(lengths) - predicted_median)
                if len(lengths) and predicted_median is not None else None),
            "predicted_log_variance": predicted_variance,
            "phone_model_training_count": predicted_count,
            "phone_duration_source": phone_source,
        })
    return {"architecture": architecture,
            "duration_alignment_source": "acoustic Viterbi alignment on supplied labeled corpus; not state ground truth",
            "pmf_max_duration_frames": int(max_duration),
            "min_support_threshold": int(min_support),
            "state_rows": state_rows,
            "phone_rows": phone_rows,
            "state_count": len(state_rows),
            "sparse_or_prior_backed_state_count": int(sparse_count),
            "summary": {
                "aligned_state_run_count": int(sum(r["observed_count"] for r in state_rows)),
                "aligned_phone_count": int(sum(r["observed_count"] for r in phone_rows)),
            }}


def write_duration_pmf_svg(diagnostics: Mapping[str, object], path,
                           *, max_duration: int = 60) -> Path:
    """Write a dependency-free SVG overlay of observed and predicted PMFs."""
    rows = list(diagnostics.get("state_rows", []))
    width, row_height = 960, 96
    height = max(140, 70 + len(rows) * row_height)
    left, right = 250, 925
    chart_w = right - left
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="20" y="28" font-size="20" font-family="sans-serif">Observed aligned state runs vs model duration PMF</text>',
             '<rect x="20" y="42" width="12" height="12" fill="#2878b5"/><text x="38" y="53" font-size="12">predicted PMF</text>',
             '<circle cx="150" cy="48" r="4" fill="#d55e00"/><text x="161" y="53" font-size="12">observed relative frequency</text>']
    for index, row in enumerate(rows):
        y0 = 68 + index * row_height
        pmf = np.asarray(row["predicted_pmf_frames_1_to_max"], dtype=np.float64)
        obs = row["observed_histogram"]
        observed_count = int(row["observed_count"])
        visible = min(max_duration, len(pmf))
        max_y = max(float(pmf[:visible].max()) if visible else 0.0,
                    max((int(v) / max(observed_count, 1)
                         for d, v in obs.items() if int(d) <= visible),
                        default=0.0), 1e-6)
        label = f"{row['phone']} / state {row['state']}"
        badge = "  SPARSE/PRIOR" if row.get("poorly_estimated") else ""
        parts.append(f'<text x="20" y="{y0 + 18}" font-size="13" font-family="sans-serif">{html.escape(label + badge)}</text>')
        parts.append(f'<text x="20" y="{y0 + 35}" font-size="10" fill="#555">n={observed_count}; fit n={row.get("support_count", 0)}; {html.escape(str(row.get("source", "")))}</text>')
        parts.append(f'<line x1="{left}" y1="{y0 + 70}" x2="{right}" y2="{y0 + 70}" stroke="#888"/>')
        if visible:
            bar_w = chart_w / visible
            for d in range(1, visible + 1):
                probability = float(pmf[d - 1])
                bar_h = 42.0 * probability / max_y
                x = left + (d - 1) * bar_w
                parts.append(f'<rect x="{x:.2f}" y="{y0 + 70 - bar_h:.2f}" width="{max(bar_w - 1, 1):.2f}" height="{bar_h:.2f}" fill="#2878b5" opacity="0.72"/>')
                count = int(obs.get(str(d), 0))
                if count and observed_count:
                    freq = count / observed_count
                    cy = y0 + 70 - 42.0 * freq / max_y
                    cx = x + bar_w / 2
                    parts.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="3" fill="#d55e00"/>')
            parts.append(f'<text x="{left}" y="{y0 + 86}" font-size="9" fill="#555">1</text><text x="{right - 20}" y="{y0 + 86}" font-size="9" fill="#555">{visible} frames</text>')
    parts.append('</svg>')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def _training_config_for_diagnostics(model, label_file, wav_dir,
                                    vocoder: Optional[str]):
    metadata = getattr(model, "metadata", {}) or {}
    raw = metadata.get("training_config", {}) or {}
    known = set(TrainingConfig.__dataclass_fields__)
    values = {key: value for key, value in raw.items()
              if key in known and key not in ("label_file", "wav_dir")}
    values.update(label_file=str(label_file), wav_dir=str(wav_dir))
    values["architecture"] = getattr(model, "architecture", "hmm_v1")
    values["fs"] = model.spec.fs
    values["frame_period"] = model.spec.frame_period
    values["fft_size"] = model.spec.fft_size
    values["n_mcep"] = model.spec.n_mcep
    values["n_band"] = model.spec.n_band
    values["use_delta"] = model.spec.use_delta
    values["use_delta2"] = model.spec.use_delta2
    values["f0_floor"] = model.spec.f0_floor
    values["f0_ceiling"] = model.spec.f0_ceil
    values["f0_estimation"] = model.spec.f0_estimation
    values["refine_f0"] = model.spec.refine_f0
    if vocoder:
        values["vocoder"] = vocoder
    return TrainingConfig.from_dict(values)


def collect_aligned_duration_observations(models: Sequence,
                                          label_file, wav_dir, *,
                                          vocoder: Optional[str] = None,
                                          time_unit: Optional[str] = None,
                                          max_duration: int = 200,
                                          min_support: int = 5,
                                          log=None) -> dict:
    """Align a labeled corpus with paired models and summarize state run lengths."""
    if len(models) != 2:
        raise ValueError("matched diagnostics require exactly v1 and v2 models")
    by_arch = {getattr(model, "architecture", "hmm_v1"): model for model in models}
    if set(by_arch) != {"hmm_v1", "hsmm_gmm_v2"}:
        raise ValueError("duration diagnostics require one v1 and one v2 model")
    v1, v2 = by_arch["hmm_v1"], by_arch["hsmm_gmm_v2"]
    if v1.spec.to_dict() != v2.spec.to_dict():
        raise ValueError("v1 and v2 feature specifications must match")
    base_config = _training_config_for_diagnostics(v1, label_file, wav_dir, vocoder)
    if time_unit is not None:
        base_config.time_unit = time_unit
    trainer = Trainer(base_config, v1.phoneme_set, log=log)
    trainer.spec = v1.spec
    score = labels_module.load(label_file, time_unit=base_config.time_unit,
                               frame_period=v1.spec.frame_period)
    corpus = Corpus(score, Path(wav_dir), base_config.audio_extensions)
    runs = {"hmm_v1": {}, "hsmm_gmm_v2": {}}
    phone_lengths = {"hmm_v1": {}, "hsmm_gmm_v2": {}}
    phone_edges = {"hmm_v1": {}, "hsmm_gmm_v2": {}}
    aligned_segments = {"hmm_v1": 0, "hsmm_gmm_v2": 0}
    unsupported = {"hmm_v1": 0, "hsmm_gmm_v2": 0}
    errors = {"hmm_v1": [], "hsmm_gmm_v2": []}

    with tempfile.TemporaryDirectory(prefix="hms-duration-diagnostics-") as tmp:
        utterances, eval_offset, eval_scale, total_frames, _ = \
            trainer._prepare_training_cache(corpus, Path(tmp))
        for utterance in utterances:
            if not utterance.n_frames:
                continue
            matrix = np.load(utterance.features_path, mmap_mode="r")
            raw_static = matrix[:, :v1.spec.static_dim] / eval_scale + eval_offset
            del matrix
            for architecture, model in by_arch.items():
                normalized = (raw_static - model.offset) * model.scale
                features = add_dynamic_features(
                    normalized, model.spec.use_delta, model.spec.use_delta2,
                    window=model.spec.delta_window)
                for phone, lo, hi in utterance.phoneme_spans:
                    if hi <= lo:
                        continue
                    canonical = model.phoneme_set.canonical(phone)
                    phone_lengths[architecture].setdefault(canonical, []).append(int(hi - lo))
                    if architecture == "hsmm_gmm_v2":
                        unit = model.resolve_unit(canonical)
                    else:
                        unit = model.get_or_backoff(canonical)
                    if unit is None:
                        unsupported[architecture] += 1
                        continue
                    try:
                        if architecture == "hsmm_gmm_v2":
                            decoded = unit.viterbi(features[lo:hi])
                            path = decoded.state_path
                        else:
                            path, _score = unit.viterbi(features[lo:hi])
                    except (ValueError, FloatingPointError) as exc:
                        errors[architecture].append(
                            {"utterance": utterance.name, "phone": canonical,
                             "error": str(exc)})
                        continue
                    boundaries = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1,
                                       len(path)]
                    phone_runs = runs[architecture].setdefault(canonical, {})
                    run_states = []
                    for start, stop in zip(boundaries[:-1], boundaries[1:]):
                        state_id = int(path[start])
                        phone_runs.setdefault(state_id, []).append(int(stop - start))
                        run_states.append(state_id)
                    edge_counts = phone_edges[architecture].setdefault(
                        canonical, {"segments": 0, "edges": {}, "skips": 0})
                    edge_counts["segments"] += 1
                    for a, b in zip(run_states[:-1], run_states[1:]):
                        key = f"{a}->{b}"
                        edge_counts["edges"][key] = edge_counts["edges"].get(key, 0) + 1
                        if b > a + 1:
                            edge_counts["skips"] += 1
                    aligned_segments[architecture] += 1
                del features

    duration_outputs = {}
    for architecture, model in by_arch.items():
        duration_outputs[architecture] = model_duration_diagnostics(
            model, runs[architecture], phone_lengths[architecture],
            max_duration=max_duration, min_support=min_support)
        duration_outputs[architecture]["transition_diagnostics"] = phone_edges[architecture]
        duration_outputs[architecture]["aligned_segments"] = aligned_segments[architecture]
        duration_outputs[architecture]["unsupported_segments"] = unsupported[architecture]
        duration_outputs[architecture]["alignment_errors"] = errors[architecture]
    return {"corpus": {"utterances": len(score), "frames": int(total_frames),
                        "seconds": float(total_frames * v1.spec.frame_period / 1000.0),
                        "labels": str(label_file), "wav_dir": str(wav_dir),
                        "interpretation": "In-sample acoustic alignments; state runs are model-derived, not state-annotated ground truth."},
            "models": duration_outputs}
