"""Evaluation of complete v2 HSMM models on labeled acoustic corpora.

The reported objective is the sum of phone-bounded HSMM Viterbi joint
best-path scores. It is deliberately not called likelihood: marginal
likelihood requires segmental forward inference, which is not implemented.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

from hms.core import labels as labels_module
from hms.core.hsmm_model import HMSHSMMModel
from hms.core.trainer import Corpus, Trainer, TrainingConfig
from hms.core.features import add_dynamic_features


def evaluate_hsmm_models(models: Sequence[HMSHSMMModel], label_file, wav_dir,
                         *, time_unit=None, vocoder=None, log=None):
    if not models:
        raise ValueError("at least one v2 model is required")
    if any(model.architecture != models[0].architecture for model in models):
        raise ValueError("cannot compare different model architectures")
    base = models[0]
    for model in models[1:]:
        if model.spec.to_dict() != base.spec.to_dict():
            raise ValueError("feature spec mismatch between v2 models")
    metadata_config = (base.metadata.get("training_config") or {})
    config_values = {key: value for key, value in metadata_config.items()
                     if key in TrainingConfig.__dataclass_fields__}
    config_values.update(label_file=str(label_file), wav_dir=str(wav_dir),
                         architecture="hsmm_gmm_v2")
    if time_unit is not None:
        config_values["time_unit"] = time_unit
    if vocoder:
        config_values["vocoder"] = vocoder
    config = TrainingConfig.from_dict(config_values)
    trainer = Trainer(config, base.phoneme_set, log=log)
    score = labels_module.load(label_file, time_unit=config.time_unit,
                               frame_period=base.spec.frame_period)
    corpus = Corpus(score, Path(wav_dir), config.audio_extensions)
    with tempfile.TemporaryDirectory(prefix="hms-v2-eval-") as temp:
        utterances, eval_offset, eval_scale, total_frames, _ = \
            trainer._prepare_training_cache(corpus, Path(temp))
        reports = {}
        for model in models:
            best_score = 0.0
            covered = impossible = unknown = 0
            phone_scores = {}
            for utterance in utterances:
                if not utterance.n_frames:
                    continue
                matrix = np.load(utterance.features_path, mmap_mode="r")
                raw_static = matrix[:, :model.spec.static_dim] / eval_scale + eval_offset
                normalized = (raw_static - model.offset) * model.scale
                features = add_dynamic_features(
                    normalized, model.spec.use_delta, model.spec.use_delta2,
                    window=model.spec.delta_window)
                del matrix
                for phone, lo, hi in utterance.phoneme_spans:
                    if hi <= lo:
                        continue
                    canonical = model.phoneme_set.canonical(phone)
                    unit = model.resolve_unit(canonical)
                    if unit is None:
                        unknown += hi - lo
                        continue
                    try:
                        result = unit.viterbi(features[lo:hi])
                    except ValueError:
                        impossible += 1
                        continue
                    best_score += result.score
                    covered += hi - lo
                    phone_scores[canonical] = phone_scores.get(canonical, 0.0) + result.score
            reports[model.name] = {
                "frames": int(total_frames),
                "covered_frames": int(covered),
                "impossible_phone_segments": int(impossible),
                "unknown_phone_frames": int(unknown),
                "total_viterbi_best_path_score": float(best_score),
                "viterbi_best_path_score_per_covered_frame":
                    float(best_score / covered) if covered else None,
                "per_phone_viterbi_best_path_score": dict(sorted(phone_scores.items())),
                "score_semantics": "Viterbi joint best-path score; not marginal likelihood",
            }
        return {"corpus": {"utterances": len(score), "frames": int(total_frames),
                            "seconds": float(total_frames * base.spec.frame_period / 1000)},
                "models": reports,
                "warnings": ["HSMM scores are Viterbi best-path scores, not marginal likelihoods"]}
