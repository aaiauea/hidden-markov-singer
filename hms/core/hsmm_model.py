"""Versioned HMS v2 corpus acoustic model.

The v2 payload is deliberately distinct from v1 ``model.yaml``/``hmm.npz``.
It stores full explicit-duration HSMM-GMM units and a separate phone-total
model for ``duration_mode=model``; score-timed synthesis conditions the state
PMFs on the score's fixed phone total instead. No v1 model is wrapped or
converted.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import yaml

from hms.core.features import FeatureSpec
from hms.core.duration import DurationModel
from hms.core.hsmm_duration import DurationFit
from hms.core.hsmm_training import HSMMGMMState, HSMMGMMUnit
from hms.core.gmm import DiagGMM
from hms.core.phonemes import PhonemeSet
from hms.core.model import ModelStats

HSMM_FORMAT_VERSION = 2
SUPPORTED_HSMM_FORMAT_VERSIONS = (1, 2)


class HMSHSMMModel:
    """Complete corpus-trained explicit-duration acoustic model (architecture v2)."""

    architecture = "hsmm_gmm_v2"

    def __init__(self, name: str, spec: FeatureSpec, phoneme_set: PhonemeSet,
                 units: Dict[str, HSMMGMMUnit], offset: np.ndarray,
                 scale: np.ndarray, stats: ModelStats,
                 metadata: Optional[dict] = None,
                 duration_model: Optional[DurationModel] = None) -> None:
        self.name, self.spec, self.phoneme_set = name, spec, phoneme_set
        self.units = dict(units)
        if not self.units:
            raise ValueError("an HMS v2 model must contain at least one trained unit")
        for phone, unit in self.units.items():
            if self.phoneme_set.resolve(phone) is None:
                raise ValueError(f"v2 unit {phone!r} is absent from the phoneme inventory")
            if any(state.gmm.dim != spec.dim for state in unit.states):
                raise ValueError(f"v2 unit {phone!r} has an incompatible feature dimension")
            # Reuse decoder validation for transition normalization/topology,
            # duration support and legal boundary semantics at load time.
            unit.decoder()
        self.offset = np.asarray(offset, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        if self.offset.shape != (spec.static_dim,) or self.scale.shape != self.offset.shape:
            raise ValueError("normalization dimensions must match static feature dimension")
        if not np.isfinite(self.offset).all() or not np.isfinite(self.scale).all() or np.any(self.scale <= 0):
            raise ValueError("normalization must be finite with positive scales")
        self.stats = stats
        self.metadata = dict(metadata or {})
        self.duration_model = duration_model or DurationModel()

    @property
    def n_free_params(self) -> int:
        return sum(sum(state.n_free_params for state in unit.states)
                   + sum(max(int(np.count_nonzero(row)) - 1, 0)
                         for row in unit.transitions[:-1])
                   for unit in self.units.values())

    def parameter_report(self):
        return [f"  architecture      : {self.architecture}",
                f"  phonemes modelled : {len(self.units)}",
                f"  feature dim       : {self.spec.dim}",
                f"  explicit HSMM params: {self.n_free_params:,}",
                f"  frames of training: {self.stats.frames:,}"]

    def resolve_unit(self, phone: str) -> Optional[HSMMGMMUnit]:
        return self.units.get(self.phoneme_set.canonical(phone))

    def save(self, directory) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arrays = {"normalization/offset": self.offset,
                  "normalization/scale": self.scale}
        index = {}
        for phone, unit in sorted(self.units.items()):
            states = []
            for i, state in enumerate(unit.states):
                prefix = f"{phone}/state_{i}/"
                for key, value in state.gmm.to_arrays().items():
                    arrays[prefix + "gmm/" + key] = value
                states.append({"duration": state.duration.to_dict(),
                               "voiced_prob": state.voiced_prob,
                               "support_frames": state.support_frames,
                               "support_occurrences": state.support_occurrences,
                               "emission_source": state.emission_source})
            arrays[f"{phone}/transitions"] = unit.transitions
            index[phone] = {"states": states,
                            "min_durations": list(unit.min_durations),
                            "max_durations": list(unit.max_durations),
                            "allow_skip": unit.allow_skip,
                            "covariance_type": unit.covariance_type,
                            "diagnostics": unit.training_diagnostics.to_dict()}
        np.savez_compressed(directory / "hsmm.npz", **arrays)
        document = {"format_version": HSMM_FORMAT_VERSION,
                    "architecture": self.architecture,
                    "name": self.name, "feature_spec": self.spec.to_dict(),
                    "phonemes": self.phoneme_set.to_dict(),
                    "stats": self.stats.to_dict(), "metadata": self.metadata,
                    "phone_duration_model": self.duration_model.to_dict(),
                    "unit_index": index,
                    "duration_semantics": "explicit_discrete_lognormal_v1"}
        (directory / "hsmm.yaml").write_text(
            yaml.safe_dump(document, sort_keys=False, allow_unicode=True),
            encoding="utf-8")
        return directory

    @classmethod
    def load(cls, directory) -> "HMSHSMMModel":
        directory = Path(directory)
        doc = yaml.safe_load((directory / "hsmm.yaml").read_text(encoding="utf-8"))
        version = int(doc.get("format_version", -1))
        if version not in SUPPORTED_HSMM_FORMAT_VERSIONS or doc.get("architecture") != cls.architecture:
            raise ValueError("unsupported HMS v2 format or architecture")
        if not (directory / "hsmm.npz").is_file():
            raise ValueError("v2 model is missing hsmm.npz")
        units = {}
        with np.load(directory / "hsmm.npz", allow_pickle=False) as data:
            offset, scale = data["normalization/offset"], data["normalization/scale"]
            for phone, info in doc["unit_index"].items():
                states = []
                for i, item in enumerate(info["states"]):
                    prefix = f"{phone}/state_{i}/gmm/"
                    subset = {key[len(prefix):]: data[key] for key in data.files if key.startswith(prefix)}
                    gmm = DiagGMM.from_arrays(subset, covariance_type=info["covariance_type"])
                    states.append(HSMMGMMState(
                        gmm, DurationFit.from_dict(item["duration"]),
                        item.get("voiced_prob"), int(item.get("support_frames", 0)),
                        int(item.get("support_occurrences", 0)),
                        str(item.get("emission_source", "local"))))
                from hms.core.hsmm_training import HSMMTrainingDiagnostics
                raw = info.get("diagnostics", {})
                diagnostics = HSMMTrainingDiagnostics(
                    method=raw.get("method", "viterbi_hard_em"),
                    iterations_performed=int(raw.get("iterations_performed", 0)),
                    converged=bool(raw.get("converged", False)),
                    assignments_stable=bool(raw.get("assignments_stable", False)),
                    parameters_stable=bool(raw.get("parameters_stable", False)),
                    best_path_score_history=list(raw.get("best_path_score_history", [])),
                    final_best_path_score=raw.get("final_best_path_score"),
                    state_frame_counts=list(raw.get("state_frame_counts", [])),
                    state_occurrence_counts=list(raw.get("state_occurrence_counts", [])),
                    duration_sources=list(raw.get("duration_sources", [])),
                    emission_sources=list(raw.get("emission_sources", [])),
                    transition_counts=np.asarray(raw["transition_counts"], dtype=np.float64)
                        if raw.get("transition_counts") is not None else None,
                    notes=list(raw.get("notes", [])))
                transitions = data[f"{phone}/transitions"].copy()
                units[phone] = HSMMGMMUnit(
                    states, transitions, tuple(info["min_durations"]),
                    tuple(info["max_durations"]), bool(info["allow_skip"]),
                    str(info["covariance_type"]), diagnostics)
        return cls(str(doc["name"]), FeatureSpec.from_dict(doc["feature_spec"]),
                   PhonemeSet.from_dict(doc["phonemes"]), units, offset, scale,
                   ModelStats.from_dict(doc.get("stats", {})), doc.get("metadata", {}),
                   DurationModel.from_dict(doc.get("phone_duration_model") or {}))
