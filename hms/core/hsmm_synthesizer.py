"""Score-to-waveform synthesis for HMS v2 explicit-duration HSMM-GMMs.

The state allocator uses score/model phone-total frame budgets and explicit
state-duration PMFs, but never acoustic observations or observed-sequence
Viterbi. Once a legal state-duration path is chosen, the existing GMM moment,
MLPG, FeatureSpec decode, and WORLD-vocoder components are reused.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from hms.core import labels as labels_module
from hms.core.generation import mlpg, stack_streams
from hms.core.hsmm_model import HMSHSMMModel
from hms.core.hsmm_synthesis import allocate_state_durations
from hms.core.pitch import PitchModel, Vibrato
from hms.core.synthesizer import (SynthesisConfig, SynthesisResult,
                                  external_f0_to_semitones)


class HSMMGMMV2Synthesizer:
    """Synthesizer for a complete HMS v2 HSMM-GMM model."""

    def __init__(self, model: HMSHSMMModel,
                 config: Optional[SynthesisConfig] = None, log=None) -> None:
        if not isinstance(model, HMSHSMMModel):
            raise TypeError("HSMMGMMV2Synthesizer requires an HMSHSMMModel")
        self.model = model
        self.config = config or SynthesisConfig()
        self.log = log or (lambda message: None)
        self._vocoder = None
        self._pitch_model = PitchModel()

    @property
    def vocoder(self):
        if self._vocoder is None:
            from hms.vocoder import get_vocoder
            self._vocoder = get_vocoder(self.config.vocoder or "auto",
                                        fft_size=self.model.spec.fft_size)
        return self._vocoder

    def _segments(self, utterance, default_note: float,
                  rng: np.random.Generator
                  ) -> List[Tuple[str, int, Optional[float]]]:
        config, spec = self.config, self.model.spec
        if config.duration_mode == "model" or utterance.end <= utterance.start:
            phones = [segment.phone for segment in utterance.segments]
            if not phones:
                phones = [self.model.phoneme_set.silence]
                predicted = self.model.duration_model.predict(
                    phones, spec.frame_period, tempo=config.tempo, rng=rng,
                    speak=True)
                return [(phones[0], max(1, int(round(predicted[0]))), None)]
            predicted = self.model.duration_model.predict(
                phones, spec.frame_period, tempo=config.tempo, rng=rng,
                speak=True)
            return [(phone, max(1, int(round(frames))), segment.note)
                    for phone, frames, segment in
                    zip(phones, predicted, utterance.segments)]

        spans = labels_module.segment_boundaries(utterance, spec.frame_period)
        segments: List[Tuple[str, int, Optional[float]]] = []
        previous_end = 0
        for phone, lo, hi, note in spans:
            if lo > previous_end:
                segments.append((self.model.phoneme_set.silence,
                                 int(lo - previous_end), None))
            if hi > lo:
                segments.append((phone, int(hi - lo), note))
            previous_end = hi
        return segments

    @staticmethod
    def _valid_notes(notes: np.ndarray, diagnostics: List[str]) -> np.ndarray:
        values = np.asarray(notes, dtype=np.float64).copy()
        invalid = ~np.isfinite(values)
        out_of_midi = (~invalid) & ((values < 0.0) | (values > 127.0))
        if invalid.any() or out_of_midi.any():
            diagnostics.append(
                f"normalized {int(invalid.sum() + out_of_midi.sum())} invalid "
                "MIDI note frame(s) into [0, 127]")
            values[invalid] = 60.0
            values = np.clip(values, 0.0, 127.0)
        return values

    def synthesize(self, score: labels_module.Score,
                   default_note: float = 60.0, f0=None,
                   source_model=None) -> SynthesisResult:
        config, model, spec = self.config, self.model, self.model.spec
        if config.f0_source != "score":
            raise ValueError("HMS v2 synthesis currently supports score-driven F0 only")
        if config.gv_enabled or config.gm_enabled:
            raise ValueError("GV/GM synthesis is not available for HMS v2 models")
        if source_model is not None:
            raise ValueError("source-aware synthesis is not yet integrated for HMS v2")

        rng = np.random.default_rng(config.seed)
        diagnostics: List[str] = []
        phones: List[str] = []
        states: List[int] = []
        segment_ids: List[int] = []
        unit_codes: List[int] = []
        notes: List[float] = []
        phones_by_code = sorted(model.units)
        unit_code_by_phone = {phone: index
                              for index, phone in enumerate(phones_by_code)}
        units_by_code = [model.units[phone] for phone in phones_by_code]
        max_states = max(unit.n_states for unit in units_by_code)
        segment_id = 0
        expected_frame_count = 0

        for utterance in score:
            segments = self._segments(utterance, default_note, rng)
            for phone, total_frames, note in segments:
                canonical = model.phoneme_set.canonical(phone)
                unit = model.resolve_unit(canonical)
                if unit is None:
                    raise ValueError(
                        f"HMS v2 has no acoustic unit for phoneme {phone!r}; "
                        "train this phone (v2 backoff models are not implemented)")
                allocation = allocate_state_durations(unit, total_frames)
                definition = model.phoneme_set.resolve(canonical)
                note_value = default_note if note is None else float(note)
                note_value += float(config.transpose)
                note_value = float(self._valid_notes(
                    np.asarray([note_value]), diagnostics)[0])
                frame_count = len(allocation.state_path)
                phones.extend([canonical] * frame_count)
                states.extend(allocation.state_path.tolist())
                segment_ids.extend([segment_id] * frame_count)
                unit_codes.extend([unit_code_by_phone[canonical]] * frame_count)
                notes.extend([note_value] * frame_count)
                expected_frame_count += int(total_frames)
                segment_id += 1

        if not phones:
            raise ValueError("the score produced no frames")
        if len(phones) != expected_frame_count:
            raise RuntimeError("HSMM planner did not preserve score frame counts")

        state_array = np.asarray(states, dtype=np.int64)
        segment_array = np.asarray(segment_ids, dtype=np.int64)
        unit_code_array = np.asarray(unit_codes, dtype=np.int64)
        note_array = np.asarray(notes, dtype=np.float64)
        n_frames = len(phones)
        means = np.empty((n_frames, spec.dim), dtype=np.float64)
        variances = np.empty_like(means)
        pair_codes = unit_code_array * max_states + state_array
        dominant = config.mixture == "dominant"
        for pair_code in np.unique(pair_codes):
            unit_code, state_id = divmod(int(pair_code), max_states)
            positions = np.flatnonzero(pair_codes == pair_code)
            mean, variance = units_by_code[unit_code].states[state_id].gmm.predictive_mean(
                1.0, use_dominant=dominant)
            means[positions] = mean
            variances[positions] = variance

        means_streamed = stack_streams(means, spec.stream_sizes)
        variances_streamed = stack_streams(variances, spec.stream_sizes)
        trajectory = mlpg(means_streamed, variances_streamed,
                          spec.stream_sizes, window=spec.delta_window,
                          variance_scale=config.variance_scale,
                          smooth=config.smooth)
        static = (trajectory / model.scale) + model.offset

        state_voiced = np.zeros(n_frames, dtype=bool)
        for pair_code in np.unique(pair_codes):
            unit_code, state_id = divmod(int(pair_code), max_states)
            phone = phones_by_code[unit_code]
            definition = model.phoneme_set.resolve(phone)
            if definition is None or not definition.voiced:
                continue
            probability = units_by_code[unit_code].states[state_id].voiced_prob
            state_voiced[pair_codes == pair_code] = (
                True if probability is None else probability > 0.5)

        note_semitones = 12.0 * np.log2(
            labels_module.midi_to_hz(note_array) / spec.f0_ref_hz)
        if f0 is None:
            vibrato = Vibrato()
            if config.vibrato is not None:
                vibrato.enabled = bool(config.vibrato)
            if config.vibrato_depth is not None:
                vibrato.depth_semitones = float(config.vibrato_depth)
            if config.vibrato_rate is not None:
                vibrato.rate_hz = float(config.vibrato_rate)
            pitch_model = PitchModel(vibrato=vibrato)
            f0_semitones = pitch_model.generate(
                note_semitones, state_voiced, rng=rng,
                note_ids=segment_array, frame_period=spec.frame_period,
                relative_trajectory=np.zeros(n_frames, dtype=np.float64))
            if config.pitch_smoothing > 0:
                # Keep note transitions segmented; smooth only within each
                # contiguous phone/note id so a note change is never blurred.
                for sid in np.unique(segment_array):
                    idx = np.flatnonzero(segment_array == sid)
                    if len(idx) >= 3:
                        width = min(int(config.pitch_smoothing), len(idx))
                        values = f0_semitones[idx]
                        finite = np.isfinite(values)
                        if finite.any():
                            values = np.interp(np.arange(len(values)),
                                               np.flatnonzero(finite),
                                               values[finite])
                            kernel = np.ones(width, dtype=np.float64) / width
                            values = np.convolve(values, kernel, mode="same")
                            f0_semitones[idx] = np.where(state_voiced[idx],
                                                         values, np.nan)
        else:
            f0_semitones = external_f0_to_semitones(f0, n_frames, spec)
            diagnostics.append(
                f"external F0 override: {n_frames} frame(s) supplied by caller")

        voiced = np.isfinite(f0_semitones)
        if voiced.any():
            f0_hz = spec.f0_ref_hz * np.power(2.0, f0_semitones[voiced] / 12.0)
            out_of_range = (f0_hz < spec.f0_floor) | (f0_hz > spec.f0_ceil)
            if out_of_range.any():
                diagnostics.append(
                    f"{int(out_of_range.sum())} voiced frame(s) outside the "
                    "training F0 analysis range; requested pitch is preserved")
        parameters = spec.decode(static, f0_semitones=f0_semitones)
        audio = self.vocoder.synthesize(parameters)
        if not np.isfinite(audio).all():
            raise FloatingPointError("vocoder returned non-finite audio samples")
        state_sequence = [f"{phone}/{state}" for phone, state in zip(phones, states)]
        return SynthesisResult(
            audio=np.asarray(audio), params=parameters, phones=phones,
            notes=note_array, state_ids=state_array,
            state_sequence=state_sequence, durations=segment_array,
            f0_semitones=f0_semitones, diagnostics=diagnostics)
