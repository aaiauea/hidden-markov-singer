"""End-to-end Phase 5 synthesis tests for HMS v2."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hms.core import labels as labels_module
from hms.core.hsmm_model import HMSHSMMModel
from hms.core.hsmm_duration import DiscreteLogNormalDuration, DurationFit
from hms.core.hsmm_synthesis import allocate_state_durations
from hms.core.hsmm_synthesizer import HSMMGMMV2Synthesizer
from hms.core.labels import Score, Segment, Utterance
from hms.core.synthesizer import SynthesisConfig, synthesizer_for_model
from hms.core.trainer import Trainer, TrainingConfig
from hms.data import wavio


def _training_labels(source: str, destination: Path, names) -> Path:
    chosen = set(names)
    lines = [line for line in Path(source).read_text().splitlines()
             if line.startswith("#") or not line.strip()
             or line.split()[0] in chosen]
    destination.write_text("\n".join(lines) + "\n")
    return destination


def _trained_v2(demo_dataset, phoneme_set, tmp_path):
    labels = _training_labels(
        demo_dataset["labels"], tmp_path / "synth-train.tsv",
        ("vowel_scale_a", "syllables_ma"))
    config = TrainingConfig(
        label_file=str(labels), wav_dir=demo_dataset["wav_dir"],
        architecture="hsmm_gmm_v2", fs=22050, fft_size=1024,
        n_mcep=8, n_band=3, use_delta=True, n_iterations=1,
        min_iterations=1, min_phoneme_frames=4, seed=23)
    return Trainer(config, phoneme_set).train()


def _score_one(phone, seconds, note=60, name="one"):
    return Score([Utterance(name, [Segment(phone, 0.0, seconds, note, name)])])


def test_duration_allocator_matches_manual_conditional_map_and_rejects_impossible():
    import math

    d0 = DiscreteLogNormalDuration(math.log(2.0), 0.35)
    d1 = DiscreteLogNormalDuration(math.log(4.0), 0.45)
    unit = SimpleNamespace(
        n_states=2,
        states=[SimpleNamespace(duration=DurationFit(d0, 4, "local", 1.0)),
                SimpleNamespace(duration=DurationFit(d1, 4, "local", 1.0))],
        transitions=np.array([[0.0, 1.0, 0.0, 0.0],
                              [0.0, 0.0, 1.0, 0.0],
                              [0.0, 0.0, 0.0, 1.0],
                              [0.0, 0.0, 0.0, 0.0]]),
        min_durations=(1, 1), max_durations=(None, None))
    allocation = allocate_state_durations(unit, 9)
    candidates = [(d0.log_pmf(d) + d1.log_pmf(9 - d), d)
                  for d in range(1, 9)]
    expected_score, expected_first = max(candidates)
    assert allocation.segment_states.tolist() == [0, 1]
    assert allocation.segment_durations.tolist() == [expected_first, 9 - expected_first]
    assert allocation.log_joint_duration_score == pytest.approx(expected_score)
    with pytest.raises(ValueError, match="no complete legal"):
        allocate_state_durations(unit, 1)


def test_duration_allocator_is_conditioned_on_phone_total_not_observations(
        demo_dataset, phoneme_set, tmp_path):
    model = _trained_v2(demo_dataset, phoneme_set, tmp_path)
    unit = model.resolve_unit("a")
    allocation = allocate_state_durations(unit, 121)
    assert len(allocation.state_path) == 121
    assert allocation.boundaries[0] == 0 and allocation.boundaries[-1] == 121
    assert allocation.segment_durations.sum() == 121
    assert np.all(np.diff(allocation.segment_states) > 0)
    assert np.isfinite(allocation.log_joint_duration_score)


def test_single_phone_sustained_vowel_mlpg_and_world_output(
        demo_dataset, phoneme_set, tmp_path):
    model = _trained_v2(demo_dataset, phoneme_set, tmp_path)
    synth = HSMMGMMV2Synthesizer(
        model, SynthesisConfig(vocoder="builtin", seed=7))
    result = synth.synthesize(_score_one("a", 1.0, 60, "sustain"))
    assert len(result.params) == 200
    assert len(result.audio) > 0 and np.isfinite(result.audio).all()
    assert np.max(np.abs(result.audio)) > 0.01
    assert np.isfinite(result.params.sp).all() and (result.params.sp > 0).all()
    assert np.isfinite(result.params.ap).all()
    assert np.all((result.params.ap >= 0) & (result.params.ap <= 1))
    voiced = np.isfinite(result.f0_semitones)
    assert voiced.all()
    np.testing.assert_allclose(result.f0_semitones, 0.0, atol=1e-8)
    assert np.all(np.diff(result.state_ids) >= 0)


def test_short_consonant_and_multiphone_note_transitions(
        demo_dataset, phoneme_set, tmp_path):
    model = _trained_v2(demo_dataset, phoneme_set, tmp_path)
    synth = synthesizer_for_model(
        model, SynthesisConfig(vocoder="builtin", seed=0))
    short = synth.synthesize(_score_one("m", 0.03, 60, "short-m"))
    assert len(short.params) == 6
    assert set(short.phones) == {"m"}
    assert np.isfinite(short.audio).all()

    full_score = labels_module.load(demo_dataset["score"])
    utterance = full_score["syllables_ma"]
    result = synth.synthesize(Score([utterance]))
    assert {"m", "a", "sil"}.issubset(set(result.phones))
    assert len(result.params) == int(round(
        (utterance.end - utterance.start) * 1000 / model.spec.frame_period))
    for segment_id in np.unique(result.durations):
        indices = np.flatnonzero(result.durations == segment_id)
        assert len(set(result.notes[indices])) == 1
    # Every voiced frame follows its segment's score note; note transitions
    # occur at the corresponding acoustic frame boundaries without F0 leakage.
    midi = labels_module.hz_to_midi(
        model.spec.f0_ref_hz * np.power(2.0, result.f0_semitones / 12.0))
    voiced = np.isfinite(result.f0_semitones)
    np.testing.assert_allclose(midi[voiced], result.notes[voiced], atol=1e-8)
    assert np.isfinite(result.audio).all()


def test_duration_mode_model_uses_phone_total_then_conditional_state_pmfs(
        demo_dataset, phoneme_set, tmp_path):
    model = _trained_v2(demo_dataset, phoneme_set, tmp_path)
    assert model.duration_model.has("a")
    synth = HSMMGMMV2Synthesizer(model, SynthesisConfig(
        duration_mode="model", tempo=1.2, vocoder="builtin", seed=2))
    score = _score_one("a", 0.1, 62, "predicted-total")
    result = synth.synthesize(score)
    assert len(result.params) > 0
    assert len(result.params) != 20  # score's 0.1 s is replaced by phone total
    assert len(result.params) == len(result.state_ids)
    assert np.isfinite(result.audio).all()


def test_cli_synth_dispatch_and_v1_regression(
        demo_dataset, phoneme_set, trained_model, tmp_path):
    from hms.cli.main import main

    model = _trained_v2(demo_dataset, phoneme_set, tmp_path)
    model_dir = tmp_path / "v2-model"
    model.save(model_dir)
    labels = tmp_path / "one.tsv"
    labels.write_text("one\t0.0\t0.3\ta\t60\n")
    output = tmp_path / "one.wav"
    assert main(["synth", "--model", str(model_dir), "--score", str(labels),
                 "--out", str(output), "--vocoder", "builtin"]) == 0
    info = wavio.audio_info(output)
    assert info["sample_rate"] == model.spec.fs
    rendered, _ = wavio.read_wav(output)
    assert np.isfinite(rendered).all() and np.max(np.abs(rendered)) > 0.01

    # Architecture dispatch keeps the existing v1 synthesizer implementation.
    v1_synth = synthesizer_for_model(
        trained_model, SynthesisConfig(vocoder="builtin", seed=1))
    assert v1_synth.__class__.__name__ == "Synthesizer"
