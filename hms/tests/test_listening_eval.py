"""Automated tests for Phase-6 diagnostics and blinded listening utilities."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hms.core.duration import DurationModel
from hms.core.hsmm_duration import DiscreteLogNormalDuration, DurationFit
from hms.core.listening_eval import (capture_mlpg_trajectories,
                                     collect_aligned_duration_observations,
                                     match_pair_loudness,
                                     model_duration_diagnostics,
                                     randomized_ab_key,
                                     write_duration_pmf_svg)
from hms.core.hsmm_training import HSMMGMMState
from hms.core.phonemes import PhonemeSet
from hms.core.synthesizer import SynthesisConfig, synthesizer_for_model
from hms.core.trainer import Trainer, TrainingConfig
from tools.evaluate_hms_listening import run_evaluation


def test_pair_loudness_matching_is_attenuate_only_and_never_mutates_original():
    first = np.array([0.2, -0.2, 0.1], dtype=np.float64)
    second = np.array([0.4, -0.1, 0.05], dtype=np.float64)
    saved_first, saved_second = first.copy(), second.copy()
    a, b, metadata = match_pair_loudness(first, second)
    np.testing.assert_array_equal(first, saved_first)
    np.testing.assert_array_equal(second, saved_second)
    assert np.sqrt(np.mean(a * a)) == pytest.approx(np.sqrt(np.mean(b * b)))
    assert max(np.max(np.abs(a)), np.max(np.abs(b))) <= 0.98 + 1e-12
    assert max(metadata["gain"]) <= 1.0


def test_blind_pair_assignments_are_seeded_and_hide_architecture_labels():
    first = randomized_ab_key(["case-z", "case-a"], seed=88)
    second = randomized_ab_key(["case-a", "case-z"], seed=88)
    assert first == second
    assert len(set(first)) == 2
    for assignment in first.values():
        assert {assignment["A"], assignment["B"]} == {
            "hmm_v1", "hsmm_gmm_v2"}
    assert all("hmm_v1" not in pair_id and "hsmm_gmm_v2" not in pair_id
               for pair_id in first)


def test_duration_diagnostics_identify_sparse_states_and_write_svg(tmp_path):
    phonemes = PhonemeSet.default()
    distribution = DiscreteLogNormalDuration(np.log(3.0), 0.4)
    state = HSMMGMMState(
        gmm=SimpleNamespace(),
        duration=DurationFit(distribution, 1, "prior", 0.0),
        support_frames=0, support_occurrences=0,
        emission_source="pooled_bootstrap")
    model = SimpleNamespace(
        architecture="hsmm_gmm_v2", units={"a": SimpleNamespace(states=[state], n_states=1)},
        duration_model=DurationModel(), phoneme_set=phonemes)
    details = model_duration_diagnostics(
        model, {"a": {0: [2, 3, 3]}}, {"a": [8, 9]}, max_duration=20)
    row = details["state_rows"][0]
    assert row["observed_count"] == 3
    assert row["observed_histogram"] == {"2": 1, "3": 2}
    assert row["poorly_estimated"]
    assert row["source"] == "prior"
    assert len(row["predicted_pmf_frames_1_to_max"]) == 20
    svg = write_duration_pmf_svg(details, tmp_path / "duration.svg")
    text = svg.read_text()
    assert "<svg" in text and "predicted PMF" in text
    assert "SPARSE/PRIOR" in text


def test_capture_mlpg_pre_and_post_trajectories_for_both_architectures(
        demo_dataset, phoneme_set, trained_model, tmp_path):
    config = TrainingConfig(
        label_file=demo_dataset["labels"], wav_dir=demo_dataset["wav_dir"],
        architecture="hsmm_gmm_v2", fs=22050, fft_size=1024,
        n_mcep=20, n_band=5, use_delta=True, n_iterations=1,
        min_iterations=1, min_phoneme_frames=10, seed=0)
    v2 = Trainer(config, phoneme_set).train()
    score = __import__("hms.core.labels", fromlist=["load"]).load(
        demo_dataset["score"])
    case = score["vowel_scale_a"]
    from hms.core.labels import Score
    score_case = Score([case])
    for model in (trained_model, v2):
        synthesizer = synthesizer_for_model(
            model, SynthesisConfig(vocoder="builtin", seed=0))
        result, summary, arrays = capture_mlpg_trajectories(synthesizer, score_case)
        assert arrays["pre_mlpg_static_mean"].shape == (
            len(result.params), model.spec.static_dim)
        assert arrays["post_mlpg_static"].shape == arrays[
            "pre_mlpg_static_mean"].shape
        assert np.isfinite(arrays["pre_mlpg_static_mean"]).all()
        assert np.isfinite(arrays["post_mlpg_static"]).all()
        assert summary["mean_absolute_mlpg_change"] >= 0.0
        assert summary["nonfinite_pre"] == summary["nonfinite_post"] == 0


def test_reproducible_evaluation_runner_builds_blind_bundle_and_report(tmp_path):
    out = tmp_path / "phase6"
    report = run_evaluation(out, seed=17, blind_seed=29, repeats=1,
                            n_mcep=8, n_band=3, min_support=2)
    assert report["objective"]["automatic_winner"] is None
    assert report["objective"]["blind_pair_count"] == 5
    assert report["human_listening"]["status"] == "not_collected"
    assert (out / "REPORT.md").is_file()
    assert (out / "diagnostics" / "durations.json").is_file()
    assert (out / "diagnostics" / "trajectories.json").is_file()
    assert (out / "diagnostics" / "duration_pmfs_hsmm_gmm_v2.svg").is_file()
    assert (out / "private_answer_key.json").is_file()
    assert not (out / "blind_listening" / "private_answer_key.json").exists()
    pairs = list((out / "blind_listening").glob("pair-*"))
    assert len(pairs) == 5
    assert all((pair / "A.wav").is_file() and (pair / "B.wav").is_file()
               for pair in pairs)
    assert "Not collected" in (out / "REPORT.md").read_text()


def test_duration_alignment_diagnostics_compare_v1_and_v2(
        demo_dataset, phoneme_set, trained_model):
    config = TrainingConfig(
        label_file=demo_dataset["labels"], wav_dir=demo_dataset["wav_dir"],
        architecture="hsmm_gmm_v2", fs=22050, fft_size=1024,
        n_mcep=20, n_band=5, use_delta=True, n_iterations=1,
        min_iterations=1, min_phoneme_frames=10, seed=0)
    v2 = Trainer(config, phoneme_set).train()
    result = collect_aligned_duration_observations(
        [trained_model, v2], demo_dataset["labels"], demo_dataset["wav_dir"],
        vocoder="builtin", time_unit="seconds", max_duration=120,
        min_support=2)
    assert result["corpus"]["frames"] > 0
    for architecture in ("hmm_v1", "hsmm_gmm_v2"):
        diagnostics = result["models"][architecture]
        assert diagnostics["aligned_segments"] > 0
        assert diagnostics["state_rows"]
        assert diagnostics["phone_rows"]
        assert diagnostics["transition_diagnostics"]
        assert all("observed_histogram" in row
                   and "predicted_pmf_frames_1_to_max" in row
                   for row in diagnostics["state_rows"])
