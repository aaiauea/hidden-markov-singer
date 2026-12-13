"""Corpus integration and versioned persistence for HMS v2."""
from pathlib import Path

import numpy as np
import pytest

from hms.core.hsmm_evaluate import evaluate_hsmm_models
from hms.core.hsmm_model import HMSHSMMModel
from hms.core.model import HMSModel, load_model
from hms.core.trainer import Trainer, TrainingConfig
from hms.cli.main import _training_config, main
from hms.data import wavio
from types import SimpleNamespace


def _labels_subset(source, destination, utterance="vowel_scale_a"):
    lines = [line for line in Path(source).read_text().splitlines()
             if line.startswith("#") or not line.strip()
             or line.split()[0] == utterance]
    destination.write_text("\n".join(lines) + "\n")
    return destination


def _train_v2(demo_dataset, phoneme_set, label_file):
    config = TrainingConfig(
        label_file=str(label_file), wav_dir=demo_dataset["wav_dir"],
        architecture="hsmm_gmm_v2", fs=22050, fft_size=1024,
        n_mcep=8, n_band=3, use_delta=True, n_iterations=1,
        min_iterations=1, min_phoneme_frames=4, seed=23)
    return Trainer(config, phoneme_set).train()


def test_training_architecture_is_explicit_and_v1_remains_default():
    assert TrainingConfig().architecture == "hmm_v1"
    config = _training_config(SimpleNamespace(
        config=None, architecture="hsmm_gmm_v2"))
    assert config.architecture == "hsmm_gmm_v2"


def test_corpus_v2_training_and_versioned_round_trip(
        demo_dataset, phoneme_set, tmp_path):
    labels = _labels_subset(demo_dataset["labels"], tmp_path / "one.tsv")
    model = _train_v2(demo_dataset, phoneme_set, labels)
    assert isinstance(model, HMSHSMMModel)
    assert model.units
    for unit in model.units.values():
        assert unit.n_states > 0
        assert np.allclose(unit.transitions[:-1].sum(axis=1), 1.0)
        assert np.all(unit.transitions[-1] == 0.0)  # absorbing terminal
        for state in unit.states:
            assert state.gmm.means.shape[1] == model.spec.dim
            assert state.gmm.weights.sum() == pytest.approx(1.0)
            assert state.duration.count >= 0
            assert np.isclose(state.duration.distribution.table(10000).sum(),
                              1.0, atol=2e-5)
    directory = tmp_path / "v2"
    model.save(directory)
    restored = load_model(directory)
    assert isinstance(restored, HMSHSMMModel)
    assert restored.architecture == "hsmm_gmm_v2"
    assert restored.units.keys() == model.units.keys()
    assert restored.duration_model.to_dict() == model.duration_model.to_dict()
    for phone in model.units:
        first, second = model.units[phone], restored.units[phone]
        np.testing.assert_array_equal(first.transitions, second.transitions)
        for a, b in zip(first.states, second.states):
            np.testing.assert_array_equal(a.gmm.weights, b.gmm.weights)
            np.testing.assert_array_equal(a.gmm.means, b.gmm.means)
            np.testing.assert_array_equal(a.gmm.variances, b.gmm.variances)
            assert a.duration.to_dict() == b.duration.to_dict()
    assert (directory / "hsmm.yaml").is_file()
    assert 'format_version: 2' in (directory / "hsmm.yaml").read_text()
    assert not (directory / "model.yaml").exists()


def test_v2_training_is_deterministic(demo_dataset, phoneme_set, tmp_path):
    labels = _labels_subset(demo_dataset["labels"], tmp_path / "same.tsv")
    first = _train_v2(demo_dataset, phoneme_set, labels)
    second = _train_v2(demo_dataset, phoneme_set, labels)
    assert first.units.keys() == second.units.keys()
    for phone in first.units:
        for a, b in zip(first.units[phone].states, second.units[phone].states):
            np.testing.assert_array_equal(a.gmm.means, b.gmm.means)
            np.testing.assert_array_equal(a.gmm.variances, b.gmm.variances)
            assert a.duration.to_dict() == b.duration.to_dict()


def test_v2_complete_model_evaluation_reports_viterbi_not_likelihood(
        demo_dataset, phoneme_set, tmp_path):
    labels = _labels_subset(demo_dataset["labels"], tmp_path / "eval.tsv")
    model = _train_v2(demo_dataset, phoneme_set, labels)
    report = evaluate_hsmm_models([model], labels, demo_dataset["wav_dir"])
    metrics = report["models"][model.name]
    assert metrics["covered_frames"] > 0
    assert np.isfinite(metrics["total_viterbi_best_path_score"])
    assert "not marginal likelihood" in metrics["score_semantics"]
    assert "total_log_likelihood" not in metrics


def test_cli_dispatch_inspect_evaluate_and_rejects_v2_synthesis(
        demo_dataset, phoneme_set, tmp_path, capsys):
    labels = _labels_subset(demo_dataset["labels"], tmp_path / "cli.tsv")
    model = _train_v2(demo_dataset, phoneme_set, labels)
    directory = tmp_path / "v2"
    model.save(directory)
    assert main(["inspect-model", "--model", str(directory), "--json"]) == 0
    assert '"architecture": "hsmm_gmm_v2"' in capsys.readouterr().out
    report_path = tmp_path / "report.json"
    assert main(["evaluate", "--labels", str(labels), "--wav-dir",
                 demo_dataset["wav_dir"], "--model", str(directory),
                 "--json", str(report_path), "--vocoder", "builtin"]) == 0
    payload = report_path.read_text()
    assert "viterbi_best_path_score" in payload
    assert "total_log_likelihood" not in payload
    output = tmp_path / "rendered-v2.wav"
    code = main(["synth", "--model", str(directory), "--score", str(labels),
                 "--out", str(output), "--vocoder", "builtin"])
    assert code == 0
    capsys.readouterr()
    info = wavio.audio_info(output)
    assert info["duration"] == pytest.approx(2.0, abs=0.08)
    audio, fs = wavio.read_wav(output)
    assert fs == model.spec.fs
    assert np.isfinite(audio).all() and np.abs(audio).max() > 0.01


def test_v1_loader_does_not_convert_v1_to_v2(trained_model, tmp_path):
    directory = tmp_path / "v1"
    trained_model.save(directory)
    loaded = load_model(directory)
    assert isinstance(loaded, HMSModel)
    assert not isinstance(loaded, HMSHSMMModel)
    assert loaded.hmms
