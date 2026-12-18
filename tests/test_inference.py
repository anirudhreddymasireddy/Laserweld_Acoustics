"""Batch inference, model-compatibility checks and the streaming scaffold."""

import numpy as np
import pytest
import soundfile as sf

from src.anomaly_detection import score_windows, train_anomaly_detector
from src.data_loader import AudioLoadError, load_audio
from src.feature_extraction import extract_features_from_signal
from src.inference import (
    OnlineMonitor,
    StreamWindower,
    analyse_recording,
    list_models,
    load_bundle,
)
from src.segmentation import window_bounds
from tests.conftest import TEST_FS, tone

pytestmark = pytest.mark.slow


# ----------------------------------------------------------- streaming windows
@pytest.mark.parametrize("chunk", [1, 7, 333, 5000, 20_000])
def test_stream_windower_matches_batch_segmentation(chunk):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(10_000)
    w = StreamWindower(1000.0, 0.5, 0.5)
    got = []
    for i in range(0, x.size, chunk):
        got += w.push(x[i:i + chunk])
    starts, ends = window_bounds(x.size, 1000.0, 0.5, 0.5)
    assert [g[1] for g in got] == list(starts)
    assert [g[0] for g in got] == list(range(len(starts)))
    for (_, s, seg), e in zip(got, ends):
        np.testing.assert_array_equal(seg, x[s:e])
    assert w.samples_received == x.size


def test_stream_windower_rejects_non_finite_chunks():
    w = StreamWindower(1000.0, 0.5, 0.5)
    with pytest.raises(ValueError):
        w.push(np.array([1.0, np.nan]))


def test_stream_windower_bounds_its_memory():
    w = StreamWindower(1000.0, 0.5, 0.5)
    for _ in range(200):
        w.push(np.zeros(500))
    assert w._buf.size <= w.win + w.hop              # old samples are discarded


# ------------------------------------------------------------ trained models
@pytest.fixture(scope="module")
def models(features, synth_project):
    from src import train_decision_tree
    train_decision_tree.train(synth_project.copy(), features)
    train_anomaly_detector(synth_project.copy(), features)
    return synth_project


def raw_file(cfg, eid):
    return cfg.paths.raw / f"{eid}.wav"


def test_models_are_listed_and_loadable(models):
    found = {p.name for p in list_models(models.paths.models)}
    assert {"decision_tree.joblib", "isolation_forest.joblib"} <= found
    b = load_bundle(models.paths.models / "decision_tree.joblib")
    assert b["kind"] == "sklearn" and b["sample_rate_hz"] == TEST_FS
    with pytest.raises(FileNotFoundError):
        load_bundle(models.paths.models / "nope.joblib")
    with pytest.raises(ValueError):
        load_bundle(raw_file(models, "SYNTH_N001"))


def test_analyse_recording_with_classifier_and_anomaly_model(models):
    paths = [models.paths.models / "decision_tree.joblib",
             models.paths.models / "isolation_forest.joblib"]
    res = analyse_recording(raw_file(models, "SYNTH_P001"), paths, models)
    assert set(res.models_run) == {"decision_tree", "isolation_forest"}
    w = res.windows
    assert {"decision_tree_pred", "decision_tree_confidence", "anomaly_score",
            "anomaly_flag", "anomaly_threshold"} <= set(w.columns)
    assert w["decision_tree_confidence"].between(0, 1).all()
    assert (w["end_s"] > w["start_s"]).all() and w["experiment_id"].eq("SYNTH_P001").all()
    text = "\n".join(res.summary_lines())
    assert "EXPERIMENTAL" in text and "SYNTHETIC DATA" in text
    assert res.processing.method_summary != ""
    if not res.events.empty:
        assert {"model", "start_s", "end_s", "peak_score", "interpretation"} <= set(res.events.columns)
        assert res.events["interpretation"].str.contains("unconfirmed|unvalidated").all()
    assert res.cleaned.shape == res.original.shape


def test_inference_features_equal_training_features(models, features):
    """Same recording through the same processing must reproduce the stored features."""
    paths = [models.paths.models / "decision_tree.joblib"]
    res = analyse_recording(raw_file(models, "SYNTH_N002"), paths, models)
    stored = features[features["experiment_id"] == "SYNTH_N002"].reset_index(drop=True)
    got = res.windows.reset_index(drop=True)
    assert len(stored) == len(got)
    # the stored cleaned file is float32; inference keeps float64, hence the tolerance
    for c in ("td_rms", "fd_centroid_hz", "tf_mfcc02_mean", "tp_moving_rms"):
        np.testing.assert_allclose(got[c], stored[c], rtol=1e-3, atol=1e-4)


def test_model_with_a_different_sampling_rate_is_not_run_silently(models, tmp_path):
    rng = np.random.default_rng(0)
    x = 0.05 * rng.standard_normal(int(4 * 8000)) + tone(1200, 0.2, 4.0, 8000)
    p = tmp_path / "other_rate.wav"
    sf.write(str(p), x, 8000, subtype="FLOAT")
    res = analyse_recording(p, [models.paths.models / "decision_tree.joblib"], models,
                            use_model_config=True)
    assert res.models_run == []
    assert any("trained at" in w for w in res.warnings)


def test_unusable_or_too_short_recordings_are_rejected(models, tmp_path):
    sf.write(str(tmp_path / "silent.wav"), np.zeros(int(2 * TEST_FS)), int(TEST_FS), subtype="FLOAT")
    with pytest.raises(ValueError, match="not usable"):
        analyse_recording(tmp_path / "silent.wav", [], models)
    sf.write(str(tmp_path / "short.wav"), tone(500, 0.2, 0.3), int(TEST_FS), subtype="FLOAT")
    with pytest.raises(ValueError):
        analyse_recording(tmp_path / "short.wav", [], models)
    with pytest.raises(AudioLoadError):
        analyse_recording(tmp_path / "missing.wav", [], models)


def test_analysis_without_models_still_returns_features(models):
    res = analyse_recording(raw_file(models, "SYNTH_N003"), [], models)
    assert res.models_run == [] and not res.windows.empty and res.events.empty


def test_disabling_noise_reduction_changes_the_processing_record(models):
    cfg = models.copy()
    cfg.noise.enabled = False
    res = analyse_recording(raw_file(models, "SYNTH_N004"), [], cfg, use_model_config=False)
    assert res.processing.method_summary == "none"
    np.testing.assert_array_equal(res.cleaned, res.original)


# ------------------------------------------------------------- online monitor
def test_online_monitor_reproduces_batch_scores(models):
    bundle = load_bundle(models.paths.models / "isolation_forest.joblib")
    x = load_audio(models.paths.cleaned / "SYNTH_P001.wav").samples
    batch = score_windows(bundle, extract_features_from_signal(x, TEST_FS, models, "SYNTH_P001"))
    mon = OnlineMonitor(bundle, models, TEST_FS)
    out = []
    for i in range(0, x.size, 1500):                     # arbitrary chunking
        out += mon.process_chunk(x[i:i + 1500])
    assert len(out) == len(batch)
    # history (201 windows) is longer than this recording, so every window must agree
    np.testing.assert_allclose([o["anomaly_score"] for o in out],
                               batch["anomaly_score"].to_numpy(), rtol=1e-6)
    assert [o["flag"] for o in out] == batch["anomaly_flag"].tolist()
    assert all("not a safety signal" in o["notice"] for o in out)
    assert out[0]["start_s"] == 0.0 and out[1]["start_s"] == pytest.approx(0.25)


def test_online_monitor_rejects_incompatible_models(models):
    bundle = load_bundle(models.paths.models / "isolation_forest.joblib")
    with pytest.raises(ValueError, match="trained at"):
        OnlineMonitor(bundle, models, 8000.0)
    with pytest.raises(ValueError, match="anomaly bundle"):
        OnlineMonitor(load_bundle(models.paths.models / "decision_tree.joblib"), models, TEST_FS)


class ScriptedScorer:
    """Stand-in pipeline returning a prepared anomaly score for each window."""

    def __init__(self, scores):
        self.scores, self.i = list(scores), 0

    def score_samples(self, X):
        v = self.scores[self.i]
        self.i += 1
        return np.array([-v])             # the monitor negates score_samples


def test_alert_requires_consecutive_flags(models):
    scores = [0.1, 0.9, 0.2, 0.9, 0.9, 0.9]
    bundle = {"kind": "anomaly", "name": "scripted", "pipeline": ScriptedScorer(scores),
              "threshold": 0.5, "feature_columns": ["td_rms", "fd_centroid_hz"],
              "sample_rate_hz": TEST_FS, "config": None}
    cfg = models.copy()
    assert cfg.anomaly.min_consecutive_windows == 2
    mon = OnlineMonitor(bundle, cfg, TEST_FS)
    rng = np.random.default_rng(0)
    x = 0.1 * rng.standard_normal(8000 + 5 * 4000)         # exactly six 0.5 s windows
    res = mon.process_chunk(x)
    assert [r["flag"] for r in res] == [False, True, False, True, True, True]
    assert [r["alert"] for r in res] == [False, False, False, False, True, True]
    assert res[3]["threshold"] == 0.5 and res[3]["anomaly_score"] == pytest.approx(0.9)


def test_model_verdicts_for_a_whole_recording(models):
    paths = [models.paths.models / "decision_tree.joblib",
             models.paths.models / "isolation_forest.joblib"]
    res = analyse_recording(raw_file(models, "SYNTH_N001"), paths, models)
    v = {x["model"]: x for x in res.model_verdicts()}
    dt, iso = v["decision_tree"], v["isolation_forest"]
    assert dt["kind"] == "classifier" and dt["verdict"] in dt["mean_probabilities"]
    assert sum(dt["mean_probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert sum(dt["window_votes"].values()) == pytest.approx(1.0, abs=1e-6)
    assert dt["mean_probability"] == max(dt["mean_probabilities"].values())
    assert iso["kind"] == "anomaly" and iso["verdict"] in (
        "acoustically unusual (unconfirmed)", "within the learned normal range")
    assert 0 <= iso["flagged_windows"] <= iso["n_windows"]
    text = "\n".join(res.summary_lines())
    assert "Model verdicts" in text and "decision_tree:" in text and "isolation_forest:" in text


def test_cli_infer_prints_and_saves_the_verdict(models, capsys):
    import json
    import main as cli
    rc = cli.main(["infer", str(raw_file(models, "SYNTH_P001")), "--root", str(models.paths.root),
                   "--models", str(models.paths.models / "decision_tree.joblib")])
    out = capsys.readouterr().out
    assert rc == 0 and "Model verdicts" in out
    saved = json.loads((models.paths.reports / "inference" / "SYNTH_P001_verdict.json").read_text())
    assert saved["verdicts"][0]["model"] == "decision_tree"
    assert (models.paths.reports / "inference" / "SYNTH_P001_windows.csv").exists()


def test_cli_infer_with_the_true_label(models, capsys):
    import json
    import main as cli
    rc = cli.main(["infer", str(raw_file(models, "SYNTH_P002")), "--root", str(models.paths.root),
                   "--true-label", "porosity",
                   "--models", str(models.paths.models / "decision_tree.joblib"),
                   str(models.paths.models / "isolation_forest.joblib")])
    out = capsys.readouterr().out
    assert rc == 0 and "True condition: porosity" in out
    assert ("RIGHT" in out or "WRONG" in out) and "cannot show which model is better" in out
    saved = json.loads((models.paths.reports / "inference" / "SYNTH_P002_verdict.json").read_text())
    assert saved["true_label"] == "porosity" and len(saved["comparison"]) == 2


def test_cli_infer_rejects_an_unknown_true_label(models, capsys):
    import main as cli
    rc = cli.main(["infer", str(raw_file(models, "SYNTH_P002")), "--root", str(models.paths.root),
                   "--true-label", "porosty",
                   "--models", str(models.paths.models / "decision_tree.joblib")])
    assert rc == 1 and "unknown label" in capsys.readouterr().err
