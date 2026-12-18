"""Isolation-Forest anomaly detection: protocol, events and honesty about what a flag means."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import (
    collect_events,
    detect_events,
    mark_events,
    score_windows,
    split_for_anomaly,
    train_anomaly_detector,
)
from src.config import NORMAL_LABEL
from src.data_loader import parse_labels
from src.feature_extraction import feature_columns
from src.training_common import InsufficientDataError

pytestmark = pytest.mark.slow


def frame(flags, scores=None):
    n = len(flags)
    return pd.DataFrame({
        "experiment_id": "E", "start_s": np.arange(n) * 0.25, "end_s": np.arange(n) * 0.25 + 0.5,
        "anomaly_flag": flags,
        "anomaly_score": scores if scores is not None else np.linspace(0, 1, n)})


# ------------------------------------------------------------------ events
def test_events_need_consecutive_flags():
    flags = [0, 1, 1, 0, 1, 0, 0, 1, 1, 1]
    ev = detect_events(frame(flags), min_consecutive=2, max_gap=0)
    assert [(e["start_s"], e["end_s"], e["n_flagged_windows"]) for e in ev] == [
        (0.25, 1.0, 2), (1.75, 2.75, 3)]            # the isolated flag at window 4 is dropped
    assert ev[0]["duration_s"] == pytest.approx(0.75)
    assert "unconfirmed" in ev[0]["interpretation"]


def test_events_bridge_small_gaps():
    flags = [0, 1, 1, 0, 1, 0, 0, 1, 1, 1]
    ev = detect_events(frame(flags), min_consecutive=2, max_gap=1)
    assert len(ev) == 2 and ev[0]["n_flagged_windows"] == 3
    assert ev[0]["start_s"] == 0.25 and ev[0]["end_s"] == pytest.approx(1.5)


def test_event_peak_and_empty_cases():
    scores = [0, .1, .9, .2, 0, 0]
    ev = detect_events(frame([0, 1, 1, 1, 0, 0], scores), min_consecutive=2)
    assert ev[0]["peak_score"] == pytest.approx(0.9)
    assert ev[0]["peak_time_s"] == pytest.approx(0.5 * (0.5 + 1.0))
    assert detect_events(frame([0, 0, 0])) == []
    assert detect_events(frame([1, 0, 1, 0]), min_consecutive=2) == []
    assert len(detect_events(frame([1]), min_consecutive=1)) == 1


def test_mark_events_flags_windows_inside_events(synth_project):
    df = pd.concat([frame([0, 1, 1, 0, 0]).assign(experiment_id="A"),
                    frame([1, 0, 1, 0, 0]).assign(experiment_id="B")], ignore_index=True)
    out = mark_events(df, synth_project)                    # default: >= 2 consecutive windows
    assert out.loc[out["experiment_id"] == "A", "anomaly_event"].tolist() == [
        False, True, True, False, False]
    assert not out.loc[out["experiment_id"] == "B", "anomaly_event"].any()
    assert len(collect_events(df, synth_project)) == 1


# ------------------------------------------------------------------- split
def test_anomaly_split_protocol(features, synth_project):
    sp = split_for_anomaly(features, synth_project)
    tr, ca, te = (set(x["experiment_id"]) for x in (sp.train, sp.calib, sp.test))
    assert not (tr & ca) and not (tr & te) and not (ca & te)
    labels = features.groupby("experiment_id")["labels"].first()
    for eid in tr | ca:                                   # only known-normal welds learn / calibrate
        assert parse_labels(labels[eid]) == [NORMAL_LABEL], eid
    unlabelled = {e for e, l in labels.items() if not parse_labels(l)}
    defective = {e for e, l in labels.items() if parse_labels(l) and parse_labels(l) != ["normal"]}
    assert unlabelled <= te and defective <= te
    assert any(parse_labels(labels[e]) == [NORMAL_LABEL] for e in te)   # held-out normals exist


def test_unlabelled_welds_only_ever_train_when_explicitly_allowed(features, synth_project):
    cfg = synth_project.copy()
    cfg.anomaly.use_unlabelled_for_training = True
    sp = split_for_anomaly(features, cfg)
    labels = features.groupby("experiment_id")["labels"].first()
    unlabelled = {e for e, l in labels.items() if not parse_labels(l)}
    assert unlabelled <= set(sp.train["experiment_id"])
    assert not (unlabelled & set(sp.calib["experiment_id"]))
    assert not (unlabelled & set(sp.test["experiment_id"]))


# ---------------------------------------------------------------- training
@pytest.fixture(scope="module")
def anomaly_result(features, synth_project):
    return train_anomaly_detector(synth_project.copy(), features)


def test_training_produces_calibrated_model_and_reports(anomaly_result, synth_project):
    r = anomaly_result
    b = r.bundle
    assert r.model_path.exists() and np.isfinite(b["threshold"])
    assert b["is_synthetic"] is True and "EXPERIMENTAL" in b["notice"]
    p = r.payload
    assert (synth_project.paths.reports / "isolation_forest_metrics.json").exists()
    assert (synth_project.paths.reports / "isolation_forest_test_scores.csv").exists()
    assert (synth_project.paths.reports / "isolation_forest_events.csv").exists()
    assert (synth_project.paths.figures / "isolation_forest_roc_pr.png").exists()
    assert {"window_flag", "window_event"} == set(p["defect_monitoring"])
    m = p["defect_monitoring"]["window_event"]
    assert m["n_positive"] > 0 and m["n_negative"] > 0
    for k in ("recall", "fpr", "fnr", "roc_auc", "pr_auc"):
        assert 0.0 <= m[k] <= 1.0
    assert "detection_rate" in p["detection_latency"]
    assert any("Anomaly != confirmed defect" in n for n in p["notes"])
    assert {s["experiment_id"] for s in p["unlabelled_welds"]} == {"SYNTH_U001", "SYNTH_U002"}


def test_threshold_is_the_calibration_quantile(anomaly_result, features, synth_project):
    b = anomaly_result.bundle
    cal_ids = set(b["calibration_experiments"])
    d = features[features["experiment_id"].isin(cal_ids) & (features["phase"] == "weld")]
    scores = -b["pipeline"].score_samples(d[b["feature_columns"]])
    assert b["threshold"] == pytest.approx(np.quantile(scores, b["threshold_quantile"]))
    # with n calibration windows at most ceil((1 - q) * n) can lie above the q-quantile (and with
    # few windows the maximum always does, so "1 %" would be the wrong yardstick)
    allowed = max(1, int(np.ceil((1 - b["threshold_quantile"]) * len(scores))))
    assert (scores > b["threshold"]).sum() <= allowed


def test_train_and_calibration_welds_are_normal_and_disjoint_from_test(anomaly_result, features):
    b = anomaly_result.bundle
    test_ids = set(anomaly_result.scored_test["experiment_id"])
    assert not (set(b["train_experiments"]) & test_ids)
    assert not (set(b["calibration_experiments"]) & test_ids)
    labels = features.groupby("experiment_id")["labels"].first()
    for eid in b["train_experiments"] + b["calibration_experiments"]:
        assert labels[eid] == "normal"


def test_clearly_abnormal_windows_score_above_the_threshold(anomaly_result, features):
    b = anomaly_result.bundle
    normal = features[(features["labels"] == "normal") & (features["phase"] == "weld")].head(30)
    odd = normal.copy()
    for c in feature_columns(odd):                  # every feature far outside the training range:
        odd[c] = odd[c].abs() * 1e3 + 10.0          # (changing only a few of ~170 features is
                                                    # diluted by the random splits of the forest)
    scored_odd = score_windows(b, odd)
    assert (scored_odd["anomaly_score"] > b["threshold"]).all()
    assert scored_odd["anomaly_flag"].all()


def test_score_windows_validates_columns(anomaly_result, features):
    b = anomaly_result.bundle
    with pytest.raises(KeyError, match="lacks"):
        score_windows(b, features.drop(columns=["td_rms"]))


def test_saved_bundle_reloads_and_scores_identically(anomaly_result, features):
    b2 = joblib.load(anomaly_result.model_path)
    d = features.head(20)
    np.testing.assert_allclose(score_windows(b2, d)["anomaly_score"],
                               score_windows(anomaly_result.bundle, d)["anomaly_score"])


def test_refuses_when_too_few_normal_welds(features, synth_project):
    cfg = synth_project.copy()
    cfg.split.min_normal_experiments_for_anomaly = 50
    with pytest.raises(InsufficientDataError, match="not supported"):
        train_anomaly_detector(cfg, features, save=False)


def test_anomaly_detection_works_with_only_normal_and_unlabelled_data(features, synth_project):
    d = features[features["labels"].isin(["normal", ""])].copy()
    r = train_anomaly_detector(synth_project.copy(), d, save=False)
    assert r.payload["defect_monitoring"]["window_event"]["n_positive"] == 0
    assert not r.scored_test.empty
