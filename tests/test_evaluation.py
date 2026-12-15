"""Metrics on tiny hand-computed examples."""

import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    aggregate_by_experiment,
    binary_defect_metrics,
    build_comparison,
    classification_metrics,
    df_to_markdown,
    detection_latency,
    per_class_error_rates,
    save_json,
    to_jsonable,
    write_comparison,
    write_model_report,
)


def test_classification_metrics_hand_computed():
    yt = ["a", "a", "b", "b"]
    yp = ["a", "b", "b", "b"]
    proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.1, 0.9]])
    m = classification_metrics(yt, yp, ["a", "b"], proba)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["confusion_matrix"] == [[1, 1], [0, 2]]
    assert m["error_rates"]["a"]["fnr"] == pytest.approx(0.5)      # one 'a' missed
    assert m["error_rates"]["a"]["fpr"] == pytest.approx(0.0)
    assert m["error_rates"]["b"]["fpr"] == pytest.approx(0.5)
    assert m["per_class"]["a"]["precision"] == pytest.approx(1.0)
    assert m["per_class"]["a"]["recall"] == pytest.approx(0.5)
    assert m["recall_macro"] == pytest.approx(0.75)
    assert m["roc_auc_macro_ovr"] == pytest.approx(1.0)            # scores rank perfectly
    assert m["pr_auc_macro_ovr"] == pytest.approx(1.0)
    assert "classification_report" in m


def test_auc_is_nan_when_only_one_class_is_present():
    m = classification_metrics(["a", "a"], ["a", "a"], ["a", "b"], np.array([[1, 0], [1, 0]]))
    assert np.isnan(m["roc_auc_macro_ovr"]) and m["accuracy"] == 1.0


def test_wrong_proba_shape_rejected():
    with pytest.raises(ValueError):
        classification_metrics(["a", "b"], ["a", "b"], ["a", "b"], np.ones((2, 3)))
    with pytest.raises(ValueError):
        classification_metrics([], [], ["a", "b"])


def test_error_rates_from_confusion_matrix():
    cm = np.array([[8, 2], [1, 9]])
    r = per_class_error_rates(cm, ["x", "y"])
    assert r["x"]["fnr"] == pytest.approx(0.2) and r["x"]["fpr"] == pytest.approx(0.1)


def test_binary_defect_metrics_false_negatives_are_reported():
    truth = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
    pred = np.array([1, 1, 0, 0, 1, 0, 0, 0], dtype=bool)
    score = np.array([.9, .8, .4, .3, .6, .2, .1, .05])
    m = binary_defect_metrics(truth, pred, score)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 2, 3)
    assert m["fnr"] == pytest.approx(0.5) and m["fpr"] == pytest.approx(0.25)
    assert m["recall"] == pytest.approx(0.5) and m["precision"] == pytest.approx(2 / 3)
    assert 0.5 < m["roc_auc"] <= 1 and 0.5 < m["pr_auc"] <= 1
    only_normal = binary_defect_metrics(np.zeros(5, bool), np.zeros(5, bool), np.arange(5))
    assert np.isnan(only_normal["roc_auc"]) and np.isnan(only_normal["recall"])


def test_aggregate_by_experiment_averages_window_probabilities():
    df = pd.DataFrame({"experiment_id": ["e1"] * 3 + ["e2"] * 2,
                       "y_true": ["a"] * 3 + ["b"] * 2})
    proba = np.array([[.9, .1], [.6, .4], [.4, .6], [.2, .8], [.3, .7]])
    w = aggregate_by_experiment(df, proba, ["a", "b"]).set_index("experiment_id")
    assert w.loc["e1", "y_pred"] == "a" and w.loc["e2", "y_pred"] == "b"
    assert w.loc["e1", "n_windows"] == 3 and w.loc["e1", "a"] == pytest.approx(0.633, abs=1e-3)


def _lat_df():
    rows = []
    for eid, onset, normal, flagged_from in (("D1", 2.0, False, 3.0), ("D2", 2.0, False, None),
                                              ("N1", np.nan, True, 1.0), ("N2", np.nan, True, None)):
        for k in range(8):
            start = k * 0.5
            end = start + 0.5
            flag = flagged_from is not None and start >= flagged_from
            rows.append({"experiment_id": eid, "start_s": start, "end_s": end, "flag": flag,
                         "defect_onset_s": onset, "is_normal": normal})
    return pd.DataFrame(rows)


def test_detection_latency_and_false_alarms():
    lat = detection_latency(_lat_df(), "flag")
    assert lat["n_defective_timed"] == 2 and lat["n_defective_detected"] == 1
    assert lat["detection_rate"] == pytest.approx(0.5)
    # first flagged window starts at 3.0 s -> ends 3.5 s; onset 2.0 s -> latency 1.5 s
    assert lat["median_latency_s"] == pytest.approx(1.5)
    assert lat["n_normal"] == 2 and lat["normal_welds_with_alarm"] == 1
    assert lat["normal_weld_false_alarm_rate"] == pytest.approx(0.5)


def test_flags_before_the_onset_are_not_counted_as_detection():
    df = _lat_df()
    df.loc[(df["experiment_id"] == "D2") & (df["start_s"] == 0.5), "flag"] = True   # early flag
    lat = detection_latency(df, "flag")
    d2 = [r for r in lat["per_experiment"] if r["experiment_id"] == "D2"][0]
    assert not d2["detected"] and d2["early_flag_windows"] == 1


def test_detection_latency_with_no_timed_defects():
    df = _lat_df()
    df["defect_onset_s"] = np.nan
    df["is_normal"] = True
    lat = detection_latency(df, "flag")
    assert lat["n_defective_timed"] == 0 and np.isnan(lat["detection_rate"])


def test_json_helpers_handle_numpy_and_nan(tmp_path):
    obj = {"a": np.float64(1.5), "b": np.array([1, 2]), "c": float("nan"), "d": np.int64(3),
           "e": {"x": np.bool_(True)}, "f": float("inf")}
    j = to_jsonable(obj)
    assert j == {"a": 1.5, "b": [1, 2], "c": None, "d": 3, "e": {"x": True}, "f": None}
    p = save_json(obj, tmp_path / "x" / "o.json")
    assert json.loads(p.read_text())["c"] is None


def test_markdown_table_and_comparison(tmp_path):
    md = df_to_markdown(pd.DataFrame({"m": ["a"], "v": [0.12345], "n": [float("nan")]}))
    assert "| m | v | n |" in md and "0.123" in md and "n/a" in md
    for name, f1 in (("m1", 0.5), ("m2", 0.7)):
        payload = {"model": name, "is_synthetic": True,
                   "summary": [{"model": name, "level": "window", "f1_macro": f1}],
                   "window_level": {"classes": ["a", "b"], "confusion_matrix": [[1, 0], [0, 1]],
                                    "accuracy": 1.0, "classification_report": "r"}}
        write_model_report(name, payload, tmp_path, is_synthetic=True)
    assert (tmp_path / "m1_report.md").read_text().count("SYNTHETIC DATA") == 1
    df, csv, md_path = write_comparison(tmp_path)
    assert sorted(df["model"]) == ["m1", "m2"] and csv.exists()
    assert "SYNTHETIC DATA" in md_path.read_text()
    assert len(build_comparison(tmp_path)) == 2
