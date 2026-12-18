"""Dataset assessment, leakage prevention, class imbalance and tree-model training."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.feature_extraction import feature_columns
from src.training_common import (
    InsufficientDataError,
    assert_no_leakage,
    assess_dataset,
    experiment_table,
    grouped_split,
    make_group_cv,
    prepare_supervised_table,
    resolve_single_label,
    run_supervised_sklearn,
)
from tests.conftest import fast_config

pytestmark = pytest.mark.slow


def labelled(features, cfg):
    t, classes = prepare_supervised_table(features, cfg)
    return t, classes


# ------------------------------------------------------------- assessment
def test_assessment_of_the_synthetic_dataset(features, synth_project):
    a = assess_dataset(features, synth_project)
    assert a.is_synthetic_only and a.n_real == 0
    assert a.experiments_per_class == {"incomplete_penetration": 4, "normal": 8, "porosity": 4}
    assert a.n_unlabelled == 2
    assert a.supervised_ok and a.anomaly_ok
    assert set(a.eligible_classes) == {"normal", "porosity", "incomplete_penetration"}
    md = a.to_markdown()
    assert "SYNTHETIC DATA" in md and "SUPPORTED" in md and "held-out" in md


def test_only_normal_welds_refuse_supervised_training(features, synth_project):
    d = features.copy()
    d["labels"] = "normal"
    a = assess_dataset(d, synth_project)
    assert not a.supervised_ok
    assert any("at least" in b or "only normal" in b for b in a.supervised_blockers)
    with pytest.raises(InsufficientDataError, match="not supported"):
        prepare_supervised_table(d, synth_project)
    from src import train_decision_tree
    with pytest.raises(InsufficientDataError):
        train_decision_tree.train(synth_project, d, save=False)


def test_unlabelled_dataset_supports_neither(features, synth_project):
    d = features.copy()
    d["labels"] = ""
    a = assess_dataset(d, synth_project)
    assert not a.supervised_ok and not a.anomaly_ok
    assert any("no labelled welds" in b for b in a.supervised_blockers)


def test_classes_with_too_few_welds_are_excluded_not_hidden(features, synth_project):
    d = features.copy()
    keep = d["experiment_id"].isin(
        d.loc[d["labels"] == "porosity", "experiment_id"].unique()[:2])    # only 2 porosity welds
    d = d[(d["labels"] != "porosity") | keep]
    a = assess_dataset(d, synth_project)
    assert "porosity" in a.excluded_classes and "porosity" not in a.eligible_classes
    assert a.supervised_ok                                     # normal + incomplete_penetration remain
    t, classes = prepare_supervised_table(d, synth_project)
    assert "porosity" not in set(t["y_label"]) and "porosity" not in classes


def test_class_imbalance_is_flagged(features, synth_project):
    d = features.copy()
    big = d[d["labels"] == "normal"]
    d = pd.concat([d, big.assign(experiment_id=big["experiment_id"] + "_dup1"),
                   big.assign(experiment_id=big["experiment_id"] + "_dup2")])
    a = assess_dataset(d, synth_project)
    assert a.imbalance_ratio > 3
    assert any("imbalance" in n for n in a.notes)


def test_mixing_real_and_synthetic_is_blocked(features, synth_project):
    d = features.copy()
    ids = d["experiment_id"].unique()
    d.loc[d["experiment_id"].isin(ids[:5]), "is_synthetic"] = False
    a = assess_dataset(d, synth_project)
    assert not a.supervised_ok and any("mixed" in b for b in a.supervised_blockers)
    cfg = synth_project.copy()
    cfg.split.allow_mixed_synthetic = True
    assert assess_dataset(d, cfg).supervised_ok


def test_mixed_sampling_rates_are_blocked(features, synth_project):
    d = features.copy()
    ids = d["experiment_id"].unique()
    d.loc[d["experiment_id"].isin(ids[:4]), "sample_rate_hz"] = 45_000.0
    a = assess_dataset(d, synth_project)
    assert not a.supervised_ok and any("sampling rates" in b for b in a.supervised_blockers)


def test_multilabel_policy():
    assert resolve_single_label("porosity;crack", "exclude") is None
    assert resolve_single_label("porosity;crack", "first") == "porosity"
    assert resolve_single_label("crack", "exclude") == "crack"
    assert resolve_single_label("", "first") is None


def test_multilabel_weld_is_excluded_from_single_label_training(features, synth_project):
    d = features.copy()
    victim = d.loc[d["labels"] == "porosity", "experiment_id"].iloc[0]
    d.loc[d["experiment_id"] == victim, "labels"] = "porosity;crack"
    exp = experiment_table(d, synth_project).set_index("group_id")    # one recording = one group here
    assert exp.loc[victim, "n_labels"] == 2 and pd.isna(exp.loc[victim, "y_label"])
    t, _ = prepare_supervised_table(d, synth_project)
    assert victim not in set(t["experiment_id"])


# ----------------------------------------------------------------- splits
@pytest.mark.parametrize("seed", [0, 1, 2, 42])
def test_grouped_split_never_shares_an_experiment(features, synth_project, seed):
    cfg = synth_project.copy()
    cfg.split.seed = seed
    table, classes = labelled(features, cfg)
    sp = grouped_split(table, cfg, need_val=True)
    ids = {k: set(v) for k, v in sp.ids().items()}
    assert not (ids["train"] & ids["test"]) and not (ids["train"] & ids["val"])
    assert not (ids["val"] & ids["test"])
    assert len(sp.train) + len(sp.val) + len(sp.test) == len(table)     # nothing lost or duplicated
    for part in (sp.train, sp.val, sp.test):
        assert set(part["y_label"]) <= set(classes)
    assert set(sp.train["y_label"]) == set(classes) and set(sp.test["y_label"]) == set(classes)
    # every window of an experiment lives in exactly one partition
    for eid in table["experiment_id"].unique():
        n_parts = sum(eid in v for v in ids.values())
        assert n_parts == 1
    assert_no_leakage(sp.train, sp.val, sp.test)


def test_split_is_reproducible_and_seed_dependent(features, synth_project):
    table, _ = labelled(features, synth_project)
    a = grouped_split(table, synth_project).ids()
    b = grouped_split(table, synth_project).ids()
    assert a == b
    different = 0
    for seed in (7, 8, 9):                # a different seed should (almost surely) re-shuffle
        other = synth_project.copy()
        other.split.seed = seed
        different += grouped_split(table, other).ids() != a
    assert different >= 1


def test_assert_no_leakage_detects_overlap(features):
    a = features[features["experiment_id"] == features["experiment_id"].iloc[0]]
    with pytest.raises(AssertionError, match="LEAKAGE"):
        assert_no_leakage(a.iloc[:5], a.iloc[5:10])
    b = features[features["experiment_id"] != features["experiment_id"].iloc[0]]
    assert_no_leakage(a, b)


def test_split_refuses_single_weld_class(features, synth_project):
    table, _ = labelled(features, synth_project)
    t = table.copy()
    keep = t.loc[t["y_label"] == "porosity", "experiment_id"].unique()[0]
    t = t[(t["y_label"] != "porosity") | (t["experiment_id"] == keep)]
    with pytest.raises(InsufficientDataError, match="porosity"):
        grouped_split(t, synth_project)


def test_group_cv_folds_are_group_disjoint(features, synth_project):
    table, _ = labelled(features, synth_project)
    sp = grouped_split(table, synth_project)
    train = sp.train.reset_index(drop=True)
    folds = make_group_cv(train, synth_project)
    assert folds is not None and len(folds) >= 2
    for tr, va in folds:
        assert not (set(train.loc[tr, "experiment_id"]) & set(train.loc[va, "experiment_id"]))


# ------------------------------------------------------------ model training
def _check_result(res, cfg, name):
    p = res.payload
    assert res.model_path is not None and res.model_path.exists()
    assert (cfg.paths.reports / f"{name}_metrics.json").exists()
    assert (cfg.paths.reports / f"{name}_report.md").exists()
    assert (cfg.paths.reports / f"{name}_test_predictions.csv").exists()
    assert (cfg.paths.figures / f"{name}_confusion_window.png").exists()
    for level in ("window_level", "weld_level"):
        m = p[level]
        for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
            assert 0.0 <= m[k] <= 1.0
        assert np.array(m["confusion_matrix"]).sum() == m["n_samples"]
    assert p["window_level"]["n_samples"] == len(res.split.test)
    assert p["weld_level"]["n_samples"] == p["n_test_welds"]
    assert p["is_synthetic"] is True
    assert "defect_monitoring" in p and "detection_latency" in p
    ids = {k: set(v) for k, v in p["split"].items()}
    assert not (ids["train"] & ids["test"])
    loaded = json.loads((cfg.paths.reports / f"{name}_metrics.json").read_text())
    assert loaded["model"] == name
    bundle = joblib.load(res.model_path)
    X = res.split.test[bundle["feature_columns"]]
    proba = bundle["pipeline"].predict_proba(X)
    assert proba.shape == (len(X), len(bundle["classes"]))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert bundle["is_synthetic"] and "EXPERIMENTAL" in bundle["notice"]


def test_decision_tree_trains_and_reports(features, synth_project):
    from src import train_decision_tree as dt
    cfg = synth_project.copy()
    cfg.decision_tree.max_depth = 3
    res = dt.train(cfg, features)
    _check_result(res, cfg, "decision_tree")
    clf = res.pipeline.named_steps["clf"]
    assert clf.get_depth() <= 3 and clf.class_weight == "balanced"
    assert (cfg.paths.figures / "decision_tree_tree.png").exists()
    assert (cfg.paths.reports / "decision_tree_rules.txt").read_text().strip()
    imp = pd.read_csv(cfg.paths.reports / "decision_tree_feature_importance.csv")
    assert imp["importance"].sum() == pytest.approx(1.0, abs=1e-6)
    assert {"feature", "importance", "group"} <= set(imp.columns)


def test_normalisation_is_fitted_on_training_data_only(features, synth_project):
    from src import train_decision_tree as dt
    res = dt.train(synth_project.copy(), features, save=False)
    imp = res.pipeline.named_steps["imputer"]
    train_X = res.split.train[res.feature_columns].to_numpy(dtype=float)
    all_X = features[res.feature_columns].to_numpy(dtype=float)
    np.testing.assert_allclose(imp.statistics_, np.nanmedian(train_X, axis=0), rtol=1e-9, atol=1e-12)
    assert not np.allclose(np.nanmedian(all_X, axis=0), imp.statistics_)    # test welds not used


def test_random_forest_trains_with_oob(features, synth_project):
    from src import train_random_forest as rf
    cfg = synth_project.copy()
    res = rf.train(cfg, features, tune=False)
    _check_result(res, cfg, "random_forest")
    clf = res.pipeline.named_steps["clf"]
    assert clf.n_estimators == cfg.random_forest.n_estimators
    assert 0.0 <= res.payload["oob_accuracy"] <= 1.0
    assert "optimistic" in res.payload["oob_note"]
    assert not res.tuned


def test_random_forest_group_aware_tuning(features, synth_project):
    from src import train_random_forest as rf
    cfg = synth_project.copy()
    cfg.split.cv_folds = 2
    cfg.random_forest.n_estimators = 30
    cfg.random_forest.param_grid = {"clf__max_depth": [3, None], "clf__min_samples_leaf": [1, 5]}
    res = rf.train(cfg, features, tune=True, save=False)
    assert res.tuned and set(res.best_params) == {"clf__max_depth", "clf__min_samples_leaf"}
    assert (cfg.paths.reports / "random_forest_tuning_cv.csv").exists()


def test_xgboost_trains(features, synth_project):
    pytest.importorskip("xgboost")
    from src import train_xgboost as xg
    cfg = synth_project.copy()
    res = xg.train(cfg, features, tune=False)
    _check_result(res, cfg, "xgboost")
    clf = res.pipeline.named_steps["clf"]
    assert clf.get_params()["learning_rate"] == cfg.xgboost.learning_rate
    assert clf.get_params()["max_depth"] == cfg.xgboost.max_depth
    assert clf.get_params()["subsample"] == cfg.xgboost.subsample


def test_xgboost_tuning_runs(features, synth_project):
    pytest.importorskip("xgboost")
    from src import train_xgboost as xg
    cfg = synth_project.copy()
    cfg.split.cv_folds = 2
    cfg.xgboost.param_grid = {"clf__max_depth": [2, 3], "clf__n_estimators": [20]}
    res = xg.train(cfg, features, tune=True, save=False)
    assert res.tuned and "clf__max_depth" in res.best_params


def test_feature_group_comparison_covers_mel_and_linear(features, synth_project):
    from src import train_random_forest as rf
    cfg = synth_project.copy()
    cfg.random_forest.n_estimators = 30
    cfg.split.cv_folds = 2
    out = rf.compare_feature_groups(cfg, features, groups={"mfcc (Mel)": ["mfcc"],
                                                           "lfcc (linear)": ["lfcc"]})
    assert set(out["feature_set"]) == {"mfcc (Mel)", "lfcc (linear)"}
    assert out["cv_f1_macro_mean"].between(0, 1).all()
    assert (cfg.paths.reports / "feature_group_comparison.csv").exists()


def test_features_are_never_selected_by_label_columns(features, synth_project):
    res_cols = feature_columns(features)
    assert not any(c in res_cols for c in ("labels", "y_label", "experiment_id", "start_s"))


def test_training_on_a_fresh_config_object_does_not_touch_the_test_welds(features, synth_project):
    from sklearn.tree import DecisionTreeClassifier
    cfg = fast_config(synth_project.paths.root)
    res = run_supervised_sklearn("probe_tree", DecisionTreeClassifier(max_depth=2, random_state=0),
                                 cfg, features, save=False)
    train_ids = set(res.split.train["experiment_id"])
    test_ids = set(res.split.test["experiment_id"])
    assert train_ids and test_ids and not (train_ids & test_ids)
    assert isinstance(cfg, Config)


def test_too_few_failure_groups_points_to_power_cv(features, synth_project):
    """Like the first real dataset: plenty of normal groups, failure classes with too few."""
    d = features[features["labels"] != "incomplete_penetration"].copy()
    keep = d.loc[d["labels"] == "porosity", "experiment_id"].unique()[:2]
    d = d[(d["labels"] != "porosity") | d["experiment_id"].isin(keep)]
    a = assess_dataset(d, synth_project)
    assert a.eligible_classes == ["normal"] and not a.supervised_ok
    text = " ".join(a.supervised_blockers)
    assert "power-cv" in text and "porosity" in text and "only normal welds are available" not in text
    assert "porosity" in a.power_table                 # shown even though it is not eligible
