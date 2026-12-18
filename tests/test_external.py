"""Final training on all data and evaluation on a separate test folder (synthetic, software test)."""

import joblib
import pandas as pd
import pytest

from src.external_test import evaluate_test_folder, independence_report
from src.final_training import final_training_table, train_final
from src.labelling import LabelRules
from src.synthetic_data import SyntheticSpec, generate_synthetic_dataset
from src.training_common import InsufficientDataError
from tests.conftest import TEST_FS

pytestmark = pytest.mark.slow

# synthetic file names are SYNTH_N001 / SYNTH_P001 / SYNTH_I001: the single letter is the class
RULES = LabelRules(keywords={"normal": ["n"], "porosity": ["p"], "incomplete_penetration": ["i"]},
                   group_patterns=[])


def test_independence_report():
    b_ok = {"name": "m1", "train_groups": ["G1", "G2"]}
    b_cal = {"name": "m2", "train_groups": ["G1"], "calibration_groups": ["G3"]}
    b_old = {"name": "m3"}
    rep = independence_report(["G3", "G4"], [b_ok, b_cal, b_old])
    assert rep["m1"]["checked"] and rep["m1"]["overlap"] == []
    assert rep["m2"]["overlap"] == ["G3"]                            # calibration counts too
    assert rep["m3"]["checked"] is False and "cannot be checked" in rep["m3"]["note"]


def test_final_training_uses_every_group(features, synth_project):
    cfg = synth_project.copy()
    b = train_final("decision_tree", cfg, features)
    assert b["final"] and b["test_experiments"] == []
    assert set(b["classes"]) == {"normal", "porosity", "incomplete_penetration"}
    usable = features[(features["phase"] == "weld") & (features["labels"] != "")
                      & ~features["excluded"]]
    assert set(b["train_groups"]) == set(usable["group_id"].astype(str))
    saved = joblib.load(cfg.paths.models / "decision_tree_final.joblib")
    assert saved["name"] == "decision_tree_final" and "separate test set" in saved["notice"]
    assert (cfg.paths.reports / "decision_tree_final_training.md").exists()


def test_final_training_drops_classes_with_one_group_and_refuses_single_class(features,
                                                                                synth_project):
    cfg = synth_project.copy()
    d = features.copy()
    one = d.loc[d["labels"] == "porosity", "experiment_id"].unique()[0]
    d = d[(d["labels"] != "porosity") | (d["experiment_id"] == one)]
    t = final_training_table(d, cfg)
    assert "porosity" not in set(t["y_label"]) and "porosity" in t.attrs["dropped_classes"]
    with pytest.raises(InsufficientDataError, match=">= 2 classes"):
        final_training_table(features[features["labels"].isin(["normal", ""])], cfg)


@pytest.fixture(scope="module")
def final_model(features, synth_project):
    return train_final("decision_tree", synth_project.copy(), features)


def test_evaluate_on_a_separate_folder(final_model, synth_project, tmp_path):
    root = tmp_path / "ext"
    generate_synthetic_dataset(root, SyntheticSpec(
        n_normal=3, n_porosity=2, n_incomplete_penetration=2, n_unlabelled=1,
        sample_rate_hz=TEST_FS, duration_s=5.5, seed=99))
    raw = root / "data" / "raw"
    for f in raw.glob("SYNTH_*.wav"):                              # new names: new experiments
        f.rename(raw / f.name.replace("SYNTH_", "TEST_"))
    res = evaluate_test_folder(raw, [final_model["path"]], synth_project, RULES,
                               out_dir=tmp_path / "out")
    ind = res["independence"]["decision_tree_final"]
    assert ind["checked"] and ind["overlap"] == []
    m = res["metrics"]["decision_tree_final"]
    assert m["window_level"]["n_samples"] > 0 and 0 <= m["window_level"]["accuracy"] <= 1
    assert m["recording_level"]["n_samples"] == 7                 # the unlabelled file is not scored
    assert "not_normal_window" in m and m["per_power"]
    assert set(res["summary"]["level"]) >= {"window", "recording", "window (not-normal)"}
    assert res["summary"]["independent"].all()
    for f in ("predictions.csv", "summary.csv", "summary.md", "metrics.json"):
        assert (tmp_path / "out" / f).exists()
    md = (tmp_path / "out" / "summary.md").read_text()
    assert "SYNTHETIC" in md and "no overlap" in md
    pred = pd.read_csv(tmp_path / "out" / "predictions.csv")
    assert "decision_tree_final_pred" in pred and not any(c.startswith("td_") for c in pred)


def test_test_folder_that_overlaps_the_training_data_is_flagged(final_model, synth_project,
                                                                tmp_path):
    res = evaluate_test_folder(synth_project.paths.raw, [final_model["path"]], synth_project,
                               RULES, out_dir=tmp_path / "out")
    ind = res["independence"]["decision_tree_final"]
    assert ind["checked"] and len(ind["overlap"]) >= 10
    assert not res["summary"]["independent"].any()
    assert "(check)" in (tmp_path / "out" / "summary.md").read_text()


def test_clear_errors(final_model, synth_project, tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluate_test_folder(tmp_path / "missing", [final_model["path"]], synth_project, RULES)
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="no audio"):
        evaluate_test_folder(tmp_path / "empty", [final_model["path"]], synth_project, RULES)
    with pytest.raises(ValueError, match="no models"):
        evaluate_test_folder(synth_project.paths.raw, [], synth_project, RULES)
