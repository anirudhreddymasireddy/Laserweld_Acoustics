"""Final training on all data and evaluation on a separate test folder (synthetic, software test)."""

import joblib
import pandas as pd
import pytest

from src.external_test import evaluate_test_folder
from src.final_training import final_training_table, train_final
from src.labelling import LabelRules
from src.synthetic_data import SyntheticSpec, generate_synthetic_dataset
from src.training_common import InsufficientDataError
from tests.conftest import TEST_FS

pytestmark = pytest.mark.slow

# synthetic file names are SYNTH_N001 / SYNTH_P001 / SYNTH_I001: the single letter is the class
RULES = LabelRules(keywords={"normal": ["n"], "porosity": ["p"], "incomplete_penetration": ["i"]},
                   group_patterns=[])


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


@pytest.fixture
def unnamed_test_folder(tmp_path):
    """Test files whose names say nothing about the condition, plus the true labels."""
    root = tmp_path / "ext2"
    meta = generate_synthetic_dataset(root, SyntheticSpec(
        n_normal=3, n_porosity=2, n_incomplete_penetration=2, n_unlabelled=0,
        sample_rate_hz=TEST_FS, duration_s=5.5, seed=7))
    raw = root / "data" / "raw"
    truth = {}
    for i, r in enumerate(meta.itertuples(index=False)):
        new = f"recording_{i + 1:02d}.wav"
        (raw / r.filename).rename(raw / new)
        truth[new] = r.labels
    return raw, truth


def test_labels_file_template_and_ranking(final_model, synth_project, unnamed_test_folder,
                                          tmp_path):
    from src.external_test import write_label_template
    raw, truth = unnamed_test_folder
    tpl = write_label_template(raw, tmp_path / "tpl.csv", RULES)
    t = pd.read_csv(tpl, keep_default_na=False)
    assert list(t.columns) == ["filename", "labels", "laser_power_w", "group_id", "notes"]
    assert (t["labels"] == "").all() and len(t) == 7                 # names carry no condition
    t["labels"] = t["filename"].map(truth)
    t.to_csv(tmp_path / "labels.csv", index=False)
    res = evaluate_test_folder(raw, [final_model["path"]], synth_project, RULES,
                               out_dir=tmp_path / "out", labels_csv=tmp_path / "labels.csv")
    m = res["metrics"]["decision_tree_final"]
    assert m["recording_level"]["n_samples"] == 7
    rank = res["ranking"]["table"]
    assert rank[0]["model"] == "decision_tree_final" and rank[0]["n_recordings"] == 7
    assert 0 <= rank[0]["n_correct"] <= 7 and rank[0]["ci95_low"] <= rank[0]["ci95_high"]
    assert "Best on this test set" in res["ranking"]["conclusion"]
    assert (tmp_path / "out" / "ranking.csv").exists()
    assert "Which model did best" in (tmp_path / "out" / "summary.md").read_text()


def test_labels_file_rejects_typos_and_unknown_files(final_model, synth_project,
                                                     unnamed_test_folder, tmp_path):
    raw, truth = unnamed_test_folder
    bad = pd.DataFrame({"filename": list(truth), "labels": ["overlin"] + list(truth.values())[1:]})
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="unknown label"):
        evaluate_test_folder(raw, [final_model["path"]], synth_project, RULES,
                             labels_csv=tmp_path / "bad.csv")
    pd.DataFrame({"filename": ["nope.wav"], "labels": ["normal"]}).to_csv(tmp_path / "x.csv",
                                                                          index=False)
    with pytest.raises(ValueError, match="not found"):
        evaluate_test_folder(raw, [final_model["path"]], synth_project, RULES,
                             labels_csv=tmp_path / "x.csv")
