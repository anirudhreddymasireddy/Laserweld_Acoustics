"""Laser power from sound (software test on artificial features and synthetic recordings)."""

import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.inference import analyse_recording
from src.power_model import evaluate_power_logo, predict_power, train_power_model
from src.training_common import InsufficientDataError

pytestmark = pytest.mark.slow


def frame(levels=(250, 300, 400, 500), groups_per_level=3, n_rec=3, n_win=7, seed=0,
          single_group_level=None):
    """Windows whose feature td_a tracks the power; td_b is noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in levels:
        n_groups = 1 if p == single_group_level else groups_per_level
        for g in range(n_groups):
            for r in range(n_rec):
                for w in range(n_win):
                    rows.append({"experiment_id": f"E{p}_{g}_{r}", "group_id": f"EXP-{g}@{p}W",
                                 "labels": "normal", "phase": "weld", "excluded": False,
                                 "laser_power_w": float(p), "sample_rate_hz": 51200.0,
                                 "is_synthetic": True, "window_index": w,
                                 "td_a": p / 100 + rng.normal(0, 0.1), "td_b": rng.normal(0, 1)})
    return pd.DataFrame(rows)


@pytest.fixture
def cfg(tmp_path):
    c = Config()
    c.paths.root = tmp_path
    c.random_forest.n_estimators = 40
    return c


def test_leave_one_group_out_on_separable_data(cfg):
    ev = evaluate_power_logo(cfg, frame())
    o = ev["overall"]
    assert o["n_groups"] == 12 and o["n_unseen_level_folds"] == 0
    assert o["mae_w_seen_levels"] < 25 and o["level_accuracy_seen_levels"] > 0.9
    assert set(ev["per_group"]["true_power_w"]) == {250.0, 300.0, 400.0, 500.0}
    md = (cfg.paths.reports / "power_model_evaluation.md").read_text()
    assert "session instead of the power" in md and "SYNTHETIC" in md
    assert (cfg.paths.reports / "power_model_evaluation.csv").exists()


def test_a_power_with_a_single_group_is_flagged_as_unfair(cfg):
    ev = evaluate_power_logo(cfg, frame(single_group_level=250), save=False)
    g = ev["per_group"]
    assert ev["overall"]["n_unseen_level_folds"] == 1
    assert not g.loc[g["true_power_w"] == 250.0, "level_seen_in_training"].iloc[0]
    # a tree model never predicts below the lowest power it was trained on
    assert g.loc[g["true_power_w"] == 250.0, "median_estimate_w"].iloc[0] >= 300.0 - 1e-6


def test_train_and_predict(cfg):
    b = train_power_model(cfg, frame())
    assert b["kind"] == "power" and b["levels_w"] == [250.0, 300.0, 400.0, 500.0]
    assert (cfg.paths.models / "power_rf.joblib").exists() and len(b["train_groups"]) == 12
    test = frame(seed=3).groupby("laser_power_w").head(5)
    est = predict_power(b, test)
    assert np.abs(est - test["laser_power_w"].to_numpy()).mean() < 25
    assert est.min() >= 250 - 1e-6 and est.max() <= 500 + 1e-6      # stays inside the range
    with pytest.raises(KeyError):
        predict_power(b, test.drop(columns=["td_a"]))


def test_clear_errors(cfg):
    with pytest.raises(InsufficientDataError, match="two or more laser powers"):
        evaluate_power_logo(cfg, frame(levels=(500,)))
    with pytest.raises(InsufficientDataError, match="known laser power"):
        evaluate_power_logo(cfg, frame().assign(laser_power_w=np.nan))
    with pytest.raises(InsufficientDataError, match="three independent groups"):
        evaluate_power_logo(cfg, frame(levels=(300, 500), groups_per_level=1))


def test_power_verdict_through_inference(features, synth_project, capsys):
    import main as cli
    cfg = synth_project.copy()
    b = train_power_model(cfg, features)
    rec = synth_project.paths.raw / "SYNTH_N003.wav"
    res = analyse_recording(rec, [b["path"]], cfg)
    v = [x for x in res.model_verdicts() if x["kind"] == "power"][0]
    assert v["model"] == "power_rf" and min(b["levels_w"]) <= v["estimate_w"] <= max(b["levels_w"])
    assert v["low_w"] <= v["estimate_w"] <= v["high_w"]
    assert "power_rf: about" in "\n".join(res.summary_lines())
    rc = cli.main(["infer", str(rec), "--root", str(cfg.paths.root), "--models", b["path"],
                   "--true-power", "500"])
    out = capsys.readouterr().out
    assert rc == 0 and "True power: 500 W" in out and "error" in out
