"""Leave-one-power-out evaluation on a small artificial feature table (software test only)."""

import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.power_cv import leave_one_power_out
from src.training_common import InsufficientDataError


def frame(powers=(300, 400, 500), classes=("normal", "overline"), only_at=None,
          n_rec=4, n_win=7, seed=0):
    """Windows whose feature td_a separates the classes at every power. ``only_at`` maps a class
    to the single power where it occurs."""
    rng = np.random.default_rng(seed)
    rows = []
    for power in powers:
        for label in classes:
            if only_at and label in only_at and power != only_at[label]:
                continue
            for rec in range(n_rec):
                for w in range(n_win):
                    rows.append({
                        "experiment_id": f"{label}_{power}_{rec}",
                        "group_id": f"EXP-{label}@{power}W", "labels": label, "phase": "weld",
                        "excluded": False, "laser_power_w": float(power),
                        "start_s": 0.25 * w, "end_s": 0.25 * w + 0.5, "window_index": w,
                        "defect_onset_s": np.nan, "is_synthetic": True,
                        "sample_rate_hz": 51200.0,
                        "td_a": rng.normal(3.0 * (label != "normal") + power / 1000, 0.5),
                        "td_b": rng.normal(0, 1)})
    return pd.DataFrame(rows)


@pytest.fixture
def cfg(tmp_path):
    c = Config()
    c.paths.root = tmp_path
    c.random_forest.n_estimators = 30
    return c


def test_each_power_is_held_out_in_turn(cfg):
    res = leave_one_power_out(cfg, frame())
    t = res["table"]
    assert list(t["held_out_power_w"].iloc[:3]) == [300.0, 400.0, 500.0]
    assert np.isnan(t["held_out_power_w"].iloc[3])                      # pooled row
    assert (t["window_accuracy"] > 0.85).all()                          # classes are well separated
    assert (t["n_test_recordings"].iloc[:3] == 8).all() and (t["n_test_groups"].iloc[:3] == 2).all()
    assert {"recall_normal", "recall_overline", "recall_not_normal", "fnr_not_normal"} <= set(t.columns)
    assert res["classes"] == ["normal", "overline"] and res["skipped"] == []
    assert (cfg.paths.reports / "leave_one_power_out_random_forest.csv").exists()
    md = (cfg.paths.reports / "leave_one_power_out_random_forest.md").read_text()
    assert "SYNTHETIC" in md and "EXPERIMENTAL" in md and "process conditions" in md


def test_training_never_sees_the_held_out_power(cfg, monkeypatch):
    seen = []
    import src.power_cv as pc
    real = pc.build_pipeline

    def spy(est, c, n):
        pipe = real(est, c, n)
        orig_fit = pipe.fit

        def fit(X, y, **kw):
            seen.append(set(X.index))
            return orig_fit(X, y, **kw)
        pipe.fit = fit
        return pipe

    monkeypatch.setattr(pc, "build_pipeline", spy)
    f = frame()
    leave_one_power_out(cfg, f)
    by_power = {p: set(f.index[f["laser_power_w"] == p]) for p in (300.0, 400.0, 500.0)}
    for train_idx, held in zip(seen, (300.0, 400.0, 500.0)):
        assert not (train_idx & by_power[held])
        assert train_idx == set(f.index) - by_power[held]


def test_power_with_only_normal_welds_reports_false_alarms_only(cfg):
    f = pd.concat([frame(), frame(powers=(250,), classes=("normal",), seed=5)])
    t = leave_one_power_out(cfg, f)["table"].set_index("held_out_power_w")
    row = t.loc[250.0]
    assert row["classes_in_test"] == "normal" and np.isnan(row["recall_overline"])
    assert 0.0 <= row["fpr_not_normal"] <= 1.0


def test_class_that_occurs_at_one_power_cannot_be_held_out_fairly(cfg):
    res = leave_one_power_out(cfg, frame(only_at={"overline": 500}))
    assert [s["held_out_power_w"] for s in res["skipped"]] == [500.0]
    assert "occur only at this power" in res["skipped"][0]["reason"]
    assert list(res["table"]["held_out_power_w"].iloc[:2]) == [300.0, 400.0]


def test_excluded_windows_are_dropped(cfg):
    f = frame()
    f.loc[f.index[:50], "excluded"] = True
    t = leave_one_power_out(cfg, f)["table"]
    assert int(t["n_test_windows"].iloc[-1]) == len(f) - 50


@pytest.mark.parametrize("model", ["decision_tree", "random_forest"])
def test_other_models(cfg, model):
    t = leave_one_power_out(cfg, frame(), model=model, save=False)["table"]
    assert len(t) == 4 and not (cfg.paths.reports / f"leave_one_power_out_{model}.csv").exists()


def test_clear_errors(cfg):
    with pytest.raises(InsufficientDataError, match="two or more laser powers"):
        leave_one_power_out(cfg, frame(powers=(500,)))
    with pytest.raises(InsufficientDataError, match="two labelled classes"):
        leave_one_power_out(cfg, frame(classes=("normal",)))
    with pytest.raises(InsufficientDataError, match="laser_power_w is missing"):
        leave_one_power_out(cfg, frame().assign(laser_power_w=np.nan))
    with pytest.raises(ValueError, match="unknown model"):
        leave_one_power_out(cfg, frame(), model="svm")
