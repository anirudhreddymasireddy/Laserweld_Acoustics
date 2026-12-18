"""Verdict comparison and model ranking. Standard library only."""

import math

import pytest

from src.model_compare import UNUSUAL, compare_verdicts, rank_models, wilson_interval


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(7, 7)
    assert hi == 1.0 and lo == pytest.approx(0.646, abs=0.002)        # 7/7 still allows ~65 %
    lo, hi = wilson_interval(5, 10)
    assert (lo, hi) == (pytest.approx(0.237, abs=0.002), pytest.approx(0.763, abs=0.002))
    lo, hi = wilson_interval(0, 3)
    assert lo == 0.0 and hi == pytest.approx(0.562, abs=0.002)
    lo, hi = wilson_interval(1, 1)
    assert lo == pytest.approx(0.207, abs=0.002) and hi == 1.0
    assert all(math.isnan(v) for v in wilson_interval(0, 0))
    with pytest.raises(ValueError):
        wilson_interval(5, 3)


def test_wider_with_fewer_samples():
    small = wilson_interval(8, 10)
    large = wilson_interval(80, 100)
    assert (small[1] - small[0]) > 2 * (large[1] - large[0])


VERDICTS = [
    {"model": "rf", "kind": "classifier", "verdict": "overline",
     "mean_probabilities": {"normal": 0.2, "out_of_focus": 0.1, "overline": 0.7},
     "window_votes": {"normal": 1 / 7, "out_of_focus": 0.0, "overline": 6 / 7}},
    {"model": "dt", "kind": "classifier", "verdict": "normal",
     "mean_probabilities": {"normal": 0.6, "out_of_focus": 0.1, "overline": 0.3},
     "window_votes": {"normal": 5 / 7, "out_of_focus": 0.0, "overline": 2 / 7}},
    {"model": "iso", "kind": "anomaly", "verdict": UNUSUAL},
]


def test_compare_verdicts_against_the_true_condition():
    rows = {r["model"]: r for r in compare_verdicts(VERDICTS, "overline")}
    assert rows["rf"]["correct"] and rows["rf"]["agreement"] == pytest.approx(6 / 7)
    assert not rows["dt"]["correct"] and rows["dt"]["agreement"] == pytest.approx(2 / 7)
    assert rows["dt"]["probability_of_true_label"] == pytest.approx(0.3)
    assert rows["iso"]["correct"]                                    # failure called unusual


def test_anomaly_model_on_a_normal_recording():
    rows = {r["model"]: r for r in compare_verdicts(VERDICTS, "normal")}
    assert not rows["iso"]["correct"]                                # false alarm
    ok = compare_verdicts([{"model": "iso", "kind": "anomaly",
                            "verdict": "within the learned normal range"}], "normal")
    assert ok[0]["correct"]


def test_a_condition_the_classifier_never_learned_cannot_be_right():
    rows = {r["model"]: r for r in compare_verdicts(VERDICTS, "burn_through")}
    assert not rows["rf"]["correct"] and not rows["rf"]["known_label"]
    assert rows["iso"]["correct"]                                    # still "not normal"


def test_rank_models_and_honest_conclusion():
    res = rank_models([
        {"model": "a", "n_recordings": 7, "n_correct": 6, "balanced_accuracy": 0.8},
        {"model": "b", "n_recordings": 7, "n_correct": 5, "balanced_accuracy": 0.7},
        {"model": "c", "n_recordings": 7, "n_correct": 6, "balanced_accuracy": 0.9},
    ])
    order = [r["model"] for r in res["table"]]
    assert order == ["c", "a", "b"]                                  # tie broken by balanced acc.
    assert [r["rank"] for r in res["table"]] == [1, 2, 3]
    assert "too small to say" in res["conclusion"] and "very uncertain" in res["conclusion"]


def test_rank_models_when_the_difference_is_clear():
    res = rank_models([{"model": "good", "n_recordings": 100, "n_correct": 95},
                       {"model": "bad", "n_recordings": 100, "n_correct": 50}])
    assert res["table"][0]["model"] == "good"
    assert "clearly better" in res["conclusion"] and "uncertain" not in res["conclusion"]


def test_rank_models_without_labelled_recordings():
    res = rank_models([{"model": "a", "n_recordings": 0, "n_correct": 0}])
    assert "nothing to compare" in res["conclusion"]
    assert math.isnan(res["table"][0]["recording_accuracy"])


# ------------------------------------------------------------------ power estimates
from src.model_compare import summarise_power  # noqa: E402

LEVELS = [250, 300, 400, 500]


def test_summarise_power_uses_the_median_and_nearest_level():
    s = summarise_power([390, 395, 405, 410, 600], LEVELS)          # one odd window
    assert s["estimate_w"] == 405 and s["nearest_level_w"] == 400
    assert s["low_w"] <= s["estimate_w"] <= s["high_w"] and s["n_windows"] == 5
    assert not s["interpolated"]                                      # 405 is close to 400
    mid = summarise_power([350, 352, 348], LEVELS)
    assert mid["interpolated"] and mid["nearest_level_w"] in (300, 400)
    assert summarise_power([480], LEVELS)["low_w"] == 480
    with pytest.raises(ValueError):
        summarise_power([float("nan")], LEVELS)


def test_compare_power_estimate():
    v = [{"model": "pw", "kind": "power", **summarise_power([410, 420, 405], LEVELS)},
         VERDICTS[0]]
    rows = compare_verdicts(v, None, true_power=400)
    assert len(rows) == 1 and rows[0]["model"] == "pw"               # no true label: power only
    assert rows[0]["error_w"] == pytest.approx(10) and rows[0]["correct"] is True
    off = compare_verdicts(v, None, true_power=350)[0]
    assert off["correct"] is None and not off["known_label"] and off["error_w"] == pytest.approx(60)
    both = compare_verdicts(v, "overline", true_power=300)
    assert {r["model"] for r in both} == {"pw", "rf"}
    assert [r for r in both if r["model"] == "pw"][0]["correct"] is False
    assert compare_verdicts(v, "overline") == compare_verdicts(v[1:], "overline")   # no true power
