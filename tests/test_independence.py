"""Train/test independence check. Standard library only."""

from src.independence import independence_report, overlapping


def test_exact_and_possible_overlap():
    known = ["EXP-9@250W", "EXP-201@300W", "EXP-201@500W", "SYNTH_N001"]
    ov = overlapping(["EXP-9@250W", "EXP-9", "EXP-201@400W", "EXP-77", "SYNTH_N001", "T_1"], known)
    assert ov["exact"] == ["EXP-9@250W", "SYNTH_N001"]
    assert ov["possible"] == ["EXP-9"]          # power unknown: cannot rule out EXP-9@250W
    # EXP-201@400W: same experiment number, but a different, KNOWN power -> a different series


def test_unknown_power_on_the_training_side_is_also_flagged():
    assert overlapping(["EXP-5@300W"], ["EXP-5"])["possible"] == ["EXP-5@300W"]
    assert overlapping(["EXP-5@300W"], ["EXP-6"]) == {"exact": [], "possible": []}


def test_the_case_that_slipped_through_before():
    """Test files named ExpID009_success_250_003 had no power, training had EXP-9@250W."""
    rep = independence_report(["EXP-9", "EXP-0"], [{"name": "rf", "train_groups": ["EXP-9@250W"]}])
    assert rep["rf"]["possible_overlap"] == ["EXP-9"] and rep["rf"]["overlap"] == []
    assert "laser power is unknown" in rep["rf"]["note"]


def test_report_states():
    b_ok = {"name": "m1", "train_groups": ["G1", "G2"]}
    b_cal = {"name": "m2", "train_groups": ["G1"], "calibration_groups": ["G3"]}
    b_old = {"name": "m3"}
    rep = independence_report(["G3", "G4"], [b_ok, b_cal, b_old])
    assert rep["m1"]["checked"] and rep["m1"]["overlap"] == [] and "no overlap" in rep["m1"]["note"]
    assert rep["m2"]["overlap"] == ["G3"]                            # calibration counts too
    assert rep["m3"]["checked"] is False and "cannot be checked" in rep["m3"]["note"]
