"""Filename / folder parsing. Standard library only (no numpy, pandas or audio needed)."""

import re

import pytest

from src.labelling import (
    LabelRules,
    find_recordings,
    keyword_hits,
    parse_directory,
    parse_path,
    short_id,
)

RULES = LabelRules(group_patterns=[])          # file names below carry no experiment id
GROUP_RULES = LabelRules()                     # default rules: experiment id like EXP-201


@pytest.mark.parametrize("name,label,power", [
    ("500W_normal_01.wav", "normal", 500.0),
    ("400w_good_2.wav", "normal", 400.0),
    ("300 W success 03.wav", "normal", 300.0),
    ("500W_overline_01.wav", "overline", 500.0),
    ("P400_overline_a.wav", "overline", 400.0),
    ("OutOfFocus_300W_3.wav", "out_of_focus", 300.0),
    ("out-of-focus_500W_1.wav", "out_of_focus", 500.0),
    ("400W_out_of_focus_01.wav", "out_of_focus", 400.0),
    ("500W_defocused.wav", "out_of_focus", 500.0),
])
def test_label_and_power_from_file_name(name, label, power):
    p = parse_path(name, RULES)
    assert p.labels == [label] and p.power_w == power
    assert p.status == "ok" and p.problems == []
    assert p.experiment_id == name.rsplit(".", 1)[0]


def test_condition_and_power_from_folders():
    p = parse_path("500W/overline/run01.wav", RULES)
    assert p.labels == ["overline"] and p.power_w == 500.0 and p.experiment_id == "run01"
    p = parse_path("out_of_focus/300W/run7.wav", RULES)
    assert p.labels == ["out_of_focus"] and p.power_w == 300.0
    assert parse_path("400W\\normal\\a.wav", RULES).labels == ["normal"]       # Windows path


def test_same_label_in_folder_and_name_is_not_a_conflict():
    p = parse_path("normal/400W_good_1.wav", RULES)
    assert p.labels == ["normal"] and p.status == "ok" and not p.problems


def test_keywords_match_whole_words_only():
    assert parse_path("book_500W.wav", RULES).status == "no_label"       # 'ok' inside 'book'
    assert parse_path("abnormal_500W.wav", RULES).status == "no_label"   # 'normal' inside 'abnormal'
    assert parse_path("goodbye_500W.wav", RULES).status == "no_label"
    assert keyword_hits("normal_ok", RULES.lookup()) == [("normal", "normal"), ("normal", "ok")]


def test_conflicting_keywords_are_left_empty_and_flagged():
    p = parse_path("normal_overline_500W.wav", RULES)
    assert p.labels == [] and p.status == "label_conflict"
    assert any("conflicting keywords" in x for x in p.problems)


def test_missing_label_is_flagged_not_guessed():
    p = parse_path("weld_500W_01.wav", RULES)
    assert p.labels == [] and p.status == "no_label" and p.power_w == 500.0
    assert p.needs_review


def test_power_problems():
    assert parse_path("W001_normal.wav", RULES).power_w is None
    assert any("not found" in x for x in parse_path("W001_normal.wav", RULES).problems)
    assert parse_path("1.5kW_normal.wav", RULES).power_w is None                 # kW not guessed
    out = parse_path("9999W_normal.wav", RULES)
    assert out.power_w is None and any("outside" in x for x in out.problems)
    conflict = parse_path("400W/500W_normal.wav", RULES)
    assert conflict.power_w is None and any("conflicting power" in x for x in conflict.problems)
    same = parse_path("500W/500W_normal.wav", RULES)
    assert same.power_w == 500.0 and not same.problems                           # same value twice


def test_focus_offset_is_read_as_a_magnitude():
    p = parse_path("500W_out_of_focus_2mm.wav", RULES)
    assert p.focus_mm == 2.0 and p.labels == ["out_of_focus"]
    assert parse_path("500W_defocus_0.5 mm.wav", RULES).focus_mm == 0.5
    assert parse_path("500W_out-of-focus-3mm.wav", RULES).focus_mm == 3.0        # '-' is a separator
    assert parse_path("500W_normal.wav", RULES).focus_mm is None
    assert not parse_path("500W_normal.wav", RULES).problems


def test_custom_rules():
    rules = LabelRules(keywords={"normal": ["gut"], "overline": ["ueberlinie", "over line"]})
    assert parse_path("500W_Gut.wav", rules).labels == ["normal"]
    assert parse_path("500W_over_line.wav", rules).labels == ["overline"]
    assert parse_path("500W_normal.wav", rules).status == "no_label"             # default not kept


def test_rules_validation():
    with pytest.raises(ValueError, match="maps to both"):
        LabelRules(keywords={"normal": ["ok"], "overline": ["O.K."]})
    with pytest.raises(ValueError, match="non-empty"):
        LabelRules(keywords={"normal": []})
    with pytest.raises(ValueError, match="no letters"):
        LabelRules(keywords={"normal": ["123"]})
    with pytest.raises(ValueError, match="capture group"):
        LabelRules(power_patterns=[r"\d+W"])
    with pytest.raises(ValueError, match="low < high"):
        LabelRules(power_range_w=(500.0, 100.0))
    with pytest.raises(KeyError, match="unknown label-rule key"):
        LabelRules.from_dict({"keyword": {}})
    assert LabelRules.from_dict({"power_range_w": [10, 1000]}).power_range_w == (10.0, 1000.0)


def test_find_and_parse_directory(tmp_path):
    for rel in ("500W/normal/a.wav", "500W/overline/a.wav", "400W/normal/b.WAV",
                "notes.txt", ".hidden/x.wav", "c.flac"):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"")
    assert find_recordings(tmp_path) == ["400W/normal/b.WAV", "500W/normal/a.wav",
                                         "500W/overline/a.wav", "c.flac"]
    parses = {p.rel_path: p for p in parse_directory(tmp_path, RULES)}
    ids = [p.experiment_id for p in parses.values()]
    assert len(set(ids)) == len(ids) == 4                      # 'a' twice -> made unique
    assert parses["500W/normal/a.wav"].experiment_id == "500W__normal__a"
    assert parses["400W/normal/b.WAV"].experiment_id == "b"
    assert find_recordings(tmp_path / "missing") == []


def test_same_stem_with_different_extensions_still_gets_unique_ids(tmp_path):
    for rel in ("a.wav", "a.flac"):
        (tmp_path / rel).write_bytes(b"")
    ids = [p.experiment_id for p in parse_directory(tmp_path, RULES)]
    assert len(set(ids)) == 2


# ------------------------------------------------------- the real folder layout
USER_LAYOUT = [
    ("500W/successful/201/EXP-201_successful_500_030EXP-201_successful_500_0.wav",
     "normal", "EXP-201@500W"),
    ("500W/fail/over line/EXP-401_fail_500_015EXP-401_fail_500_01.wav", "overline",
     "EXP-401@500W"),
    ("500W/fail/out of focus/EXP-400_fail_500_001EXP-400_fail_500_00.wav",
     "out_of_focus", "EXP-400@500W"),
]


@pytest.mark.parametrize("path,label,group", USER_LAYOUT)
def test_user_folder_layout(path, label, group):
    p = parse_path(path, GROUP_RULES)
    assert p.labels == [label] and p.group_id == group and p.power_w == 500.0
    assert p.status == "ok" and p.problems == [] and p.focus_mm is None


def test_group_id_is_normalised():
    assert parse_path("500W_normal_exp_7.wav", GROUP_RULES).group_id == "EXP-7@500W"
    assert parse_path("500W_normal_EXP 12.wav", GROUP_RULES).group_id == "EXP-12@500W"
    assert parse_path("500W_normal_exp-12_exp_12.wav", GROUP_RULES).group_id == "EXP-12@500W"
    assert parse_path("400W_normal_ExpID009.wav", GROUP_RULES).group_id == "EXP-9@400W"
    assert parse_path("400W_normal_EXP-9.wav", GROUP_RULES).group_id == "EXP-9@400W"   # same id
    no_power = LabelRules(group_include_power=False)
    assert parse_path("500W_normal_exp-12.wav", no_power).group_id == "EXP-12"
    assert parse_path("normal_exp-12.wav", GROUP_RULES).group_id == "EXP-12"   # power unknown


def test_missing_or_conflicting_experiment_id_is_flagged():
    p = parse_path("500W/successful/a.wav", GROUP_RULES)
    assert p.group_id is None and any("no experiment id" in x for x in p.problems)
    c = parse_path("500W/successful/EXP-1_EXP-2.wav", GROUP_RULES)
    assert c.group_id is None and any("conflicting experiment ids" in x for x in c.problems)


def test_failure_marker_without_type_or_with_normal_keyword_is_flagged():
    no_type = parse_path("500W/fail/EXP-400_fail_500_001.wav", GROUP_RULES)
    assert no_type.labels == [] and no_type.status == "no_label"
    assert any("marked as a failure" in x for x in no_type.problems)
    clash = parse_path("500W/fail/successful/EXP-9_x.wav", GROUP_RULES)
    assert clash.labels == [] and clash.status == "label_conflict"
    assert any("failure marker" in x for x in clash.problems)


def test_failure_marker_is_not_a_label_and_validates():
    assert parse_path("fail/500W_overline.wav", RULES).labels == ["overline"]
    with pytest.raises(ValueError, match="also a label keyword"):
        LabelRules(failure_markers=["normal"])
    with pytest.raises(ValueError, match="capture group"):
        LabelRules(group_patterns=[r"EXP\d+"])
    assert parse_path("500W_overline.wav", LabelRules(failure_markers=[],
                                                      group_patterns=[])).problems == []


# -------------------------------------------- any laser power, any experiment number
def _path(power, exp, cond):
    if cond == "successful":
        return f"{power}W/successful/{exp}_successful_{power}_007.wav"
    return f"{power}W/fail/{cond}/{exp}_fail_{power}_007{exp}_fail_{power}_00.wav"


@pytest.mark.parametrize("power", [100, 250, 300, 350, 400, 450, 500, 600, 750, 1000, 2000, 4000])
@pytest.mark.parametrize("exp,cond,label", [
    ("EXP-1", "successful", "normal"),
    ("EXP-201", "over line", "overline"),
    ("EXP-1234", "out of focus", "out_of_focus"),
    ("exp_77", "successful", "normal"),
])
def test_any_power_and_experiment(power, exp, cond, label):
    p = parse_path(_path(power, exp, cond), GROUP_RULES)
    assert p.labels == [label] and p.power_w == float(power)
    assert p.group_id == f"EXP-{int(re.search(r'[0-9]+', exp).group())}@{power}W"
    assert p.status == "ok" and p.problems == []


def test_power_range_is_configurable_for_other_machines():
    assert parse_path("8000W_normal.wav", RULES).power_w is None                 # outside default
    wide = LabelRules(group_patterns=[], power_range_w=(50.0, 20000.0))
    assert parse_path("8000W_normal.wav", wide).power_w == 8000.0


# --------------------------------------------- the real file names (from the inventory)
REAL = [
    ("250W/successful/009/ExpID009_success_250_006ExpID009_success_250_006_15.12.2026 14_51_27_"
     "CH1_7929_BNC_1_(0.00836206).wav", "ExpID009_success_250_006", "normal", 250.0, "EXP-9@250W"),
    ("250W/successful/100/ExpID-100_successful_250_004ExpID-100_successful_250_004_16.12.2026 "
     "09_40_27_CH1_7929_BNC_1_(3.70249).wav", "ExpID-100_successful_250_004", "normal", 250.0,
     "EXP-100@250W"),
    ("300W/fail/out of focus/EXP-400_fail_300_006EXP-400_fail_300_006_16.12.2026 11_23_11_"
     "CH1_7929_BNC_1_(1.51349).wav", "EXP-400_fail_300_006", "out_of_focus", 300.0,
     "EXP-400@300W"),
    ("400W/fail/over line/EXP-401_fail_400_006EXP-401_fail_400_006_16.12.2026 11_02_09_"
     "CH1_7929_BNC_1_(5.72587).wav", "EXP-401_fail_400_006", "overline", 400.0, "EXP-401@400W"),
    ("500W/successful/201/EXP-201_successful_500_030EXP-201_successful_500_030_16.12.2026 "
     "10_20_32_CH1_7929_BNC_1_(9.09081).wav", "EXP-201_successful_500_030", "normal", 500.0,
     "EXP-201@500W"),
]


@pytest.mark.parametrize("path,rec_id,label,power,group", REAL)
def test_real_file_names(path, rec_id, label, power, group):
    p = parse_path(path, GROUP_RULES)
    assert p.experiment_id == rec_id
    assert p.labels == [label] and p.power_w == power and p.group_id == group
    assert p.status == "ok" and p.problems == [] and p.focus_mm is None


def test_the_same_experiment_number_at_different_powers_is_a_different_group():
    groups = {parse_path(f"{w}W/successful/201/EXP-201_successful_{w}_001.wav",
                         GROUP_RULES).group_id for w in (300, 400, 500)}
    assert groups == {"EXP-201@300W", "EXP-201@400W", "EXP-201@500W"}


def test_short_id():
    assert short_id("SERIES_007SERIES_007_16.12.2026 10_20_32_CH1") == "SERIES_007"
    assert short_id("A_007A_007_16.12.2026") == "A_007A_007_16.12.2026"   # repeat < 8 chars: kept
    assert short_id("EXP-201_successful_500_030EXP-201_successful_500_030_x") == \
        "EXP-201_successful_500_030"
    assert short_id("500W_normal_01") == "500W_normal_01"          # no repeat: unchanged
    assert short_id("abc") == "abc" and short_id("") == ""
    assert short_id("1234567812345678") == "12345678"


# ------------------------------------------------ amplitude factor in the file name
@pytest.mark.parametrize("name,scale", [
    ("EXP-201_successful_500_030_CH1_7929_BNC_1_(9.09081).wav", 9.09081),
    ("ExpID009_success_250_006_CH1_7929_BNC_1_(0.00836206).wav", 0.00836206),
    ("x_(3.4e-3).wav", 0.0034),
    ("x_( 2 ).wav", 2.0),
    ("x_(2)_take2.wav", None),          # not at the end of the name
    ("x_(0).wav", None),                # zero is not a usable factor
    ("x.wav", None),
])
def test_amplitude_factor_from_file_name(name, scale):
    p = parse_path(f"500W/successful/{name}", GROUP_RULES)
    assert p.amplitude_scale == (pytest.approx(scale) if scale is not None else None)


def test_amplitude_factor_is_read_from_the_file_name_only():
    assert parse_path("(4.2)/500W_normal.wav", RULES).amplitude_scale is None
    assert parse_path("500W_normal_(4.2).wav", LabelRules(scale_patterns=[])).amplitude_scale is None
    with pytest.raises(ValueError, match="capture group"):
        LabelRules(scale_patterns=[r"\(\d+\)"])


@pytest.mark.parametrize("name,power,group", [
    ("ExpID009_success_250_003ExpID009_success_250_003_15.12.2026 14_48_06_CH1_7929_BNC_1_"
     "(0.00307217).wav", 250.0, "EXP-9@250W"),
    ("ExpID009_arm-left_350-power_test_001ExpID009_arm-left_350-power_test_001_16.12.2026 "
     "09_33_31_CH1_7929_BNC_1_(0.661014).wav", 350.0, "EXP-9@350W"),
    ("EXP-400_fail_300_006.wav", 300.0, "EXP-400@300W"),
    ("ExpID000_test_001_15.12.2026 13_22_25_CH1_7929_BNC_1_(0.000697647).wav", None, "EXP-0"),
])
def test_power_from_test_folder_names(name, power, group):
    p = parse_path(name, GROUP_RULES)
    assert p.power_w == power and p.group_id == group


def test_power_in_folder_and_name_must_agree():
    ok = parse_path("500W/successful/EXP-201_successful_500_030.wav", GROUP_RULES)
    assert ok.power_w == 500.0 and not ok.problems
    bad = parse_path("400W/successful/EXP-201_successful_500_030.wav", GROUP_RULES)
    assert bad.power_w is None and any("conflicting power" in x for x in bad.problems)


def test_file_numbers_after_the_condition_word_are_not_read_as_power():
    for name in ("300 W success 03.wav", "300W_success_007.wav", "300W/fail/over line/EXP-401_fail_015.wav"):
        p = parse_path(name, GROUP_RULES)
        assert p.power_w == 300.0 and not any("power" in x for x in p.problems), (name, p.problems)
