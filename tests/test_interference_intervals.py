"""Interval helpers for flagged stretches. Standard library only."""

import json

import pytest

from src.config import InterferenceConfig
from src.interference import (
    dilate_intervals,
    merge_intervals,
    parse_intervals,
    read_sidecar_intervals,
    subtract_intervals,
    window_exclusions,
)


def test_parse_intervals():
    assert parse_intervals("12.0-13.5;20-21") == [(12.0, 13.5), (20.0, 21.0)]
    assert parse_intervals("20-21, 12.0 - 13.5") == [(12.0, 13.5), (20.0, 21.0)]
    assert parse_intervals("1-2; 1.5-3") == [(1.0, 3.0)]              # overlaps are merged
    assert parse_intervals("1 to 2") == [(1.0, 2.0)] and parse_intervals("1:2") == [(1.0, 2.0)]
    for empty in (None, "", "  ", "nan", "None", float("nan")):
        assert parse_intervals(empty) == []


@pytest.mark.parametrize("bad", ["abc", "5-3", "5-5", "-1-2", "1-", "1--2", "1.5.5-3"])
def test_parse_intervals_rejects_typos(bad):
    with pytest.raises(ValueError):
        parse_intervals(bad)


def test_merge_and_dilate():
    assert merge_intervals([(5, 6), (1, 2), (1.5, 3)]) == [(1, 3), (5, 6)]
    assert merge_intervals([(1, 2), (2.2, 3)], gap=0.3) == [(1, 3)]
    assert merge_intervals([(1, 2), (2.2, 3)], gap=0.1) == [(1, 2), (2.2, 3)]
    assert merge_intervals([]) == []
    assert dilate_intervals([(1.0, 2.0), (9.8, 9.95)], 0.2, 0.0, 10.0) == [
        pytest.approx((0.8, 2.2)), pytest.approx((9.6, 10.0))]
    assert dilate_intervals([(0.05, 0.1)], 0.2, 0.0, 10.0) == [pytest.approx((0.0, 0.3))]
    assert dilate_intervals([(1, 2), (2.1, 3)], 0.1, 0.0, 10.0) == [pytest.approx((0.9, 3.1))]


def test_subtract_intervals():
    assert subtract_intervals((0, 10), [(2, 3), (5, 6)]) == [(0, 2), (3, 5), (6, 10)]
    assert subtract_intervals((0, 10), []) == [(0, 10)]
    assert subtract_intervals((0, 10), [(-1, 4)]) == [(4, 10)]
    assert subtract_intervals((0, 10), [(8, 20)]) == [(0, 8)]
    assert subtract_intervals((0, 10), [(-5, 20)]) == []
    assert subtract_intervals((0, 10), [(20, 30)]) == [(0, 10)]
    assert subtract_intervals((0, 10), [(2, 5), (4, 6)]) == [(0, 2), (6, 10)]


def test_window_exclusions():
    starts, ends = [0.0, 0.25, 0.5, 0.75], [0.5, 0.75, 1.0, 1.25]
    got = window_exclusions(starts, ends, [(0.6, 0.79, "speech_like")], 0.1)
    assert got == ["", "speech_like", "speech_like", ""]      # window 3 is only 8 % covered
    assert window_exclusions(starts, ends, [(0.6, 0.79, "speech_like")], 0.5) == [""] * 4
    assert window_exclusions(starts, ends, [], 0.1) == [""] * 4
    both = window_exclusions([0.0], [1.0], [(0.1, 0.3, "manual"), (0.5, 0.7, "speech_like")], 0.1)
    assert both == ["manual;speech_like"]
    marks = [(0.1, 0.2, "manual"), (0.3, 0.4, "manual")]       # 10 % each, 20 % together
    assert window_exclusions([0.0], [1.0], marks, 0.15) == ["manual"]    # they add up
    assert window_exclusions([0.0], [1.0], marks, 0.25) == [""]


def test_read_sidecar_intervals(tmp_path):
    f = tmp_path / "a.processing.json"
    assert read_sidecar_intervals(f) == []                      # missing file
    f.write_text("not json")
    assert read_sidecar_intervals(f) == []                      # unreadable file
    f.write_text(json.dumps({"interference_intervals_s": [[1.0, 2.0, "speech_like"], [3], "x",
                                                          [4, 5, "manual"]]}))
    assert read_sidecar_intervals(f) == [(1.0, 2.0, "speech_like"), (4.0, 5.0, "manual")]
    f.write_text(json.dumps({"other": 1}))
    assert read_sidecar_intervals(f) == []


def test_interference_defaults_are_conservative():
    ic = InterferenceConfig()
    assert ic.enabled and ic.detect_speech and ic.exclude_flagged_windows
    assert ic.pitch_min_hz < ic.pitch_max_hz and ic.f_low_hz < ic.f_high_hz
    assert ic.min_event_s > ic.frame_s
