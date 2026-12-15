"""Sliding-window segmentation and weld-interval detection."""

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.config import Config, SegmentationConfig
from src.segmentation import (
    WINDOW_TABLE_COLUMNS,
    WeldInterval,
    check_sequence,
    detect_weld_interval,
    hop_length_samples,
    load_waveform_windows,
    resolve_weld_interval,
    window_bounds,
    window_length_samples,
    window_table_from_signal,
)
from tests.conftest import TEST_FS


def test_window_count_overlap_and_bounds():
    starts, ends = window_bounds(10_000, 1000.0, 0.5, 0.5)
    assert len(starts) == 39 and np.all(ends - starts == 500)
    assert np.all(np.diff(starts) == 250)
    assert ends[-1] <= 10_000 and starts[0] == 0


def test_partial_tail_is_dropped_not_padded():
    starts, ends = window_bounds(1100, 1000.0, 0.5, 0.5)
    assert list(starts) == [0, 250, 500] and list(ends) == [500, 750, 1000]


def test_signal_shorter_than_window_gives_no_windows():
    starts, ends = window_bounds(400, 1000.0, 0.5, 0.5)
    assert len(starts) == 0 and len(ends) == 0


def test_window_and_overlap_are_configurable():
    assert window_length_samples(1000.0, 0.25) == 250
    assert hop_length_samples(1000.0, 0.25, 0.75) in (62, 63)
    assert hop_length_samples(1000.0, 0.5, 0.0) == 500            # no overlap
    s, e = window_bounds(2000, 1000.0, 0.5, 0.0)
    assert list(s) == [0, 500, 1000, 1500]


@pytest.mark.parametrize("overlap", [-0.1, 1.0, 1.5])
def test_invalid_overlap_rejected(overlap):
    with pytest.raises(ValueError):
        hop_length_samples(1000.0, 0.5, overlap)


def test_tiny_window_rejected():
    with pytest.raises(ValueError):
        window_length_samples(10.0, 0.01)


def test_window_table_content_and_labels():
    seg = SegmentationConfig()
    row = {"labels": "porosity", "is_synthetic": True, "defect_onset_s": 4.0,
           "defect_end_s": 6.0, "filename": "w.wav", "channel": ""}
    wi = WeldInterval(2.0, 8.0, "metadata")
    tab = window_table_from_signal(10_000, 1000.0, "E1", seg, wi, row)
    assert list(tab.columns) == WINDOW_TABLE_COLUMNS
    assert (tab["experiment_id"] == "E1").all() and (tab["sample_rate_hz"] == 1000.0).all()
    assert (tab["labels"] == "porosity").all() and tab["is_synthetic"].all()
    np.testing.assert_allclose(tab["start_s"], tab["start_sample"] / 1000.0)
    np.testing.assert_allclose(tab["end_s"] - tab["start_s"], 0.5)
    assert list(tab["window_index"]) == list(range(len(tab)))
    assert tab.loc[tab["end_s"] <= 2.0, "phase"].eq("pre").all()
    assert tab.loc[tab["start_s"] >= 8.0, "phase"].eq("post").all()
    mid = tab[(tab["start_s"] >= 2.5) & (tab["end_s"] <= 7.5)]
    assert mid["phase"].eq("weld").all()
    inside = tab[tab["in_defect_interval"]]
    assert inside["end_s"].min() > 4.0 and inside["start_s"].max() < 6.0
    assert not check_sequence(tab)


def test_unlabelled_row_gives_empty_labels_and_no_defect_interval():
    tab = window_table_from_signal(5000, 1000.0, "E2", SegmentationConfig(), None,
                                   {"labels": "", "filename": "x.wav"})
    assert (tab["labels"] == "").all() and (tab["n_labels"] == 0).all()
    assert not tab["in_defect_interval"].any()
    assert (tab["phase"] == "weld").all()


def test_multilabel_welds_keep_all_labels_in_the_table():
    tab = window_table_from_signal(5000, 1000.0, "E3", SegmentationConfig(), None,
                                   {"labels": "porosity;crack", "filename": "x.wav"})
    assert (tab["labels"] == "porosity;crack").all() and (tab["n_labels"] == 2).all()


def quiet_weld_quiet(fs=1000.0, lead=2.0, weld=5.0, tail=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int((lead + weld + tail) * fs)
    x = 0.01 * rng.standard_normal(n)
    a, b = int(lead * fs), int((lead + weld) * fs)
    x[a:b] += 0.3 * rng.standard_normal(b - a)
    return x, lead, lead + weld


def test_weld_interval_detection():
    x, a, b = quiet_weld_quiet()
    wi = detect_weld_interval(x, 1000.0)
    assert wi.source == "detected"
    assert wi.start_s == pytest.approx(a, abs=0.15) and wi.end_s == pytest.approx(b, abs=0.15)


def test_stationary_recording_is_treated_as_all_weld():
    rng = np.random.default_rng(0)
    x = 0.1 * rng.standard_normal(5000)
    wi = detect_weld_interval(x, 1000.0)
    assert (wi.start_s, wi.end_s, wi.source) == (0.0, 5.0, "whole_recording")


def test_metadata_interval_overrides_detection():
    x, _, _ = quiet_weld_quiet()
    seg = SegmentationConfig()
    wi = resolve_weld_interval(x, 1000.0, {"weld_start_s": 1.0, "weld_end_s": 4.0}, seg)
    assert (wi.start_s, wi.end_s, wi.source) == (1.0, 4.0, "metadata")
    wi = resolve_weld_interval(x, 1000.0, {"weld_start_s": 2.5}, seg)      # end defaults to EOF
    assert wi.start_s == 2.5 and wi.end_s == pytest.approx(len(x) / 1000.0)
    seg.auto_detect_weld_interval = False
    wi = resolve_weld_interval(x, 1000.0, {}, seg)
    assert wi.source == "whole_recording"


def test_synthetic_project_windows_are_consistent(synth_project):
    w = pd.read_csv(synth_project.paths.windows_csv)
    assert not check_sequence(w)
    assert w["sample_rate_hz"].nunique() == 1 and w["sample_rate_hz"].iloc[0] == TEST_FS
    assert set(w["phase"]) <= {"pre", "weld", "post"} and "weld" in set(w["phase"])
    iv = pd.read_csv(synth_project.paths.processed / "weld_intervals.csv")
    assert set(iv["source"]) <= {"metadata", "detected", "whole_recording"}
    assert (iv["weld_end_s"] > iv["weld_start_s"]).all()


def test_detected_intervals_match_generator_truth(synth_project):
    iv = pd.read_csv(synth_project.paths.processed / "weld_intervals.csv").set_index("experiment_id")
    truth = pd.read_csv(synth_project.paths.data / "synthetic_ground_truth.csv").set_index(
        "experiment_id")
    detected = iv[iv["source"] == "detected"]
    assert len(detected) > 0                       # half the files omit the interval on purpose
    for eid, r in detected.iterrows():
        assert r["weld_start_s"] == pytest.approx(truth.loc[eid, "weld_start_s"], abs=0.3)
        assert r["weld_end_s"] == pytest.approx(truth.loc[eid, "weld_end_s"], abs=0.3)


def test_load_waveform_windows_matches_file_slices(synth_project):
    w = pd.read_csv(synth_project.paths.windows_csv, keep_default_na=False)
    w["channel"] = w["channel"].astype(str)
    sub = w[w["experiment_id"] == w["experiment_id"].iloc[0]].iloc[[0, 5, 9]]
    mat = load_waveform_windows(sub, synth_project)
    assert mat.shape == (3, int(sub["end_sample"].iloc[0] - sub["start_sample"].iloc[0]))
    cleaned = synth_project.paths.cleaned / (sub["experiment_id"].iloc[0] + ".wav")
    x, fs = sf.read(str(cleaned), dtype="float64")
    for k, (_, r) in enumerate(sub.iterrows()):
        np.testing.assert_allclose(mat[k], x[int(r["start_sample"]):int(r["end_sample"])],
                                   atol=1e-6)


def test_waveform_loading_rejects_mixed_window_lengths(synth_project):
    w = pd.read_csv(synth_project.paths.windows_csv, keep_default_na=False).head(3).copy()
    w.loc[w.index[1], "end_sample"] += 10
    with pytest.raises(ValueError, match="unequal lengths"):
        load_waveform_windows(w, synth_project)


def test_config_defaults_are_the_documented_experiment():
    cfg = Config()
    assert (cfg.segmentation.window_s, cfg.segmentation.overlap) == (0.5, 0.5)
