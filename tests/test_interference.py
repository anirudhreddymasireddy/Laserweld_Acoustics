"""Speech-like detection, exclusion of flagged windows, and noise references from both ends.
Needs numpy / scipy / pandas (the pure interval tests are in test_interference_intervals.py)."""

import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.config import Config, InterferenceConfig, NoiseConfig, SegmentationConfig
from src.data_loader import load_metadata, validate_metadata
from src.interference import detect_speech_like
from src.noise_reduction import find_trailing_reference, reduce_noise
from src.preprocessing import process_dataset
from src.segmentation import build_window_table, window_table_from_signal
from src.training_common import assess_dataset, usable_windows
from tests.conftest import TEST_FS, tone

FS = TEST_FS
IC = InterferenceConfig()


def voiced(t0, t1, f0=150.0, amp=0.3, dur=3.0, fs=FS):
    """Harmonic 'voice': 8 harmonics of f0 with a slow pitch wobble, faded in and out."""
    t = np.arange(int(dur * fs)) / fs
    phase = 2 * np.pi * np.cumsum(f0 * (1 + 0.05 * np.sin(2 * np.pi * 3 * t))) / fs
    sig = sum(np.sin(k * phase) / k for k in range(1, 9))
    env = np.zeros_like(t)
    m = (t >= t0) & (t < t1)
    env[m] = np.hanning(int(m.sum()))
    return amp * sig * env


def weldlike_noise(dur=3.0, level=0.1, seed=0, fs=FS):
    return level * np.random.default_rng(seed).standard_normal(int(dur * fs))


def overlap(iv, a, b):
    return max(0.0, min(iv[1], b) - max(iv[0], a))


# ------------------------------------------------------------------- detector
def test_voice_burst_is_detected_where_it_is():
    x = weldlike_noise() + voiced(1.0, 1.8)
    found = detect_speech_like(x, FS, IC)
    assert found, "no interval found for an obvious voiced burst"
    assert sum(overlap(iv, 1.0, 1.8) for iv in found) > 0.5
    assert all(iv[0] > 0.6 and iv[1] < 2.2 for iv in found), found      # nothing far away


def test_plain_noise_and_stationary_hum_are_not_flagged():
    noise = weldlike_noise(dur=6.0)
    assert detect_speech_like(noise, FS, IC) == []
    t = np.arange(noise.size) / FS
    hum = noise + 0.05 * (np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * 100 * t)
                          + np.sin(2 * np.pi * 150 * t))
    assert detect_speech_like(hum, FS, IC) == []         # periodic in EVERY frame: not unusual


def test_two_voice_bursts_give_two_intervals():
    x = weldlike_noise(dur=4.0) + voiced(0.5, 1.2, dur=4.0) + voiced(2.5, 3.2, f0=210.0, dur=4.0)
    found = detect_speech_like(x, FS, IC)
    assert len(found) == 2
    assert overlap(found[0], 0.5, 1.2) > 0.4 and overlap(found[1], 2.5, 3.2) > 0.4


def test_detector_off_or_input_too_short():
    x = weldlike_noise() + voiced(1.0, 1.8)
    assert detect_speech_like(x, FS, InterferenceConfig(enabled=False)) == []
    assert detect_speech_like(x, FS, InterferenceConfig(detect_speech=False)) == []
    assert detect_speech_like(x[:100], FS, IC) == []


def test_short_click_is_not_speech():
    x = weldlike_noise()
    x[int(1.0 * FS):int(1.0 * FS) + 40] += 2.0           # one 2.5 ms click
    assert detect_speech_like(x, FS, IC) == []


# ---------------------------------------------- noise references: before AND after
def lead_weld_tail(lead=1.0, weld=2.0, tail=1.0, lead_level=0.01, tail_level=0.01, seed=1):
    rng = np.random.default_rng(seed)
    n_l, n_w, n_t = int(lead * FS), int(weld * FS), int(tail * FS)
    x = np.concatenate([lead_level * rng.standard_normal(n_l),
                        0.05 * rng.standard_normal(n_w) + tone(1200, 0.2, weld),
                        tail_level * rng.standard_normal(n_t)])
    return x


def test_trailing_quiet_section_is_found():
    x = lead_weld_tail()
    iv, note = find_trailing_reference(x, FS, NoiseConfig())
    assert iv is not None and iv[1] == pytest.approx(x.size / FS)
    assert iv[0] > 3.0 and iv[1] - iv[0] > 0.5


def test_profile_uses_the_quiet_stretches_before_and_after_the_weld():
    x = lead_weld_tail()
    res = reduce_noise(x, FS, NoiseConfig())
    assert len(res.noise_intervals_s) == 2
    (a0, b0), (a1, b1) = res.noise_intervals_s
    assert a0 == 0.0 and b0 < 1.0 and a1 > 3.0 and b1 == pytest.approx(x.size / FS)
    assert "2 stretches" in res.description() and res.noise_reference_source == "auto"
    assert res.reference_difference_db < 3.0                      # same machine noise both times
    assert res.snr_db_after > res.snr_db_before
    n = int(0.8 * FS)                                             # both ends are cleaned
    assert np.std(res.samples[:n]) < 0.7 * np.std(x[:n])
    assert np.std(res.samples[-n:]) < 0.7 * np.std(x[-n:])


def test_recording_with_only_a_quiet_tail_still_gets_a_noise_profile():
    x = lead_weld_tail()[int(1.0 * FS):]                          # no lead-in
    res = reduce_noise(x, FS, NoiseConfig())
    assert len(res.noise_intervals_s) == 1 and res.noise_intervals_s[0][0] > 1.5
    assert "spectral_gate" in [s.name for s in res.applied_steps]
    assert "after the weld" in res.noise_reference_note


def test_trailing_reference_can_be_switched_off():
    res = reduce_noise(lead_weld_tail(), FS, NoiseConfig(use_trailing_reference=False))
    assert len(res.noise_intervals_s) == 1 and res.noise_intervals_s[0][0] == 0.0


def test_changed_machine_noise_is_reported():
    x = lead_weld_tail(lead_level=0.01, tail_level=0.03)          # tail 9.5 dB louder
    res = reduce_noise(x, FS, NoiseConfig(auto_noise_rms_ratio=4.0))
    assert len(res.noise_intervals_s) == 2
    assert res.reference_difference_db > 6.0 and "WARNING" in res.noise_reference_note


def test_voice_in_the_lead_in_is_kept_out_of_the_noise_profile():
    x = lead_weld_tail(lead=1.6)
    x = x + voiced(0.5, 1.0, dur=x.size / FS, amp=0.2)
    res = reduce_noise(x, FS, NoiseConfig(), ic=IC)
    flagged = [(a, b) for a, b, _ in res.interference_intervals_s]
    assert flagged and any(overlap(iv, 0.5, 1.0) > 0.3 for iv in flagged)
    for a, b in res.noise_intervals_s:
        assert all(overlap((a, b), fa, fb) == 0.0 for fa, fb in flagged)
    names = [s.name for s in res.steps]
    assert "speech_detection" in names
    assert "speech_detection" not in res.method_summary           # detection does not change audio
    assert "Flagged (audio unchanged" in res.description()
    assert res.to_dict()["interference_intervals_s"]


def test_detection_runs_even_when_noise_reduction_is_off():
    x = weldlike_noise() + voiced(1.0, 1.8)
    res = reduce_noise(x, FS, NoiseConfig(enabled=False), ic=IC)
    np.testing.assert_array_equal(res.samples, x)
    assert res.interference_intervals_s and res.method_summary == "none"


def test_no_interference_config_means_no_detection_step():
    res = reduce_noise(lead_weld_tail(), FS, NoiseConfig())
    assert "speech_detection" not in [s.name for s in res.steps]
    assert res.interference_intervals_s == []


# --------------------------------------------------------- flagged windows
def test_windows_overlapping_flagged_stretches_are_excluded():
    seg = SegmentationConfig()
    t = window_table_from_signal(int(5 * FS), FS, "r", seg, None, None,
                                 [(1.0, 1.4, "speech_like"), (3.0, 3.1, "manual")], 0.1)
    assert {"excluded", "exclusion_reason"} <= set(t.columns)
    hit = t[t["excluded"]]
    assert set(hit["exclusion_reason"]) == {"speech_like", "manual"}
    assert (hit["end_s"] > 1.0).all()
    far = t[(t["end_s"] < 1.0) | ((t["start_s"] > 1.4) & (t["end_s"] < 3.0))]
    assert len(far) > 0 and not far["excluded"].any()
    assert not window_table_from_signal(int(5 * FS), FS, "r", seg)["excluded"].any()


@pytest.fixture
def voiced_project(tmp_path):
    cfg = Config()
    cfg.paths.root = tmp_path
    cfg.paths.ensure()
    cfg.noise.enabled = False
    x = weldlike_noise(dur=6.0, level=0.1) + voiced(2.0, 2.9, dur=6.0)
    sf.write(str(cfg.paths.raw / "EXP-1_normal_500W.wav"), x, int(FS), subtype="FLOAT")
    sf.write(str(cfg.paths.raw / "EXP-2_normal_500W.wav"), weldlike_noise(dur=6.0), int(FS),
             subtype="FLOAT")
    pd.DataFrame([
        {"experiment_id": "A", "filename": "EXP-1_normal_500W.wav", "labels": "normal",
         "label_source": "x", "laser_power_w": 500, "exclude_intervals_s": "4.5-5.0"},
        {"experiment_id": "B", "filename": "EXP-2_normal_500W.wav", "labels": "normal",
         "label_source": "x", "laser_power_w": 500}]).to_csv(cfg.paths.metadata_csv, index=False)
    return cfg


def test_cleaning_logs_voices_and_windowing_excludes_them(voiced_project):
    cfg = voiced_project
    meta = load_metadata(cfg.paths.metadata_csv)
    log = process_dataset(meta, cfg, make_figures=False)
    assert (log["status"] == "ok").all()
    side = json.loads((cfg.paths.cleaned / "EXP-1_normal_500W.processing.json").read_text())
    assert any(r == "speech_like" and overlap((a, b), 2.0, 2.9) > 0.4
               for a, b, r in side["interference_intervals_s"])
    windows, _, skipped = build_window_table(meta, cfg)
    assert not skipped
    a = windows[windows["experiment_id"] == "A"]
    reasons = set(a.loc[a["excluded"], "exclusion_reason"])
    assert {"speech_like", "manual"} <= reasons                 # detected AND typed in by hand
    assert not windows[windows["experiment_id"] == "B"]["excluded"].any()
    cfg.interference.exclude_flagged_windows = False
    off, _, _ = build_window_table(meta, cfg)
    assert off.loc[off["experiment_id"] == "A", "exclusion_reason"].eq("manual").sum() > 0
    assert "speech_like" not in set(off["exclusion_reason"])    # only the manual marks remain


def test_usable_windows_and_assessment_drop_excluded_windows(voiced_project):
    cfg = voiced_project
    meta = load_metadata(cfg.paths.metadata_csv)
    process_dataset(meta, cfg, make_figures=False)
    windows, _, _ = build_window_table(meta, cfg)
    n_weld = int((windows["phase"] == "weld").sum())
    usable = usable_windows(windows, cfg)
    assert 0 < len(usable) < n_weld and not usable["excluded"].any()
    windows["labels"] = windows["labels"].astype(str)
    a = assess_dataset(windows, cfg)
    assert a.n_windows == len(usable)
    assert any("excluded" in n and "not used for training" in n for n in a.notes)


def test_bad_exclude_intervals_are_metadata_errors(voiced_project):
    cfg = voiced_project
    df = pd.read_csv(cfg.paths.metadata_csv)
    df.loc[0, "exclude_intervals_s"] = "5-3"
    df.loc[1, "exclude_intervals_s"] = "1-99"
    df.to_csv(cfg.paths.metadata_csv, index=False)
    text = " ".join(str(i) for i in validate_metadata(load_metadata(cfg.paths.metadata_csv), cfg)
                    if i.level == "error")
    assert "exclude_intervals_s" in text and "end must be after start" in text
    assert "beyond file duration" in text
