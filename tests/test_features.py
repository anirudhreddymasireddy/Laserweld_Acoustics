"""Feature extraction checked against analytically known signals."""

import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.feature_extraction import (
    add_temporal_features,
    band_edges,
    feature_columns,
    feature_group_of,
    linear_filterbank,
    sanitize_features,
    spectral_features,
    time_domain_features,
    transient_features,
    window_features,
)
from src.segmentation import seconds_to_hop
from tests.conftest import TEST_FS, tone

FS = TEST_FS
CFG = Config()


def feats(x, fs=FS, cfg=CFG):
    return window_features(x, fs, cfg)[0]


# ------------------------------------------------------------- time domain
def test_sine_time_domain_features():
    f = time_domain_features(tone(1000, 0.5, 0.5))      # 500 whole cycles
    assert f["td_rms"] == pytest.approx(0.5 / np.sqrt(2), rel=1e-4)
    assert f["td_peak"] == pytest.approx(0.5, rel=1e-3)
    assert f["td_peak_to_peak"] == pytest.approx(1.0, rel=1e-3)
    assert f["td_crest_factor"] == pytest.approx(np.sqrt(2), rel=1e-2)
    assert f["td_mean"] == pytest.approx(0.0, abs=1e-6)
    assert f["td_std"] ** 2 == pytest.approx(f["td_var"])
    assert f["td_zero_crossing_rate"] == pytest.approx(2 * 1000 / FS, abs=2e-3)
    assert f["td_skewness"] == pytest.approx(0.0, abs=0.02)
    assert f["td_kurtosis"] == pytest.approx(-1.5, abs=0.02)      # excess kurtosis of a sine
    assert f["td_min"] < 0 < f["td_max"]


def test_constant_signal_has_zero_skew_and_kurtosis_not_nan():
    f = time_domain_features(np.full(1000, 0.3))
    assert f["td_skewness"] == 0.0 and f["td_kurtosis"] == 0.0
    assert f["td_mean"] == pytest.approx(0.3) and f["td_crest_factor"] == pytest.approx(1.0)


def test_transient_count():
    rng = np.random.default_rng(0)
    x = 0.05 * rng.standard_normal(int(0.5 * FS))
    for pos in (0.1, 0.25, 0.4):                            # three well separated bursts
        a = int(pos * FS)
        x[a:a + 100] += 1.0 * rng.standard_normal(100)
    t = transient_features(x, FS, 0.002, 6.0)
    assert t["td_transient_count"] == 3
    assert 0 < t["td_transient_fraction"] < 0.2
    quiet = transient_features(0.05 * rng.standard_normal(int(0.5 * FS)), FS, 0.002, 6.0)
    assert quiet["td_transient_count"] == 0


# ---------------------------------------------------------- frequency domain
def test_dominant_frequency_and_centroid_of_pure_tone():
    f = feats(tone(1000, 0.5, 0.5))
    assert f["fd_dominant_freq_hz"] == pytest.approx(1000, abs=8)       # one Welch bin = 7.8 Hz
    assert f["fd_centroid_hz"] == pytest.approx(1000, abs=60)
    assert f["fd_peak1_freq_hz"] == pytest.approx(1000, abs=8)


def test_two_tone_peaks_are_ordered_by_level():
    x = tone(1000, 0.5, 0.5) + tone(3000, 0.25, 0.5)
    f = feats(x)
    assert f["fd_peak1_freq_hz"] == pytest.approx(1000, abs=8)
    assert f["fd_peak2_freq_hz"] == pytest.approx(3000, abs=8)
    assert f["fd_peak1_db"] > f["fd_peak2_db"]
    assert f["fd_n_peaks"] >= 2


def test_flatness_and_entropy_separate_noise_from_tone():
    rng = np.random.default_rng(0)
    noise = feats(0.1 * rng.standard_normal(int(0.5 * FS)))
    pure = feats(tone(1000, 0.5, 0.5))
    assert noise["fd_flatness"] > 0.5 > 0.01 > pure["fd_flatness"]
    assert noise["fd_entropy"] > 0.9 and pure["fd_entropy"] < 0.3
    for v in (noise, pure):
        assert 0.0 <= v["fd_entropy"] <= 1.0 and v["fd_rolloff_hz"] > 0


def test_band_energies_partition_the_total_energy():
    rng = np.random.default_rng(1)
    f = feats(0.1 * rng.standard_normal(int(0.5 * FS)) + tone(900, 0.2, 0.5))
    e = [v for k, v in f.items() if k.startswith("fd_band_energy_")]
    r = [v for k, v in f.items() if k.startswith("fd_band_ratio_")]
    assert len(e) == len(r) >= 4
    assert sum(e) == pytest.approx(f["fd_total_energy"], rel=1e-9)
    assert sum(r) == pytest.approx(1.0, rel=1e-9)
    assert f["fd_band_ratio_500_1000Hz"] > 0.1             # the 900 Hz tone lives here


def test_band_edges_follow_the_actual_bandwidth():
    cfg = Config()
    assert band_edges(45_000, cfg)[-1] == pytest.approx(20_250)
    assert band_edges(16_000, cfg)[-1] == pytest.approx(7_200)
    cfg.features.band_edges_hz = [0, 1000, 5000, 30_000]   # 30 kHz is above the bandwidth
    e = band_edges(45_000, cfg)
    assert e == [0.0, 1000.0, 5000.0, 20250.0]


def test_nothing_above_the_effective_bandwidth_is_used():
    fs = 45_000.0
    rng = np.random.default_rng(0)
    x = 0.5 * tone(22_000, 1.0, 0.5, fs) + 0.001 * rng.standard_normal(int(0.5 * fs))
    f, _ = window_features(x, fs, CFG)
    bw = CFG.hardware.effective_bandwidth_hz(fs)
    assert f["fd_dominant_freq_hz"] <= bw and f["fd_centroid_hz"] <= bw
    assert f["fd_peak1_freq_hz"] <= bw and f["fd_rolloff_hz"] <= bw


def test_coarse_spectrum_has_configured_size():
    _, coarse = spectral_features(tone(1000, 0.5, 0.5), FS, CFG)
    assert coarse.shape == (CFG.features.coarse_spectrum_bins,)


# ------------------------------------------------------------ time-frequency
def test_feature_names_and_counts():
    f = feats(tone(1000, 0.5, 0.5))
    for k in ("tf_mfcc01_mean", "tf_mfcc13_std", "tf_dmfcc13_std", "tf_ddmfcc01_mean",
              "tf_lfcc01_mean", "tf_lfcc13_std", "tf_flux_mean", "tf_flux_max",
              "tf_wav_rel_A5", "tf_wav_rel_D1", "tf_wav_entropy", "tf_wp_rel_0", "tf_wp_rel_7"):
        assert k in f, k
    assert sum(1 for k in f if k.startswith("tf_mfcc")) == 26
    assert sum(1 for k in f if k.startswith("tf_lfcc")) == 26


def test_wavelet_relative_energies_sum_to_one():
    rng = np.random.default_rng(0)
    f = feats(0.1 * rng.standard_normal(int(0.5 * FS)))
    wav = [v for k, v in f.items() if k.startswith("tf_wav_rel_")]
    wp = [v for k, v in f.items() if k.startswith("tf_wp_rel_")]
    assert sum(wav) == pytest.approx(1.0, rel=1e-6)
    assert sum(wp) == pytest.approx(1.0, rel=1e-6)
    assert len(wp) == 8


def test_wavelet_energy_tracks_frequency_band():
    low = feats(tone(200, 0.5, 0.5))
    high = feats(tone(5500, 0.5, 0.5))
    assert low["tf_wp_rel_0"] > 0.8                       # lowest wavelet-packet band
    assert high["tf_wp_rel_0"] < 0.05 and max(high[f"tf_wp_rel_{k}"] for k in range(8)) > 0.5


def test_flux_is_larger_for_a_changing_spectrum():
    steady = tone(1000, 0.5, 0.5)
    t = np.arange(int(0.5 * FS)) / FS
    changing = np.where(t < 0.25, np.sin(2 * np.pi * 500 * t), np.sin(2 * np.pi * 4000 * t)) * 0.5
    assert feats(changing)["tf_flux_max"] > 5 * feats(steady)["tf_flux_max"]


def test_linear_filterbank_is_triangular_and_covers_the_band():
    freqs = np.linspace(0, 7200, 400)
    fb = linear_filterbank(freqs, 20, 7200)
    assert fb.shape == (20, 400) and fb.min() >= 0 and fb.max() <= 1 + 1e-9
    assert (fb.sum(axis=0)[10:-10] > 0).all()              # no gaps in the interior


def test_cepstral_groups_can_be_disabled():
    cfg = Config()
    cfg.features.include_mfcc = False
    cfg.features.include_lfcc = False
    cfg.features.include_wavelet_packet = False
    f = window_features(tone(1000, 0.5, 0.5), FS, cfg)[0]
    assert not any(k.startswith(("tf_mfcc", "tf_lfcc", "tf_wp_")) for k in f)


# ------------------------------------------------------------- robustness
@pytest.mark.parametrize("make", [
    lambda rng: np.zeros(8000),                    # digital silence
    lambda rng: np.full(8000, 0.3),                # constant (DC only)
    lambda rng: 0.1 * rng.standard_normal(8000),
    lambda rng: np.where(np.arange(8000) % 2 == 0, 1.0, -1.0),   # Nyquist-frequency square wave
])
def test_features_are_finite_and_names_are_stable(make):
    rng = np.random.default_rng(0)
    ref = set(feats(0.1 * rng.standard_normal(8000)))
    f = feats(make(rng))
    assert set(f) == ref
    assert all(np.isfinite(v) for v in f.values()), [k for k, v in f.items() if not np.isfinite(v)]


def test_too_short_window_is_rejected():
    with pytest.raises(ValueError):
        window_features(np.ones(8), FS, CFG)


def test_sanitize_replaces_inf_with_nan():
    df = pd.DataFrame({"td_rms": [1.0, np.inf], "fd_centroid_hz": [2.0, 3.0],
                       "experiment_id": ["a", "a"]})
    out = sanitize_features(df)
    assert np.isnan(out.loc[1, "td_rms"]) and out.loc[0, "td_rms"] == 1.0


def test_feature_groups():
    df = pd.DataFrame(columns=["experiment_id", "td_rms", "fd_centroid_hz", "tf_mfcc01_mean",
                               "tf_lfcc01_mean", "tf_flux_mean", "tf_wav_rel_D1",
                               "tf_wp_rel_0", "tp_moving_rms", "start_s"])
    assert feature_columns(df, ["mfcc"]) == ["tf_mfcc01_mean"]
    assert feature_columns(df, ["lfcc"]) == ["tf_lfcc01_mean"]
    assert feature_columns(df, ["wavelet"]) == ["tf_wav_rel_D1", "tf_wp_rel_0"]
    assert "start_s" not in feature_columns(df) and "experiment_id" not in feature_columns(df)
    assert feature_group_of("tp_moving_rms") == "temporal"
    with pytest.raises(KeyError):
        feature_columns(df, ["nonsense"])


# ------------------------------------------------------------- temporal
def _window_rows(amps, seed=0):
    rng = np.random.default_rng(seed)
    rows, coarse = [], []
    for a in amps:
        f, c = window_features(a * rng.standard_normal(int(0.5 * FS)), FS, CFG)
        rows.append(f)
        coarse.append(c)
    return pd.DataFrame(rows), np.asarray(coarse)


def test_temporal_features_are_causal():
    amps = [0.1] * 10 + [0.5, 0.6, 0.1, 0.1]
    df, coarse = _window_rows(amps)
    hop = seconds_to_hop(CFG)
    full = add_temporal_features(df, coarse, hop, CFG)
    part = add_temporal_features(df.iloc[:9].copy(), coarse[:9], hop, CFG)
    tp = [c for c in full.columns if c.startswith("tp_")]
    assert len(tp) >= 9
    np.testing.assert_allclose(full.loc[:8, tp].to_numpy(), part[tp].to_numpy(), rtol=1e-9,
                               atol=1e-12)


def test_temporal_first_window_has_no_change():
    df, coarse = _window_rows([0.1] * 6)
    out = add_temporal_features(df, coarse, 0.25, CFG)
    for c in ("tp_spectral_flux_between_windows", "tp_delta_dominant_freq_hz",
              "tp_rel_change_spectral_energy", "tp_rate_of_change_rms_per_s"):
        assert out[c].iloc[0] == 0.0


def test_abnormal_run_duration_counts_consecutive_windows():
    df, coarse = _window_rows([0.1] * 15 + [1.0, 1.0, 1.0])
    hop = seconds_to_hop(CFG)
    out = add_temporal_features(df, coarse, hop, CFG)
    run = out["tp_abnormal_run_s"].to_numpy()
    assert (run[:15] == 0).all()
    assert run[-3:] == pytest.approx([hop, 2 * hop, 3 * hop])
    assert out["tp_spectral_flux_between_windows"].iloc[15] > 3 * \
        out["tp_spectral_flux_between_windows"].iloc[5]
    assert out["tp_rate_of_change_rms_per_s"].iloc[15] > 0


# --------------------------------------------------- extracted feature table
def test_feature_table_retains_ids_times_and_is_finite(synth_project, features):
    for col in ("experiment_id", "window_index", "start_s", "end_s", "sample_rate_hz", "phase",
                "labels", "is_synthetic"):
        assert col in features.columns and features[col].notna().all(), col
    assert (features["end_s"] > features["start_s"]).all()
    assert not features.duplicated(["experiment_id", "window_index"]).any()
    cols = feature_columns(features)
    assert len(cols) > 150
    assert np.isfinite(features[cols].to_numpy(dtype=float)).all()
    assert synth_project.paths.features_csv.exists()


def test_feature_table_row_matches_direct_computation(synth_project, features):
    import soundfile as sf
    r = features.iloc[7]
    x, fs = sf.read(str(synth_project.paths.cleaned / f"{r['experiment_id']}.wav"),
                    dtype="float64")
    direct = window_features(x[int(r["start_sample"]):int(r["end_sample"])], fs, synth_project)[0]
    for k in ("td_rms", "fd_dominant_freq_hz", "fd_centroid_hz", "tf_mfcc03_mean"):
        assert r[k] == pytest.approx(direct[k], rel=1e-6, abs=1e-9)
