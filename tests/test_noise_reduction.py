"""Filtering, noise-reference detection and noise reduction (synthetic signals)."""

import numpy as np
import pytest

from src.config import NoiseConfig
from src.noise_reduction import (
    detect_mains_hum,
    estimate_noise_profile,
    estimate_snr_db,
    find_noise_reference,
    highpass,
    lowpass,
    notch,
    reduce_noise,
    remove_dc,
    spectral_gate,
    spectral_subtraction,
    wiener_filter,
    bandpass,
    design_butterworth,
)
from src.visualization import compute_fft_spectrum
from tests.conftest import TEST_FS, tone

FS = TEST_FS


def amp_at(x, f, fs=FS):
    freqs, a = compute_fft_spectrum(x, fs)
    return float(a[np.argmin(np.abs(freqs - f))])


def noisy_weld(seed=0, lead=1.0, weld=2.0, bg=0.01, weld_noise=0.05, tone_amp=0.2, f0=1200.0):
    """Background-only lead-in followed by a 'weld' (tone + louder noise)."""
    rng = np.random.default_rng(seed)
    n_lead, n_weld = int(lead * FS), int(weld * FS)
    x = bg * rng.standard_normal(n_lead + n_weld)
    x[n_lead:] += weld_noise * rng.standard_normal(n_weld) + tone(f0, tone_amp, weld)
    return x, n_lead


# ----------------------------------------------------------------- filters
def test_dc_removal():
    x = tone(300, 0.1, 1.0) + 0.5
    assert abs(np.mean(remove_dc(x))) < 1e-12


def test_highpass_keeps_high_tone_and_removes_low_tone():
    x = tone(100, 0.5, 1.0) + tone(2000, 0.5, 1.0)
    y = highpass(x, FS, 500, order=4)
    assert amp_at(y, 100) < 0.02 * amp_at(x, 100)
    assert amp_at(y, 2000) > 0.95 * amp_at(x, 2000)


def test_lowpass_and_bandpass():
    x = tone(200, 0.5, 1.0) + tone(5000, 0.5, 1.0)
    lp = lowpass(x, FS, 1000, order=4)
    assert amp_at(lp, 5000) < 0.02 * amp_at(x, 5000)
    assert amp_at(lp, 200) > 0.95 * amp_at(x, 200)
    bp = bandpass(tone(100, 0.5, 1.0) + tone(1500, 0.5, 1.0) + tone(6000, 0.5, 1.0),
                  FS, 1000, 2000, order=4)
    assert amp_at(bp, 100) < 0.05 and amp_at(bp, 6000) < 0.05
    assert amp_at(bp, 1500) > 0.45


def test_notch_removes_mains_but_not_neighbours():
    x = tone(50, 0.3, 4.0) + tone(200, 0.3, 4.0)
    y = notch(x, FS, 50, q=30)
    # The notch ring-down (time constant ~0.2 s) leaves a small residual; > 14 dB is enough.
    assert amp_at(y, 50) < 0.2 * amp_at(x, 50)
    assert amp_at(y, 200) > 0.95 * amp_at(x, 200)


@pytest.mark.parametrize("kind,cut", [("highpass", FS / 2), ("lowpass", FS), ("highpass", 0.0),
                                      ("bandpass", [1000, FS])])
def test_cutoffs_beyond_nyquist_are_rejected(kind, cut):
    with pytest.raises(ValueError):
        design_butterworth(kind, cut, FS)


def test_bandpass_requires_ordered_edges():
    with pytest.raises(ValueError):
        design_butterworth("bandpass", [2000, 1000], FS)


def test_causal_filtering_option_runs():
    x = tone(100, 0.5, 1.0) + tone(2000, 0.5, 1.0)
    y = highpass(x, FS, 500, zero_phase=False)
    assert y.shape == x.shape and np.all(np.isfinite(y))


def test_mains_detection():
    rng = np.random.default_rng(0)
    x = 0.05 * rng.standard_normal(int(3 * FS)) + tone(50, 0.1, 3.0) + tone(150, 0.05, 3.0)
    found = detect_mains_hum(x, FS)
    assert 50.0 in found and 150.0 in found
    # 10 s of noise -> many PSD averages, so no spurious 10 dB line can appear by chance
    assert detect_mains_hum(0.05 * rng.standard_normal(int(10 * FS)), FS) == []
    assert detect_mains_hum(x[:int(FS / 2)], FS) == []        # too short to judge


# ------------------------------------------------------- noise reference / SNR
def test_auto_noise_reference_found_before_weld():
    x, n_lead = noisy_weld()
    interval, source, _ = find_noise_reference(x, FS, NoiseConfig())
    assert source == "auto" and interval is not None
    assert interval[0] == 0.0 and 0.5 < interval[1] <= n_lead / FS


def test_no_noise_reference_in_stationary_recording():
    rng = np.random.default_rng(0)
    x = 0.05 * rng.standard_normal(int(3 * FS)) + tone(1200, 0.2, 3.0)
    interval, source, note = find_noise_reference(x, FS, NoiseConfig())
    assert interval is None and source == "none" and note


def test_metadata_noise_interval_has_priority():
    x, _ = noisy_weld()
    row = {"noise_ref_start_s": 0.0, "noise_ref_end_s": 0.8}
    interval, source, _ = find_noise_reference(x, FS, NoiseConfig(), row)
    assert source == "metadata" and interval == (0.0, 0.8)
    bad = {"noise_ref_start_s": 0.0, "noise_ref_end_s": 0.001}
    interval, source, note = find_noise_reference(x, FS, NoiseConfig(), bad)
    assert interval is None and "invalid" in note


def test_snr_estimate():
    rng = np.random.default_rng(1)
    noise = 0.01 * rng.standard_normal(int(2 * FS))
    sig = tone(1200, 0.2, 2.0) + 0.01 * rng.standard_normal(int(2 * FS))
    # tone power 0.02, noise power 1e-4 -> about 23 dB
    assert estimate_snr_db(sig, noise) == pytest.approx(23.0, abs=1.0)
    assert np.isnan(estimate_snr_db(noise, noise * 2))          # not above noise
    assert np.isnan(estimate_snr_db(sig, np.zeros(100)))


# ------------------------------------------------------------ spectral methods
# max allowed (processed / original) RMS of the noise-only lead-in. Analytically,
# power subtraction with beta=0.1 leaves ~0.43 of the noise power (RMS ratio ~0.66).
@pytest.mark.parametrize("fn,max_ratio", [
    (spectral_gate, 0.7), (spectral_subtraction, 0.85), (wiener_filter, 0.5)])
def test_spectral_methods_reduce_noise_and_keep_length(fn, max_ratio):
    x, n_lead = noisy_weld()
    nc = NoiseConfig()
    profile = estimate_noise_profile(x[:int(0.9 * FS)], FS, nc.nfft, nc.hop)
    y = fn(x, FS, profile)
    assert y.shape == x.shape and np.all(np.isfinite(y))
    rms_before = np.sqrt(np.mean(x[:n_lead] ** 2))
    rms_after = np.sqrt(np.mean(y[:n_lead] ** 2))
    assert rms_after < max_ratio * rms_before
    assert amp_at(y[n_lead:], 1200) > 0.85 * amp_at(x[n_lead:], 1200)


def test_noise_profile_needs_enough_samples():
    with pytest.raises(ValueError):
        estimate_noise_profile(np.zeros(100), FS, nfft=1024, hop=256)


def test_invalid_stft_hop_rejected():
    x, _ = noisy_weld()
    profile = estimate_noise_profile(x[:int(0.9 * FS)], FS, 1024, 256)
    profile.hop = 300      # does not divide nfft
    with pytest.raises(ValueError):
        spectral_gate(x, FS, profile)


# --------------------------------------------------------------- orchestration
def test_input_is_never_modified():
    x, _ = noisy_weld()
    before = x.copy()
    reduce_noise(x, FS, NoiseConfig())
    np.testing.assert_array_equal(x, before)


def test_disabled_noise_reduction_returns_identical_signal():
    x, _ = noisy_weld()
    res = reduce_noise(x, FS, NoiseConfig(enabled=False))
    np.testing.assert_array_equal(res.samples, x)
    assert res.applied_steps == [] and res.method_summary == "none"
    assert "disabled" in res.description()


def test_default_chain_documents_what_was_applied():
    x, _ = noisy_weld()
    x = x + 0.05                      # add a DC offset
    res = reduce_noise(x, FS, NoiseConfig())
    names = [s.name for s in res.applied_steps]
    assert names == ["dc_removal", "spectral_gate"]
    text = res.description()
    assert "dc_removal" in text and "spectral_gate" in text and "Noise reference" in text
    assert res.noise_reference_source == "auto"
    assert res.snr_db_after > res.snr_db_before            # gate lowers the noise floor
    assert abs(np.mean(res.samples[:int(FS)])) < 0.01       # DC gone
    d = res.to_dict()
    assert d["method_summary"] == "dc_removal+spectral_gate" and d["steps"]


def test_spectral_method_is_skipped_without_noise_reference():
    rng = np.random.default_rng(3)
    x = 0.05 * rng.standard_normal(int(3 * FS)) + tone(1200, 0.2, 3.0)
    res = reduce_noise(x, FS, NoiseConfig(method="spectral_gate"))
    gate = [s for s in res.steps if s.name == "spectral_gate"][0]
    assert gate.applied is False and "no valid noise-only reference" in gate.note
    assert "[NOT applied]" in res.description()


@pytest.mark.parametrize("method", ["spectral_gate", "spectral_subtraction", "wiener"])
def test_each_method_runs_through_orchestrator(method):
    x, _ = noisy_weld()
    res = reduce_noise(x, FS, NoiseConfig(method=method))
    assert method in [s.name for s in res.applied_steps]
    assert res.samples.shape == x.shape and np.all(np.isfinite(res.samples))


def test_no_filter_is_applied_unless_configured():
    x, _ = noisy_weld()
    names = [s.name for s in reduce_noise(x, FS, NoiseConfig(method="none")).steps]
    assert "highpass" not in names and "lowpass" not in names and "bandpass" not in names


def test_configured_filters_are_applied_and_logged():
    x, _ = noisy_weld()
    nc = NoiseConfig(method="none", highpass_hz=200, lowpass_hz=6000, notch_hz=[50.0])
    res = reduce_noise(x, FS, nc)
    names = [s.name for s in res.applied_steps]
    assert names == ["dc_removal", "highpass", "lowpass", "notch"]
    assert res.band_change_db        # per-band energy change is reported


def test_bad_cutoff_for_this_sampling_rate_raises():
    x, _ = noisy_weld()
    with pytest.raises(ValueError):
        reduce_noise(x, FS, NoiseConfig(method="none", lowpass_hz=FS))   # > Nyquist


def test_auto_notch_only_applies_to_detected_hum():
    rng = np.random.default_rng(0)
    hum = 0.05 * rng.standard_normal(int(3 * FS)) + tone(50, 0.1, 3.0)
    clean = 0.05 * rng.standard_normal(int(10 * FS))
    on = reduce_noise(hum, FS, NoiseConfig(method="none", auto_notch=True))
    assert any(s.name == "notch" and s.applied for s in on.steps)
    off = reduce_noise(hum, FS, NoiseConfig(method="none", auto_notch=False))
    assert not any(s.name == "notch" and s.applied for s in off.steps)
    assert any(s.name == "notch" and not s.applied for s in off.steps)   # reported, not applied
    none = reduce_noise(clean, FS, NoiseConfig(method="none", auto_notch=True))
    assert not any(s.name == "notch" for s in none.steps)


def test_high_frequency_content_is_not_removed_by_default():
    x, n_lead = noisy_weld()
    x[n_lead:] += tone(6500, 0.1, 2.0)           # strong content near the top of the band
    res = reduce_noise(x, FS, NoiseConfig())
    assert amp_at(res.samples[n_lead:], 6500) > 0.85 * amp_at(x[n_lead:], 6500)


def test_noisereduce_wrapper_if_installed():
    pytest.importorskip("noisereduce")
    x, _ = noisy_weld()
    res = reduce_noise(x, FS, NoiseConfig(method="noisereduce"))
    assert "noisereduce" in [s.name for s in res.applied_steps]
    assert res.samples.shape == x.shape
