"""Spectrogram generation: fixed shape, area resizing, caching."""

import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.spectrogram_generation import (
    area_resize_axis,
    build_spectrograms,
    params_hash,
    spectrogram_batch,
    window_spectrogram,
)
from tests.conftest import tone


def small_cfg(rep="stft"):
    cfg = Config()
    cfg.spectrogram.target_shape = [32, 32]
    cfg.spectrogram.representation = rep
    return cfg


def test_area_resize_known_values():
    np.testing.assert_allclose(area_resize_axis(np.array([1.0, 2.0, 3.0, 4.0]), 2, 0), [1.5, 3.5])
    np.testing.assert_allclose(area_resize_axis(np.array([1.0, 3.0]), 4, 0), [1.0, 1.0, 3.0, 3.0])
    np.testing.assert_allclose(area_resize_axis(np.arange(6.0), 4, 0).mean(), np.arange(6.0).mean())
    a = np.arange(12.0).reshape(3, 4)
    out = area_resize_axis(area_resize_axis(a, 2, 0), 2, 1)
    assert out.shape == (2, 2)
    assert out.mean() == pytest.approx(a.mean())          # averaging preserves the mean
    assert area_resize_axis(np.full((5, 7), 2.5), 3, 1) == pytest.approx(np.full((5, 3), 2.5))
    with pytest.raises(ValueError):
        area_resize_axis(a, 0, 0)


@pytest.mark.parametrize("fs,dur", [(16_000, 0.5), (16_000, 0.25), (45_000, 0.5), (8_000, 1.0)])
def test_output_shape_is_fixed_for_any_rate_and_duration(fs, dur):
    spec = window_spectrogram(tone(1000, 0.3, dur, fs), fs, small_cfg())
    assert spec.shape == (32, 32) and spec.dtype == np.float32
    assert np.isfinite(spec).all() and spec.min() >= small_cfg().spectrogram.db_floor


def test_tone_appears_at_the_right_frequency_row():
    cfg = small_cfg()
    fs = 16_000
    spec = window_spectrogram(tone(4000, 0.5, 0.5, fs), fs, cfg)
    fmax = cfg.hardware.effective_bandwidth_hz(fs)          # 7200 Hz
    expected = 4000 / fmax * 32
    assert abs(int(np.argmax(spec.mean(axis=1))) - expected) <= 2


def test_louder_signal_has_higher_db_levels():
    cfg = small_cfg()
    quiet = window_spectrogram(tone(2000, 0.01, 0.5), 16_000, cfg)
    loud = window_spectrogram(tone(2000, 1.0, 0.5), 16_000, cfg)
    assert loud.max() - quiet.max() == pytest.approx(40.0, abs=1.5)      # 100x amplitude = 40 dB


def test_mel_representation_has_the_same_shape():
    pytest.importorskip("librosa")
    spec = window_spectrogram(tone(1000, 0.3, 0.5), 16_000, small_cfg("mel"))
    assert spec.shape == (32, 32) and np.isfinite(spec).all()


def test_silence_does_not_produce_nan_or_inf():
    spec = window_spectrogram(np.zeros(8000), 16_000, small_cfg())
    assert np.isfinite(spec).all() and spec.max() == pytest.approx(small_cfg().spectrogram.db_floor)


def test_too_short_window_rejected():
    with pytest.raises(ValueError):
        window_spectrogram(np.ones(10), 16_000, small_cfg())


def test_batch_matches_single():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((3, 8000)).astype(np.float32)
    cfg = small_cfg()
    b = spectrogram_batch(w, 16_000, cfg)
    assert b.shape == (3, 32, 32)
    np.testing.assert_allclose(b[1], window_spectrogram(w[1], 16_000, cfg), rtol=1e-6)
    assert spectrogram_batch(np.zeros((0, 8000)), 16_000, cfg).shape == (0, 32, 32)


def test_params_hash_changes_with_settings():
    a, b = small_cfg("stft"), small_cfg("mel")
    assert params_hash(a, 16_000, "cleaned") != params_hash(b, 16_000, "cleaned")
    assert params_hash(a, 16_000, "cleaned") != params_hash(a, 45_000, "cleaned")
    assert params_hash(a, 16_000, "cleaned") == params_hash(small_cfg(), 16_000, "cleaned")


def test_cache_roundtrip_and_invalidation(synth_project):
    cfg = synth_project.copy()
    cfg.spectrogram.target_shape = [24, 24]
    feats = pd.read_csv(cfg.paths.features_csv, keep_default_na=False)
    feats["channel"] = feats["channel"].astype(str)
    sub = feats[feats["experiment_id"] == feats["experiment_id"].iloc[0]].head(6)
    first = build_spectrograms(sub, cfg, use_cache=True)
    eid = sub["experiment_id"].iloc[0]
    assert (cfg.paths.spectrograms / f"{eid}.npz").exists() and first.shape == (6, 24, 24)
    fresh = build_spectrograms(sub, cfg, use_cache=False)
    again = build_spectrograms(sub, cfg, use_cache=True)             # read from the cache
    np.testing.assert_allclose(first, fresh, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(again, fresh, rtol=1e-5, atol=1e-4)
    cfg.spectrogram.db_floor = -60.0                                # hash changes -> recompute
    changed = build_spectrograms(sub, cfg, use_cache=True)
    assert changed.min() >= -60.0 and changed.min() > fresh.min() - 1e-6
