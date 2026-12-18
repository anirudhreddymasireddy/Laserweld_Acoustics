"""Audio loading, sampling-rate handling and quality checks."""

import numpy as np
import pytest
import soundfile as sf

from src.config import Config
from src.data_loader import (
    AudioLoadError,
    inspect_file,
    inspect_recording,
    load_audio,
    parse_labels,
    save_audio,
)
from tests.conftest import tone


def _write(path, data, fs, subtype="FLOAT"):
    sf.write(str(path), data, int(fs), subtype=subtype)
    return path


@pytest.mark.parametrize("fs", [8_000, 22_050, 45_000])
def test_sampling_rate_comes_from_the_file(tmp_path, fs):
    p = _write(tmp_path / "a.wav", tone(500, 0.3, 1.0, fs), fs)
    rec = load_audio(p)
    assert rec.sample_rate == fs
    assert rec.n_samples == fs
    assert rec.duration_s == pytest.approx(1.0)
    assert rec.nyquist_hz == fs / 2


def test_multichannel_selection(tmp_path):
    x = np.stack([tone(300, 0.2, 0.5), tone(900, 0.4, 0.5)], axis=1)
    p = _write(tmp_path / "s.wav", x, 16_000)
    assert load_audio(p, 0).n_channels == 2
    np.testing.assert_allclose(load_audio(p, 1).samples, x[:, 1], atol=1e-6)
    np.testing.assert_allclose(load_audio(p, "mean").samples, x.mean(axis=1), atol=1e-6)
    with pytest.raises(AudioLoadError):
        load_audio(p, 2)
    with pytest.raises(AudioLoadError):
        load_audio(p, "median")


def test_mono_file_rejects_other_channel(tmp_path):
    p = _write(tmp_path / "m.wav", tone(300, 0.2, 0.5), 16_000)
    with pytest.raises(AudioLoadError):
        load_audio(p, 1)


def test_missing_empty_corrupt_and_zero_frame_files(tmp_path):
    with pytest.raises(AudioLoadError):
        load_audio(tmp_path / "nope.wav")
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(AudioLoadError, match="empty"):
        load_audio(empty)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"RIFF\x00\x00\x00\x00WAVEgarbage-not-audio" * 3)
    with pytest.raises(AudioLoadError):
        load_audio(bad)
    zero = tmp_path / "zero.wav"
    with sf.SoundFile(str(zero), "w", samplerate=8000, channels=1, subtype="FLOAT"):
        pass                                              # header only, no frames
    with pytest.raises(AudioLoadError):
        load_audio(zero)


def test_inspect_file_reports_instead_of_raising(tmp_path):
    out = inspect_file(tmp_path / "missing.wav")
    assert out["usable"] is False and out["issues"]


def test_clipping_dc_offset_and_nan_detection(tmp_path):
    cfg = Config()
    clipped = np.clip(3.0 * tone(200, 0.5, 1.0), -1.0, 1.0)
    rep = inspect_recording(load_audio(_write(tmp_path / "c.wav", clipped, 16_000)), cfg)
    assert rep["clipped_fraction"] > 0.1
    assert any("clipping" in i for i in rep["issues"])

    dc = tone(200, 0.1, 1.0) + 0.2
    rep = inspect_recording(load_audio(_write(tmp_path / "d.wav", dc, 16_000)), cfg)
    assert any("DC offset" in i for i in rep["issues"])
    assert rep["dc_offset"] == pytest.approx(0.2, abs=1e-3)

    bad = tone(200, 0.1, 1.0)
    bad[100] = np.nan
    rep = inspect_recording(load_audio(_write(tmp_path / "n.wav", bad, 16_000)), cfg)
    assert rep["n_nonfinite"] == 1 and rep["usable"] is False

    rep = inspect_recording(load_audio(_write(tmp_path / "z.wav", np.zeros(16_000), 16_000)), cfg)
    assert rep["usable"] is False and any("silent" in i for i in rep["issues"])


def test_clean_signal_has_no_issues(tmp_path):
    rep = inspect_recording(load_audio(_write(tmp_path / "ok.wav", tone(500, 0.3, 1.0), 16_000)),
                            Config())
    assert rep["issues"] == [] and rep["usable"] is True


def test_short_recording_and_sample_rate_expectations(tmp_path):
    cfg = Config()
    short = load_audio(_write(tmp_path / "s.wav", tone(500, 0.3, 0.1), 16_000))
    assert any("duration" in i for i in inspect_recording(short, cfg)["issues"])
    rec = load_audio(_write(tmp_path / "r.wav", tone(500, 0.3, 1.0, 22_050), 22_050))
    rep = inspect_recording(rec, cfg, expected_sample_rate_hz=45_000)
    assert any("differs from expected" in i for i in rep["issues"])


def test_rate_above_a_configured_hardware_maximum_is_flagged(tmp_path):
    rec = load_audio(_write(tmp_path / "hi.wav", tone(500, 0.3, 1.0, 96_000), 96_000))
    cfg = Config()
    cfg.hardware.apollo_max_sample_rate_hz = 45_000.0
    assert any("exceeds" in i for i in inspect_recording(rec, cfg)["issues"])


def test_no_hardware_maximum_is_assumed_by_default(tmp_path):
    """The first real recordings use 51 200 Hz (above the 45 kS/s that was first assumed)."""
    rec = load_audio(_write(tmp_path / "r.wav", tone(500, 0.3, 2.0, 51_200), 51_200))
    rep = inspect_recording(rec, Config())
    assert rep["issues"] == [] and rep["usable"] is True
    assert rep["nyquist_hz"] == 25_600 and rep["effective_bandwidth_hz"] == pytest.approx(23_040)


def test_effective_bandwidth_reported(tmp_path):
    rec = load_audio(_write(tmp_path / "e.wav", tone(500, 0.3, 1.0, 45_000), 45_000))
    rep = inspect_recording(rec, Config())
    assert rep["nyquist_hz"] == 22_500
    assert rep["effective_bandwidth_hz"] == pytest.approx(20_250)


def test_save_audio_refuses_non_finite(tmp_path):
    x = tone(500, 0.3, 0.2)
    x[3] = np.inf
    with pytest.raises(ValueError):
        save_audio(tmp_path / "x.wav", x, 16_000)


@pytest.mark.parametrize("cell,expected", [
    ("", []), (None, []), (float("nan"), []), ("unlabelled", []),
    ("normal", ["normal"]), ("Lack of fusion", ["lack_of_fusion"]),
    ("porosity;crack", ["porosity", "crack"]), ("porosity; porosity", ["porosity"]),
])
def test_parse_labels(cell, expected):
    assert parse_labels(cell) == expected
