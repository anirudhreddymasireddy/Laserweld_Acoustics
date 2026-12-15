"""Configuration, bandwidth handling and defaults."""

import pytest
import yaml

from src.config import Config, HardwareConfig


def test_defaults_do_not_filter_blindly():
    cfg = Config()
    assert cfg.noise.highpass_hz is None
    assert cfg.noise.lowpass_hz is None
    assert cfg.noise.bandpass_hz is None
    assert cfg.noise.notch_hz == []
    assert cfg.noise.auto_notch is False
    assert cfg.segmentation.window_s == 0.5
    assert cfg.segmentation.overlap == 0.5


def test_effective_bandwidth_never_exceeds_nyquist():
    hw = HardwareConfig()
    assert hw.effective_bandwidth_hz(45_000) == pytest.approx(0.5 * 45_000 * 0.9)
    for fs in (8_000, 16_000, 22_050, 45_000, 96_000):
        assert hw.effective_bandwidth_hz(fs) <= fs / 2


def test_microphone_bandwidth_does_not_extend_beyond_sampling_limit():
    hw = HardwareConfig(microphone_bandwidth_hz=100_000.0)
    assert hw.effective_bandwidth_hz(45_000) == pytest.approx(20_250.0)   # not 100 kHz
    hw2 = HardwareConfig(microphone_bandwidth_hz=5_000.0)
    assert hw2.effective_bandwidth_hz(45_000) == pytest.approx(5_000.0)


def test_analysis_max_hz_override():
    assert HardwareConfig(analysis_max_hz=10_000).effective_bandwidth_hz(45_000) == 10_000


def test_invalid_sample_rate_raises():
    with pytest.raises(ValueError):
        HardwareConfig().effective_bandwidth_hz(0)


def test_from_dict_rejects_unknown_keys():
    with pytest.raises(KeyError):
        Config.from_dict({"segmentation": {"window": 1.0}})   # typo of window_s


def test_from_dict_and_set_override():
    cfg = Config.from_dict({"segmentation": {"window_s": 0.25, "overlap": 0.75}})
    assert cfg.segmentation.window_s == 0.25
    cfg.set("noise.method", "wiener")
    assert cfg.noise.method == "wiener"
    with pytest.raises(KeyError):
        cfg.set("noise.nonexistent", 1)


def test_yaml_roundtrip(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"noise": {"enabled": False}, "split": {"seed": 7}}))
    cfg = Config.from_file(p)
    assert cfg.noise.enabled is False
    assert cfg.split.seed == 7
    with pytest.raises(FileNotFoundError):
        Config.from_file(tmp_path / "missing.yaml")


@pytest.mark.parametrize("path,value", [
    ("segmentation.overlap", 1.0), ("segmentation.window_s", 0.0),
    ("noise.method", "magic"), ("features.source", "other"),
    ("split.test_size", 1.5), ("hardware.anti_alias_guard_fraction", 0.0),
])
def test_validate_rejects_bad_values(path, value):
    cfg = Config()
    cfg.set(path, value)
    with pytest.raises(ValueError):
        cfg.validate()


def test_load_config_field_not_shadowed():
    cfg = Config()
    assert hasattr(cfg.load, "channel")      # the LoadConfig section, not a method
