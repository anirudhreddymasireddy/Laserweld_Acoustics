"""Per-file amplitude factor (undoing an export normalisation). Needs numpy / pandas / soundfile."""

import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.config import Config
from src.data_loader import (
    amplitude_scale_for_row,
    inspect_recording,
    load_audio,
    load_metadata,
    validate_metadata,
)
from src.inference import analyse_recording
from src.preprocessing import process_dataset
from src.segmentation import build_window_table, iter_experiment_signals
from tests.conftest import TEST_FS, tone


def test_amplitude_scale_for_row():
    cfg = Config()
    assert amplitude_scale_for_row({"amplitude_scale": 3.0}, cfg) is None     # default: not applied
    cfg.load.amplitude_scale = "from_metadata"
    assert amplitude_scale_for_row({"amplitude_scale": 3.0}, cfg) == 3.0
    for bad in (None, float("nan"), 0.0, -1.0, "x", float("inf")):
        with pytest.raises(ValueError, match="amplitude_scale is required"):
            amplitude_scale_for_row({"amplitude_scale": bad}, cfg)


def test_config_rejects_unknown_mode():
    cfg = Config()
    cfg.load.amplitude_scale = "multiply"
    with pytest.raises(ValueError):
        cfg.validate()


def test_peak_normalised_files_are_reported_only_while_unscaled(tmp_path):
    x = tone(500, 1.0, 1.0)
    x = x / np.max(np.abs(x))
    sf.write(str(tmp_path / "n.wav"), x, int(TEST_FS), subtype="FLOAT")
    rec = load_audio(tmp_path / "n.wav")
    cfg = Config()
    issues = inspect_recording(rec, cfg)["issues"]
    assert any("peak-normalised" in i for i in issues)
    assert inspect_recording(rec, cfg)["usable"] is True
    cfg.load.amplitude_scale = "from_metadata"
    assert not any("peak-normalised" in i for i in inspect_recording(rec, cfg)["issues"])


@pytest.fixture
def scaled_project(tmp_path):
    cfg = Config()
    cfg.paths.root = tmp_path
    cfg.paths.ensure()
    cfg.noise.enabled = False
    cfg.interference.enabled = False
    rng = np.random.default_rng(0)
    for name in ("a_(2.0).wav", "b_(0.5).wav"):
        x = 0.1 * rng.standard_normal(int(3 * TEST_FS))
        sf.write(str(cfg.paths.raw / name), x / np.max(np.abs(x)), int(TEST_FS), subtype="FLOAT")
    pd.DataFrame([
        {"experiment_id": "A", "filename": "a_(2.0).wav", "labels": "normal", "label_source": "x",
         "amplitude_scale": 2.0},
        {"experiment_id": "B", "filename": "b_(0.5).wav", "labels": "normal", "label_source": "x",
         "amplitude_scale": 0.5}]).to_csv(cfg.paths.metadata_csv, index=False)
    return cfg


def test_cleaning_applies_the_factor_and_records_it(scaled_project):
    cfg = scaled_project
    cfg.load.amplitude_scale = "from_metadata"
    meta = load_metadata(cfg.paths.metadata_csv)
    assert [i for i in validate_metadata(meta, cfg) if i.level == "error"] == []
    log = process_dataset(meta, cfg, make_figures=False)
    assert (log["status"] == "ok").all() and list(log["amplitude_scale_applied"]) == [2.0, 0.5]
    for name, f in (("a_(2.0)", 2.0), ("b_(0.5)", 0.5)):
        raw = load_audio(cfg.paths.raw / f"{name}.wav").samples
        cleaned = load_audio(cfg.paths.cleaned / f"{name}.wav").samples
        np.testing.assert_allclose(cleaned, f * raw, rtol=1e-5, atol=1e-6)
        side = json.loads((cfg.paths.cleaned / f"{name}.processing.json").read_text())
        assert side["amplitude_scale_applied"] == f
    raw_before = load_audio(cfg.paths.raw / "a_(2.0).wav").samples
    assert np.max(np.abs(raw_before)) == pytest.approx(1.0)          # raw file untouched


def test_changing_the_setting_re_cleans_instead_of_keeping_stale_files(scaled_project):
    cfg = scaled_project
    meta = load_metadata(cfg.paths.metadata_csv)
    cfg.load.amplitude_scale = "from_metadata"
    process_dataset(meta, cfg, make_figures=False)
    cfg.load.amplitude_scale = "none"
    log = process_dataset(meta, cfg, overwrite=False, make_figures=False)
    assert (log["status"] == "ok").all()                             # not "kept_existing"
    raw = load_audio(cfg.paths.raw / "a_(2.0).wav").samples
    np.testing.assert_allclose(load_audio(cfg.paths.cleaned / "a_(2.0).wav").samples, raw,
                               rtol=1e-5, atol=1e-6)
    assert (process_dataset(meta, cfg, overwrite=False, make_figures=False)["status"]
            == "kept_existing").all()                                # same setting: kept


def test_missing_factor_is_an_error_not_a_silent_skip(scaled_project):
    cfg = scaled_project
    cfg.load.amplitude_scale = "from_metadata"
    df = pd.read_csv(cfg.paths.metadata_csv)
    df.loc[1, "amplitude_scale"] = np.nan
    df.to_csv(cfg.paths.metadata_csv, index=False)
    meta = load_metadata(cfg.paths.metadata_csv)
    assert any("amplitude_scale is required" in str(i) for i in validate_metadata(meta, cfg))
    log = process_dataset(meta, cfg, make_figures=False).set_index("experiment_id")
    assert log.loc["A", "status"] == "ok" and log.loc["B", "status"] == "error"


def test_features_from_raw_files_are_scaled_too(scaled_project):
    cfg = scaled_project
    cfg.load.amplitude_scale = "from_metadata"
    cfg.features.source = "raw"
    meta = load_metadata(cfg.paths.metadata_csv)
    windows, _, skipped = build_window_table(meta, cfg, source="raw")
    assert not skipped and set(windows["amplitude_scale"]) == {2.0, 0.5}
    peaks = {eid: float(np.max(np.abs(x))) for eid, _, x, _ in
             iter_experiment_signals(windows, cfg, "raw")}
    assert peaks == {"A": pytest.approx(2.0), "B": pytest.approx(0.5)}


def test_inference_reads_the_factor_from_the_file_name(scaled_project):
    cfg = scaled_project
    plain = analyse_recording(cfg.paths.raw / "a_(2.0).wav", [], cfg)
    cfg.load.amplitude_scale = "from_metadata"
    scaled = analyse_recording(cfg.paths.raw / "a_(2.0).wav", [], cfg)
    ratio = scaled.windows["td_rms"].to_numpy() / plain.windows["td_rms"].to_numpy()
    np.testing.assert_allclose(ratio, 2.0, rtol=1e-6)
    sf.write(str(cfg.paths.raw / "nofactor.wav"), tone(500, 0.5, 2.0), int(TEST_FS), subtype="FLOAT")
    with pytest.raises(ValueError, match="amplitude_scale is required"):
        analyse_recording(cfg.paths.raw / "nofactor.wav", [], cfg)
