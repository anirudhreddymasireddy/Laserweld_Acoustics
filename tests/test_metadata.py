"""metadata.csv loading and consistency checks."""

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.config import Config
from src.data_loader import (
    draft_metadata_from_directory,
    load_metadata,
    raise_on_errors,
    validate_metadata,
)
from tests.conftest import tone


@pytest.fixture
def project(tmp_path):
    cfg = Config()
    cfg.paths.root = tmp_path
    cfg.paths.ensure()
    for name, fs in (("a.wav", 16_000), ("b.wav", 16_000)):
        sf.write(str(cfg.paths.raw / name), tone(500, 0.3, 2.0, fs), fs, subtype="FLOAT")
    return cfg


def _meta(rows):
    p = pd.DataFrame(rows)
    return p


def _write_csv(cfg, rows):
    pd.DataFrame(rows).to_csv(cfg.paths.metadata_csv, index=False)
    return load_metadata(cfg.paths.metadata_csv)


def msgs(issues, level=None):
    return [str(i) for i in issues if level is None or i.level == level]


def test_valid_metadata_has_no_errors(project):
    meta = _write_csv(project, [
        {"experiment_id": "A", "filename": "a.wav", "labels": "normal",
         "label_source": "visual + CT", "sample_rate_hz": 16_000},
        {"experiment_id": "B", "filename": "b.wav", "labels": "porosity;crack",
         "label_source": "metallography"}])
    issues = validate_metadata(meta, project)
    assert msgs(issues, "error") == []
    raise_on_errors(issues)


def test_missing_required_columns(project):
    pd.DataFrame([{"experiment_id": "A"}]).to_csv(project.paths.metadata_csv, index=False)
    with pytest.raises(ValueError, match="required"):
        load_metadata(project.paths.metadata_csv)
    with pytest.raises(FileNotFoundError):
        load_metadata(project.paths.root / "nope.csv")


def test_duplicate_ids_unknown_and_contradictory_labels(project):
    meta = _write_csv(project, [
        {"experiment_id": "A", "filename": "a.wav", "labels": "normal", "label_source": "x"},
        {"experiment_id": "A", "filename": "b.wav", "labels": "weird_defect", "label_source": "x"},
        {"experiment_id": "C", "filename": "a.wav", "labels": "normal;porosity",
         "label_source": "x"}])
    text = " ".join(msgs(validate_metadata(meta, project), "error"))
    assert "duplicate" in text
    assert "unknown label" in text
    assert "combined with other labels" in text
    with pytest.raises(ValueError):
        raise_on_errors(validate_metadata(meta, project))


def test_missing_file_and_sample_rate_mismatch(project):
    meta = _write_csv(project, [
        {"experiment_id": "A", "filename": "ghost.wav", "labels": "normal", "label_source": "x"},
        {"experiment_id": "B", "filename": "b.wav", "labels": "normal", "label_source": "x",
         "sample_rate_hz": 45_000}])
    text = " ".join(msgs(validate_metadata(meta, project), "error"))
    assert "file not found" in text
    assert "metadata sample_rate_hz=45000" in text and "FILE value is used" in text


def test_unlabelled_and_missing_label_source_are_warnings(project):
    meta = _write_csv(project, [
        {"experiment_id": "A", "filename": "a.wav", "labels": ""},
        {"experiment_id": "B", "filename": "b.wav", "labels": "normal", "label_source": ""}])
    issues = validate_metadata(meta, project)
    assert msgs(issues, "error") == []
    warn = " ".join(msgs(issues, "warning"))
    assert "unlabelled" in warn and "label_source" in warn


def test_interval_consistency(project):
    meta = _write_csv(project, [
        {"experiment_id": "A", "filename": "a.wav", "labels": "normal", "label_source": "x",
         "weld_start_s": 1.5, "weld_end_s": 1.0},
        {"experiment_id": "B", "filename": "b.wav", "labels": "normal", "label_source": "x",
         "weld_end_s": 99.0}])
    text = " ".join(msgs(validate_metadata(meta, project), "error"))
    assert "weld_end_s <= weld_start_s" in text
    assert "beyond file duration" in text


def test_defect_onset_without_defect_label_warns(project):
    meta = _write_csv(project, [
        {"experiment_id": "A", "filename": "a.wav", "labels": "normal", "label_source": "x",
         "defect_onset_s": 0.5}])
    assert "no defect label" in " ".join(msgs(validate_metadata(meta, project), "warning"))


def test_draft_metadata_never_invents_labels(project):
    draft = draft_metadata_from_directory(project.paths.raw)
    assert sorted(draft["experiment_id"]) == ["a", "b"]
    assert (draft["labels"] == "").all()
    assert set(draft["sample_rate_hz"]) == {16_000}


def test_synthetic_flag_roundtrip(project):
    meta = _write_csv(project, [
        {"experiment_id": "A", "filename": "a.wav", "labels": "normal", "label_source": "x",
         "is_synthetic": True}])
    assert bool(meta["is_synthetic"].iloc[0]) is True
    assert meta["weld_start_s"].isna().all()


def test_synthetic_generator_metadata_is_valid_and_flagged(synth_project):
    meta = load_metadata(synth_project.paths.metadata_csv)
    assert msgs(validate_metadata(meta, synth_project), "error") == []
    assert meta["is_synthetic"].all()
    assert meta["experiment_id"].str.startswith("SYNTH_").all()
    assert np.isin(meta["labels"].unique(), ["normal", "porosity", "incomplete_penetration", ""]).all()
