"""Pipeline integration: raw data are preserved, processing is documented, CLI behaves."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

import main as cli
from src import pipeline as P
from src.config import Config
from src.data_loader import load_audio, load_metadata
from src.preprocessing import clean_recording, ensure_uniform_sample_rate, resample_signal
from tests.conftest import TEST_FS, tone

pytestmark = pytest.mark.slow


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_raw_recordings_are_never_modified(synth_project):
    raw = sorted(synth_project.paths.raw.glob("*.wav"))
    before = {p.name: sha(p) for p in raw}
    P.stage_clean(synth_project, overwrite=True)
    P.stage_window(synth_project)
    assert {p.name: sha(p) for p in raw} == before
    assert len(raw) == 18


def test_cleaned_files_and_processing_logs_exist(synth_project):
    meta = load_metadata(synth_project.paths.metadata_csv)
    for _, r in meta.iterrows():
        cleaned = synth_project.paths.cleaned / f"{r['experiment_id']}.wav"
        side = cleaned.with_suffix(".processing.json")
        assert cleaned.exists() and side.exists(), r["experiment_id"]
        log = json.loads(side.read_text())
        assert log["method_summary"] and "description" in log and log["steps"]
        assert log["raw_sample_rate_hz"] == TEST_FS and log["is_synthetic"] is True
        raw = load_audio(synth_project.paths.raw / r["filename"])
        out = load_audio(cleaned)
        assert out.sample_rate == raw.sample_rate and out.n_samples == raw.n_samples
    table = pd.read_csv(synth_project.paths.processed / "preprocessing_log.csv")
    assert (table["status"] == "ok").all()
    assert table["description"].str.contains("dc_removal").all()


def test_cleaning_changes_the_signal_and_reduces_background(synth_project):
    eid = "SYNTH_N001"
    raw = load_audio(synth_project.paths.raw / f"{eid}.wav").samples
    out = load_audio(synth_project.paths.cleaned / f"{eid}.wav").samples
    assert not np.allclose(raw, out)
    lead = slice(0, int(0.8 * TEST_FS))                         # background-only section
    assert np.std(out[lead]) < np.std(raw[lead])
    assert abs(np.mean(out)) < abs(np.mean(raw))                # DC offset removed (0.002 in raw)


def test_noise_reduction_can_be_disabled_for_the_whole_dataset(synth_project, tmp_path):
    cfg = synth_project.copy()
    cfg.noise.enabled = False
    cfg.paths.root = tmp_path / "copy"
    cfg.paths.ensure()
    meta = load_metadata(synth_project.paths.metadata_csv).head(2)
    for f in meta["filename"]:
        (cfg.paths.raw / f).write_bytes((synth_project.paths.raw / f).read_bytes())
    log = P.process_dataset(meta, cfg, make_figures=False)
    assert (log["status"] == "ok").all() and (log["processing"] == "none").all()
    for f in meta["filename"]:
        a = load_audio(cfg.paths.raw / f).samples
        b = load_audio(cfg.paths.cleaned / f).samples
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_unusable_files_are_reported_not_dropped_silently(synth_project, tmp_path):
    cfg = synth_project.copy()
    cfg.paths.root = tmp_path / "bad"
    cfg.paths.ensure()
    sf.write(str(cfg.paths.raw / "silent.wav"), np.zeros(int(2 * TEST_FS)), int(TEST_FS),
             subtype="FLOAT")
    (cfg.paths.raw / "corrupt.wav").write_bytes(b"not a wav file at all")
    meta = pd.DataFrame({"experiment_id": ["S", "C", "M"],
                         "filename": ["silent.wav", "corrupt.wav", "missing.wav"],
                         "labels": ["normal"] * 3, "label_source": ["x"] * 3})
    meta.to_csv(cfg.paths.metadata_csv, index=False)
    log = P.process_dataset(load_metadata(cfg.paths.metadata_csv), cfg, make_figures=False)
    assert list(log["status"]) == ["skipped"] * 3 and log["issues"].str.len().gt(0).all()
    assert not list(cfg.paths.cleaned.glob("*.wav"))


def test_existing_cleaned_files_are_kept_unless_overwrite(synth_project):
    log = P.stage_clean(synth_project, overwrite=False)
    assert (log["status"] == "kept_existing").all()


def test_uniform_sample_rate_check():
    assert ensure_uniform_sample_rate([16000, 16000.2]) == pytest.approx(16000, abs=0.5)
    with pytest.raises(ValueError, match="different sampling rates"):
        ensure_uniform_sample_rate([16000, 45000])
    assert ensure_uniform_sample_rate([16000, 45000], require=False) > 0
    with pytest.raises(ValueError):
        ensure_uniform_sample_rate([])


def test_resampling_changes_rate_and_keeps_tone_frequency():
    x = tone(1000, 0.5, 1.0, 16_000)
    y = resample_signal(x, 16_000, 8_000)
    assert y.size == 8_000
    f = np.fft.rfftfreq(y.size, 1 / 8_000)
    assert f[np.argmax(np.abs(np.fft.rfft(y)))] == pytest.approx(1000, abs=2)
    np.testing.assert_allclose(resample_signal(x, 16_000, 16_000), x)


def test_clean_recording_resamples_to_target_rate(synth_project):
    cfg = synth_project.copy()
    cfg.preprocess.target_sample_rate_hz = 8_000.0
    rec = load_audio(synth_project.paths.raw / "SYNTH_N001.wav")
    out = clean_recording(rec, None, cfg)
    assert out["sample_rate"] == 8_000.0 and out["resampled_from"] == TEST_FS
    assert out["cleaned"].size == out["original"].size == int(rec.n_samples / 2)


def test_stage_inspect_reports_quality(synth_project):
    res = P.stage_inspect(synth_project, n_plots=1)
    assert res["n_errors"] == 0 and res["n_unusable"] == 0
    insp = pd.read_csv(synth_project.paths.inspection_csv)
    assert len(insp) == 18 and (insp["sample_rate_hz"] == TEST_FS).all()
    assert list(synth_project.paths.figures.glob("overview_*.png"))


def test_stage_assess_and_cli(synth_project, capsys):
    rc = cli.main(["assess", "--root", str(synth_project.paths.root)])
    out = capsys.readouterr().out
    assert rc == 0 and "Dataset assessment" in out and "SUPPORTED" in out
    assert (synth_project.paths.reports / "dataset_assessment.md").exists()


def test_cli_train_and_compare(synth_project, capsys):
    rc = cli.main(["train", "--root", str(synth_project.paths.root),
                   "--models", "decision_tree", "anomaly",
                   "--set", "decision_tree.max_depth=3"])
    assert rc == 0
    comp = pd.read_csv(synth_project.paths.reports / "model_comparison.csv")
    assert {"decision_tree", "isolation_forest"} <= set(comp["model"])
    assert comp["is_synthetic"].all()
    md = (synth_project.paths.reports / "model_comparison.md").read_text()
    assert "SYNTHETIC DATA" in md and "EXPERIMENTAL" in md
    cli.main(["compare", "--root", str(synth_project.paths.root)])
    assert "decision_tree" in capsys.readouterr().out


def test_train_refuses_when_there_are_no_labels(synth_project, tmp_path, capsys):
    cfg = synth_project.copy()
    cfg.paths.root = tmp_path / "unl"
    cfg.paths.ensure()
    feats = pd.read_csv(synth_project.paths.features_csv, keep_default_na=False)
    feats["labels"] = ""
    feats.to_csv(cfg.paths.features_csv, index=False)
    res = P.stage_train(cfg, ["decision_tree", "random_forest", "anomaly"])
    assert {r["status"] for r in res.values()} == {"refused"}
    assert "labelled" in res["decision_tree"]["reason"] or "not supported" in res["decision_tree"]["reason"]


def test_cli_stops_cleanly_on_missing_metadata(tmp_path, capsys):
    rc = cli.main(["inspect", "--root", str(tmp_path)])
    assert rc == 1 and "STOPPED" in capsys.readouterr().err


def test_cli_rejects_bad_override(tmp_path):
    with pytest.raises((SystemExit, KeyError)):
        cli.main(["init", "--root", str(tmp_path), "--set", "noise.nonexistent=1"])


def test_init_creates_template_only_once(tmp_path):
    cfg = Config()
    cfg.paths.root = tmp_path
    assert P.stage_init(cfg)["created"] is True
    assert P.stage_init(cfg)["created"] is False
    assert list(pd.read_csv(cfg.paths.metadata_csv).columns)[:2] == ["experiment_id", "filename"]
