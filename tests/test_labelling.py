"""Metadata drafting from names, power-balance assessment and sub-folder recordings.
Needs numpy, pandas and soundfile (the pure parsing tests live in test_labelling_parse.py)."""

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

import main as cli
from src import pipeline as P
from src.config import Config
from src.data_loader import load_audio, load_metadata, recording_path, validate_metadata
from src.labelling import class_power_table, draft_metadata, write_draft
from src.training_common import assess_dataset, power_balance
from tests.conftest import TEST_FS, tone


def make_recordings(root, names):
    for rel in names:
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(f), tone(500, 0.3, 2.0), int(TEST_FS), subtype="FLOAT")


NAMES = ["500W/normal/a.wav", "400W/normal/a.wav", "500W/overline/a.wav",
         "300W_out_of_focus_2mm.wav", "mystery_500W.wav"]


@pytest.fixture
def raw_dir(tmp_path):
    cfg = Config()
    cfg.paths.root = tmp_path
    cfg.paths.ensure()
    make_recordings(cfg.paths.raw, NAMES)
    return cfg


def test_draft_metadata_fills_only_what_the_names_settle(raw_dir):
    meta, review = draft_metadata(raw_dir.paths.raw)
    m = meta.set_index("filename")
    assert m.loc["500W/normal/a.wav", "labels"] == "normal"
    assert m.loc["500W/overline/a.wav", "labels"] == "overline"
    assert m.loc["300W_out_of_focus_2mm.wav", "labels"] == "out_of_focus"
    assert m.loc["300W_out_of_focus_2mm.wav", "focus_position_mm"] == 2.0
    assert m.loc["400W/normal/a.wav", "laser_power_w"] == 400.0
    assert (m["sample_rate_hz"] == TEST_FS).all() and (~m["is_synthetic"]).all()
    assert m.loc["mystery_500W.wav", "labels"] == ""                       # not guessed
    assert m.loc["mystery_500W.wav", "label_source"] == ""
    assert list(review["filename"]) == ["mystery_500W.wav"]
    assert meta["experiment_id"].is_unique
    assert m.loc["500W/normal/a.wav", "label_source"].startswith("experiment record")
    assert "not an inspection result" in m.loc["500W/normal/a.wav", "label_source"]


def test_unreadable_audio_is_reported_not_dropped(raw_dir):
    (raw_dir.paths.raw / "400W_normal_broken.wav").write_bytes(b"not audio")
    meta, review = draft_metadata(raw_dir.paths.raw)
    assert "400W_normal_broken.wav" in set(meta["filename"])
    row = review[review["filename"] == "400W_normal_broken.wav"].iloc[0]
    assert "not readable" in row["problems"]


def test_write_draft_never_touches_metadata_csv(raw_dir):
    raw_dir.paths.metadata_csv.write_text("experiment_id,filename\nKEEP,me.wav\n")
    res = write_draft(raw_dir.paths.raw, raw_dir.paths.data)
    assert res["draft"].name == "metadata_draft.csv" and res["draft"].exists()
    assert res["review"].exists() and res["n_files"] == 5 and res["n_review"] == 1
    assert raw_dir.paths.metadata_csv.read_text() == "experiment_id,filename\nKEEP,me.wav\n"
    assert "DRAFT" in res["summary"]


def test_write_draft_with_no_recordings_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="no audio files"):
        write_draft(tmp_path / "empty", tmp_path)


def test_draft_is_valid_metadata_once_reviewed(raw_dir):
    write_draft(raw_dir.paths.raw, raw_dir.paths.data)
    meta = load_metadata(raw_dir.paths.data / "metadata_draft.csv")
    errors = [i for i in validate_metadata(meta, raw_dir) if i.level == "error"]
    assert errors == []                                   # files resolve inside sub-folders too
    assert meta["is_synthetic"].eq(False).all()


def test_class_power_table(raw_dir):
    meta, _ = draft_metadata(raw_dir.paths.raw)
    t = class_power_table(meta)
    assert t.loc["normal", "500 W"] == 1 and t.loc["normal", "400 W"] == 1
    assert t.loc["overline", "500 W"] == 1 and t.loc["unlabelled", "500 W"] == 1


# ------------------------------------------------------------ power confounding
def _welds(spec):
    """spec: {class: [powers]} -> one row per weld."""
    rows = [{"experiment_id": f"{c}{i}", "y_label": c, "laser_power_w": p}
            for c, ps in spec.items() for i, p in enumerate(ps)]
    return pd.DataFrame(rows)


def test_power_balance_detects_disjoint_powers():
    table, notes = power_balance(_welds({"normal": [500, 500, 500], "overline": [300, 300, 300]}),
                                 ["normal", "overline"])
    assert table == {"normal": {"500 W": 3}, "overline": {"300 W": 3}}
    assert any("CONFOUNDING" in n and "normal vs overline" in n for n in notes)


def test_power_balance_accepts_shared_powers_and_bins_small_differences():
    spec = {"normal": [500, 400, 300, 499.0], "overline": [500, 400, 300, 301.5],
            "out_of_focus": [500, 400, 300, 398]}
    table, notes = power_balance(_welds(spec), list(spec))
    assert notes == []
    assert table["normal"] == {"300 W": 1, "400 W": 1, "500 W": 2}


def test_power_balance_reports_missing_power():
    table, notes = power_balance(_welds({"normal": [None, None], "overline": [None, None]})
                                 , ["normal", "overline"])
    assert table == {} and "missing for all welds" in notes[0]
    partial = _welds({"normal": [500, None], "overline": [500, 400]})
    _, notes = power_balance(partial, ["normal", "overline"])
    assert any("missing for 1" in n for n in notes)


@pytest.mark.slow
def test_assessment_reports_power_balance(features, synth_project):
    d = features.copy()
    d.loc[d["labels"] == "normal", "laser_power_w"] = 500.0
    d.loc[d["labels"] == "porosity", "laser_power_w"] = 300.0
    d.loc[d["labels"] == "incomplete_penetration", "laser_power_w"] = 500.0
    a = assess_dataset(d, synth_project)
    assert any("CONFOUNDING" in n for n in a.notes)
    md = a.to_markdown()
    assert "laser power" in md and "| class | 300 W | 500 W |" in md
    assert "| porosity | 4 | 0 |" in md and "| normal | 0 | 8 |" in md
    assert a.power_table["porosity"] == {"300 W": 4}
    d.loc[d["labels"] == "porosity", "laser_power_w"] = 500.0
    assert not any("CONFOUNDING" in n for n in assess_dataset(d, synth_project).notes)


# ------------------------------------------------- recordings stored in sub-folders
@pytest.mark.slow
def test_pipeline_handles_recordings_in_subfolders(raw_dir):
    cfg = raw_dir
    cfg.noise.enabled = False
    write_draft(cfg.paths.raw, cfg.paths.data)
    meta = load_metadata(cfg.paths.data / "metadata_draft.csv")
    meta = meta[meta["labels"] != ""]
    log = P.process_dataset(meta, cfg, make_figures=False)
    assert (log["status"] == "ok").all()
    cleaned = cfg.paths.cleaned / "500W" / "normal" / "a.wav"
    assert cleaned.exists() and cleaned.with_suffix(".processing.json").exists()
    row = meta[meta["filename"] == "500W/normal/a.wav"].iloc[0]
    np.testing.assert_allclose(load_audio(recording_path(row, cfg, "cleaned")).samples,
                               load_audio(recording_path(row, cfg, "raw")).samples, atol=1e-6)
    from src.segmentation import build_window_table
    windows, _, skipped = build_window_table(meta, cfg)
    assert not skipped and set(windows["experiment_id"]) == set(meta["experiment_id"])
    assert windows["laser_power_w"].notna().all()


def test_cli_label_draft(raw_dir, capsys):
    rc = cli.main(["label-draft", "--root", str(raw_dir.paths.root)])
    out = capsys.readouterr().out
    assert rc == 0 and "DRAFT" in out and "needs review" in out.lower()
    assert (raw_dir.paths.data / "metadata_draft.csv").exists()
