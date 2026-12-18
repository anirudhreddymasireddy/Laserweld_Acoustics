"""Metadata drafting from names, power-balance assessment and sub-folder recordings.
Needs numpy, pandas and soundfile (the pure parsing tests live in test_labelling_parse.py)."""

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

import main as cli
from src import pipeline as P
from src.config import Config, SegmentationConfig
from src.data_loader import load_audio, load_metadata, recording_path, validate_metadata
from src.labelling import LabelRules, class_power_table, draft_metadata, write_draft
from src.segmentation import window_table_from_signal
from src.training_common import (
    InsufficientDataError,
    assert_no_leakage,
    assess_dataset,
    grouped_split,
    make_group_cv,
    power_balance,
)
from tests.conftest import TEST_FS, tone

NO_GROUP = LabelRules(group_patterns=[])      # the file names in these tests carry no EXP id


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
    meta, review = draft_metadata(raw_dir.paths.raw, NO_GROUP)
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
    meta, review = draft_metadata(raw_dir.paths.raw, NO_GROUP)
    assert "400W_normal_broken.wav" in set(meta["filename"])
    row = review[review["filename"] == "400W_normal_broken.wav"].iloc[0]
    assert "not readable" in row["problems"]


def test_write_draft_never_touches_metadata_csv(raw_dir):
    raw_dir.paths.metadata_csv.write_text("experiment_id,filename\nKEEP,me.wav\n")
    res = write_draft(raw_dir.paths.raw, raw_dir.paths.data, NO_GROUP)
    assert res["draft"].name == "metadata_draft.csv" and res["draft"].exists()
    assert res["review"].exists() and res["n_files"] == 5 and res["n_review"] == 1
    assert raw_dir.paths.metadata_csv.read_text() == "experiment_id,filename\nKEEP,me.wav\n"
    assert "DRAFT" in res["summary"]


def test_write_draft_with_no_recordings_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="no audio files"):
        write_draft(tmp_path / "empty", tmp_path)


def test_draft_is_valid_metadata_once_reviewed(raw_dir):
    write_draft(raw_dir.paths.raw, raw_dir.paths.data, NO_GROUP)
    meta = load_metadata(raw_dir.paths.data / "metadata_draft.csv")
    errors = [i for i in validate_metadata(meta, raw_dir) if i.level == "error"]
    assert errors == []                                   # files resolve inside sub-folders too
    assert meta["is_synthetic"].eq(False).all()


def test_class_power_table(raw_dir):
    meta, _ = draft_metadata(raw_dir.paths.raw, NO_GROUP)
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
    write_draft(cfg.paths.raw, cfg.paths.data, NO_GROUP)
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


# ------------------------------------------------------------ groups (experiments)
def test_draft_reads_experiment_groups_and_counts_independent_groups(tmp_path):
    root = tmp_path / "raw"
    names = ["500W/successful/EXP-201_successful_500_001.wav",
             "500W/successful/EXP-201_successful_500_002.wav",
             "500W/fail/over line/EXP-401_fail_500_001.wav",
             "500W/fail/out of focus/EXP-400_fail_500_001.wav"]
    make_recordings(root, names)
    meta, review = draft_metadata(root)
    assert review.empty
    m = meta.set_index("filename")
    assert m.loc[names[0], "group_id"] == m.loc[names[1], "group_id"] == "EXP-201@500W"
    assert sorted(meta["labels"]) == ["normal", "normal", "out_of_focus", "overline"]
    assert class_power_table(meta).loc["normal", "500 W"] == 2            # recordings
    assert class_power_table(meta, unit="group").loc["normal", "500 W"] == 1   # one experiment


def test_metadata_group_id_defaults_and_mixed_label_warning(raw_dir):
    rows = [
        {"experiment_id": "A", "filename": "500W/normal/a.wav", "group_id": "EXP-1",
         "labels": "normal", "label_source": "x"},
        {"experiment_id": "B", "filename": "400W/normal/a.wav", "group_id": "EXP-1",
         "labels": "overline", "label_source": "x"},
        {"experiment_id": "C", "filename": "500W/overline/a.wav", "labels": "overline",
         "label_source": "x"}]
    pd.DataFrame(rows).to_csv(raw_dir.paths.metadata_csv, index=False)
    meta = load_metadata(raw_dir.paths.metadata_csv)
    assert list(meta["group_id"]) == ["EXP-1", "EXP-1", "C"]           # blank -> own recording
    issues = validate_metadata(meta, raw_dir)
    assert any("different labels" in str(i) for i in issues)


def test_window_table_carries_group_id():
    seg = SegmentationConfig()
    t = window_table_from_signal(5000, 1000.0, "rec1", seg, None,
                                 {"group_id": "EXP-7", "labels": "normal"})
    assert (t["group_id"] == "EXP-7").all() and (t["experiment_id"] == "rec1").all()
    assert (window_table_from_signal(5000, 1000.0, "rec2", seg, None,
                                     {"labels": "normal"})["group_id"] == "rec2").all()
    assert (window_table_from_signal(5000, 1000.0, "rec3", seg, None,
                                     {"group_id": float("nan")})["group_id"] == "rec3").all()


def group_rows(spec):
    """spec: [(group, label, n_recordings)] -> window rows (4 windows per recording)."""
    rows = [{"experiment_id": f"{g}_r{r}", "group_id": g, "labels": lab, "y_label": lab,
             "window_index": w} for g, lab, n in spec for r in range(n) for w in range(4)]
    return pd.DataFrame(rows)


SPEC = ([(f"EXP-{i}", "normal", 3) for i in range(1, 7)]
        + [(f"EXP-{i}", "overline", 3) for i in range(11, 17)])


def test_split_keeps_every_recording_of_a_group_together():
    df = group_rows(SPEC)
    sp = grouped_split(df, Config(), need_val=True)
    groups = {k: set(v) for k, v in sp.group_ids().items()}
    recs = {k: set(v) for k, v in sp.ids().items()}
    assert groups["train"] and groups["val"] and groups["test"]
    assert not (groups["train"] & groups["test"]) and not (groups["train"] & groups["val"])
    assert not (groups["val"] & groups["test"]) and not (recs["train"] & recs["test"])
    assert len(sp.train) + len(sp.val) + len(sp.test) == len(df)
    for part, name in ((sp.train, "train"), (sp.val, "val"), (sp.test, "test")):
        for g in groups[name]:                       # ALL recordings of the group are present
            assert set(df.loc[df["group_id"] == g, "experiment_id"]) <= set(part["experiment_id"])


def test_leakage_check_catches_a_group_straddling_partitions():
    df = group_rows([("EXP-1", "normal", 2)])
    a, b = df[df["experiment_id"] == "EXP-1_r0"], df[df["experiment_id"] == "EXP-1_r1"]
    with pytest.raises(AssertionError, match="group_id"):
        assert_no_leakage(a, b)                      # different files, same experiment


def test_group_with_recordings_of_different_labels_is_refused():
    df = group_rows(SPEC)
    df.loc[df["experiment_id"] == "EXP-1_r1", "y_label"] = "overline"
    with pytest.raises(ValueError, match="different labels"):
        grouped_split(df, Config())


def test_split_needs_at_least_two_groups_per_class_even_with_many_recordings():
    df = group_rows([("EXP-1", "normal", 30), ("EXP-2", "normal", 30), ("EXP-3", "overline", 30)])
    with pytest.raises(InsufficientDataError, match="overline"):
        grouped_split(df, Config())                  # 30 recordings, but ONE overline experiment


def test_group_cv_folds_never_share_a_group():
    df = group_rows(SPEC)
    cfg = Config()
    cfg.split.cv_folds = 3
    folds = make_group_cv(df, cfg)
    assert folds is not None and len(folds) == 3
    for tr, va in folds:
        assert not (set(df.iloc[tr]["group_id"]) & set(df.iloc[va]["group_id"]))


@pytest.mark.slow
def test_assessment_counts_groups_not_recordings(features, synth_project):
    d = features.copy()
    d.loc[d["experiment_id"].isin(["SYNTH_N001", "SYNTH_N002"]), "group_id"] = "G1"
    a = assess_dataset(d, synth_project)
    assert a.n_recordings == 18 and a.n_experiments == 17
    assert a.experiments_per_class["normal"] == 7 and "independent groups" in a.to_markdown()
    d.loc[d["experiment_id"].isin(["SYNTH_N003", "SYNTH_P001"]), "group_id"] = "G2"
    bad = assess_dataset(d, synth_project)
    assert not bad.supervised_ok and any("different labels" in b for b in bad.supervised_blockers)
