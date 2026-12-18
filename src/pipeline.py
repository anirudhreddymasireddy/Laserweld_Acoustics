"""Stage functions that connect the modules into a reproducible workflow.

Stages (each can be run alone from ``main.py``)
-----------------------------------------------
init          create folders and an empty ``data/metadata.csv`` template
label-draft   draft metadata (labels, laser power) from file/folder names, plus a review list
synth         write a SYNTHETIC test dataset (software testing only)
inspect       validate metadata, quality-check every recording, overview plots
clean         raw -> cleaned recordings (+ processing log per file)
window        sliding-window table (``data/processed/windows.csv``)
features      feature table (``data/processed/features.csv``)
spectrograms  fixed-size spectrograms (+ example images)
assess        decide whether the data can support supervised / anomaly models
train         train the selected models (refuses when data are insufficient)
explain       permutation importance + SHAP for the trained tree models
compare       model comparison table
all           everything above in order

Every stage returns a small dict and prints plain-language messages; refusals
(for example "only normal welds available") are reported, not hidden.
"""

from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from .config import Config
from .data_loader import (
    REQUIRED_METADATA_COLUMNS,
    OPTIONAL_METADATA_COLUMNS,
    inspect_dataset,
    load_audio,
    load_metadata,
    channel_for_row,
    recording_path,
    validate_metadata,
)
from .evaluation import SYNTHETIC_WARNING, write_comparison
from .feature_extraction import extract_features, feature_columns, feature_quality_report, save_features
from .preprocessing import ensure_uniform_sample_rate, process_dataset
from .segmentation import build_window_table, check_sequence, segmentation_summary
from .training_common import (
    InsufficientDataError,
    assess_dataset,
    load_features,
    write_assessment,
)

logger = logging.getLogger(__name__)

ALL_MODELS = ("decision_tree", "random_forest", "xgboost", "anomaly", "cnn_1d", "cnn_2d")


def _say(msg: str = "") -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
def stage_init(cfg: Config) -> Dict[str, Any]:
    cfg.paths.ensure()
    created = False
    if not cfg.paths.metadata_csv.exists():
        cols = REQUIRED_METADATA_COLUMNS + OPTIONAL_METADATA_COLUMNS
        pd.DataFrame(columns=cols).to_csv(cfg.paths.metadata_csv, index=False)
        created = True
    _say(f"project root: {cfg.paths.root}")
    _say(f"metadata template {'created' if created else 'already exists'}: "
         f"{cfg.paths.metadata_csv}")
    return {"metadata": str(cfg.paths.metadata_csv), "created": created}


def stage_synth(root: Optional[Path] = None, seed: int = 0) -> Config:
    from .synthetic_data import SyntheticSpec, generate_synthetic_dataset, synthetic_config
    cfg = synthetic_config(root)
    cfg.paths.ensure()
    meta = generate_synthetic_dataset(cfg.paths.root, SyntheticSpec(seed=seed))
    _say(SYNTHETIC_WARNING)
    _say(f"wrote {len(meta)} synthetic recordings to {cfg.paths.raw}")
    return cfg


def stage_label_draft(cfg: Config, rules_path: Optional[str] = None) -> Dict[str, Any]:
    """Draft metadata from the file/folder names in ``data/raw`` (never overwrites
    ``metadata.csv``; writes ``metadata_draft.csv`` and ``label_review.csv``)."""
    from .labelling import LabelRules, write_draft
    rules = LabelRules.from_file(rules_path) if rules_path else LabelRules()
    res = write_draft(cfg.paths.raw, cfg.paths.data, rules)
    _say(res["summary"])
    _say(f"\nwritten: {res['draft']}\n         {res['review']}")
    return res


def _load_meta(cfg: Config) -> pd.DataFrame:
    meta = load_metadata(cfg.paths.metadata_csv)
    if meta.empty:
        raise InsufficientDataError(
            f"{cfg.paths.metadata_csv} has no rows. Add one row per welding experiment "
            "(see README, 'Importing Apollo recordings').")
    return meta


def stage_inspect(cfg: Config, n_plots: int = 3) -> Dict[str, Any]:
    cfg.paths.ensure()
    meta = _load_meta(cfg)
    issues = validate_metadata(meta, cfg)
    for i in issues:
        _say(str(i))
    insp = inspect_dataset(meta, cfg)
    insp.to_csv(cfg.paths.inspection_csv, index=False)
    n_bad = int((~insp["usable"].fillna(False).astype(bool)).sum())
    _say(f"{len(meta)} recordings, {n_bad} unusable; report: {cfg.paths.inspection_csv}")
    if n_plots:
        from .visualization import plot_overview, save_figure
        for _, r in meta.head(n_plots).iterrows():
            try:
                rec = load_audio(recording_path(r, cfg, "raw"), channel_for_row(r, cfg))
            except Exception as exc:
                _say(f"  cannot plot {r['experiment_id']}: {exc}")
                continue
            save_figure(plot_overview(rec, cfg, title=str(r["experiment_id"])),
                        cfg.paths.figures / f"overview_{r['experiment_id']}.png")
    errors = [i for i in issues if i.level == "error"]
    return {"n_errors": len(errors), "n_warnings": len(issues) - len(errors),
            "n_unusable": n_bad}


def stage_clean(cfg: Config, overwrite: Optional[bool] = None) -> pd.DataFrame:
    meta = _load_meta(cfg)
    errors = [i for i in validate_metadata(meta, cfg) if i.level == "error"]
    if errors:
        raise ValueError("metadata errors must be fixed first:\n"
                         + "\n".join(str(e) for e in errors))
    log = process_dataset(meta, cfg, overwrite=overwrite)
    _say(log.groupby("status").size().to_string())
    if "voices_flagged_s" in log:
        hit = log[log["voices_flagged_s"].fillna(0) > 0]
        if len(hit):
            _say(f"\n{len(hit)} recording(s) contain stretches flagged as voices; their windows are "
                 "excluded from training and scoring (audio unchanged). Please listen to them:")
            for _, r in hit.iterrows():
                _say(f"  {r['filename']}: {r['voices_flagged']} stretch(es), {r['voices_flagged_s']} s")
    return log


def stage_window(cfg: Config) -> pd.DataFrame:
    meta = _load_meta(cfg)
    windows, intervals, skipped = build_window_table(meta, cfg)
    for s in skipped:
        _say(f"  skipped: {s}")
    if windows.empty:
        raise InsufficientDataError("no windows produced (all recordings skipped or too short)")
    problems = check_sequence(windows)
    if problems:
        raise AssertionError("window table inconsistent:\n" + "\n".join(problems))
    cfg.paths.processed.mkdir(parents=True, exist_ok=True)
    windows.to_csv(cfg.paths.windows_csv, index=False)
    intervals.to_csv(cfg.paths.processed / "weld_intervals.csv", index=False)
    fs = ensure_uniform_sample_rate(windows["sample_rate_hz"].unique(),
                                    cfg.preprocess.require_uniform_sample_rate)
    _say(f"{len(windows)} windows from {windows['experiment_id'].nunique()} experiments "
         f"(fs = {fs:g} Hz, window {cfg.segmentation.window_s}s, "
         f"overlap {cfg.segmentation.overlap:.0%}); {cfg.paths.windows_csv}")
    _say(segmentation_summary(windows).to_string(index=False))
    return windows


def stage_features(cfg: Config) -> pd.DataFrame:
    if cfg.paths.windows_csv.exists():
        windows = pd.read_csv(cfg.paths.windows_csv)
        windows["experiment_id"] = windows["experiment_id"].astype(str)
        windows["labels"] = windows["labels"].fillna("").astype(str)
        if "group_id" not in windows:
            windows["group_id"] = windows["experiment_id"]
        windows["group_id"] = windows["group_id"].astype(str)
        windows["excluded"] = (windows["excluded"].fillna(False).astype(bool)
                               if "excluded" in windows else False)
        windows["exclusion_reason"] = (windows["exclusion_reason"].fillna("").astype(str)
                                       if "exclusion_reason" in windows else "")
        windows["filename"] = windows["filename"].fillna("").astype(str)
        windows["channel"] = windows["channel"].fillna("").astype(str)
        windows["is_synthetic"] = windows["is_synthetic"].astype(bool)
        windows["in_defect_interval"] = windows["in_defect_interval"].astype(bool)
    else:
        windows = stage_window(cfg)
    feats = extract_features(windows, cfg)
    save_features(feats, cfg.paths.features_csv)
    rep = feature_quality_report(feats)
    _say(f"{rep['n_rows']} rows x {rep['n_features']} features -> {cfg.paths.features_csv}")
    if rep["n_nan_cells"]:
        _say(f"  note: {rep['n_nan_cells']} NaN feature cells (imputed on training data only)")
    if rep["constant_features"]:
        _say(f"  constant features (dropped inside the model pipelines): "
             f"{len(rep['constant_features'])}")
    return feats


def stage_spectrograms(cfg: Config) -> Dict[str, Any]:
    from .spectrogram_generation import build_spectrograms, save_spectrogram_images
    feats = load_features(cfg.paths.features_csv)
    w = feats[feats["phase"] == cfg.split.phase].reset_index(drop=True)
    specs = build_spectrograms(w, cfg)
    imgs = save_spectrogram_images(w, specs, cfg) if cfg.spectrogram.save_images else []
    _say(f"{specs.shape[0]} spectrograms of shape {specs.shape[1:]} "
         f"({cfg.spectrogram.representation}); cache in {cfg.paths.spectrograms}")
    return {"shape": list(specs.shape), "images": [str(p) for p in imgs]}


def stage_assess(cfg: Config) -> Any:
    feats = load_features(cfg.paths.features_csv)
    a = assess_dataset(feats, cfg)
    path = write_assessment(a, cfg)
    _say(a.to_markdown())
    _say(f"saved: {path}")
    return a


def _run_model(name: str, cfg: Config, feats: pd.DataFrame) -> Dict[str, Any]:
    if name == "decision_tree":
        from . import train_decision_tree as m
        r = m.train(cfg, feats)
        return {"status": "trained", "model": str(r.model_path)}
    if name == "random_forest":
        from . import train_random_forest as m
        r = m.train(cfg, feats)
        return {"status": "trained", "model": str(r.model_path), "tuned": r.tuned}
    if name == "xgboost":
        from . import train_xgboost as m
        r = m.train(cfg, feats)
        return {"status": "trained", "model": str(r.model_path), "tuned": r.tuned}
    if name == "anomaly":
        from .anomaly_detection import train_anomaly_detector
        r = train_anomaly_detector(cfg, feats)
        return {"status": "trained", "model": str(r.model_path), "events": int(len(r.events))}
    if name == "cnn_1d":
        from . import train_cnn_1d as m
        r = m.train(cfg, feats)
        return {"status": "trained", "model": str(r["checkpoint"])}
    if name == "cnn_2d":
        from . import train_cnn_2d as m
        r = m.train(cfg, feats)
        return {"status": "trained", "model": str(r["checkpoint"])}
    raise ValueError(f"unknown model {name!r}; choose from {ALL_MODELS}")


def stage_train(cfg: Config, which: Sequence[str] = ALL_MODELS) -> Dict[str, Dict[str, Any]]:
    """Train the models in ``which``. A model that the data cannot support is
    refused with an explanation; other models still run."""
    feats = load_features(cfg.paths.features_csv)
    a = assess_dataset(feats, cfg)
    write_assessment(a, cfg)
    _say(a.to_markdown())
    results: Dict[str, Dict[str, Any]] = {}
    for name in which:
        _say(f"--- {name}")
        try:
            results[name] = _run_model(name, cfg, feats)
        except InsufficientDataError as exc:
            results[name] = {"status": "refused", "reason": str(exc)}
            _say(f"REFUSED: {exc}")
        except ImportError as exc:
            results[name] = {"status": "missing_dependency", "reason": str(exc)}
            _say(f"SKIPPED (missing dependency): {exc}")
        except Exception as exc:
            results[name] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
            logger.error("%s failed:\n%s", name, traceback.format_exc())
            _say(f"ERROR in {name}: {exc}")
    write_comparison(cfg.paths.reports)
    return results


def stage_explain(cfg: Config) -> Dict[str, Any]:
    from .explainability import explain_bundle
    import joblib
    feats = load_features(cfg.paths.features_csv)
    out: Dict[str, Any] = {}
    for p in sorted(cfg.paths.models.glob("*.joblib")):
        b = joblib.load(p)
        if b.get("kind") != "sklearn":
            continue
        try:
            out[b["name"]] = explain_bundle(p, feats, cfg)
            _say(f"explained {b['name']}")
        except Exception as exc:
            out[b["name"]] = {"error": str(exc)}
            _say(f"explain failed for {b['name']}: {exc}")
    return out


def stage_power_cv(cfg: Config, model: str = "random_forest") -> Dict[str, Any]:
    """Leave-one-power-out evaluation (see ``power_cv``)."""
    from .power_cv import leave_one_power_out
    feats = load_features(cfg.paths.features_csv)
    res = leave_one_power_out(cfg, feats, model)
    show = res["table"]
    keep = [c for c in show.columns if not c.startswith("recall_") or c == "recall_not_normal"]
    _say(show[keep].round(3).to_string(index=False))
    for s in res["skipped"]:
        _say(f"skipped {s['held_out_power_w']:g} W: {s['reason']}")
    _say(f"\nsaved: {cfg.paths.reports / f'leave_one_power_out_{model}.md'}")
    return res


def stage_train_final(cfg: Config, which: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Train final models on all usable labelled data (for use with a separate test set)."""
    from .final_training import train_final
    feats = load_features(cfg.paths.features_csv)
    out: Dict[str, Dict[str, Any]] = {}
    for name in which:
        try:
            b = train_final(name, cfg, feats)
            out[name] = {"status": "trained", "model": b.get("path"), "classes": b["classes"],
                         "left_out": b["dropped_classes"]}
            _say(f"{name}_final: classes {b['classes']}, {len(b['train_groups'])} training groups"
                 + (f"; left out {b['dropped_classes']}" if b["dropped_classes"] else "")
                 + f" -> {b.get('path')}")
        except InsufficientDataError as exc:
            out[name] = {"status": "refused", "reason": str(exc)}
            _say(f"REFUSED {name}: {exc}")
    return out


def stage_evaluate_test(cfg: Config, folder: str, models: Optional[Sequence[str]] = None,
                        rules_path: Optional[str] = None, labels_csv: Optional[str] = None,
                        write_template: bool = False) -> Dict[str, Any]:
    """Score trained models on a separate labelled test folder (read in place)."""
    from .external_test import evaluate_test_folder, write_label_template
    from .inference import list_models
    from .labelling import LabelRules
    rules = LabelRules.from_file(rules_path) if rules_path else LabelRules()
    if write_template:
        path = write_label_template(folder, cfg.paths.reports / "external_test" /
                                    "test_labels_template.csv", rules)
        _say(f"written: {path}\nFill in the true condition in the 'labels' column (normal, "
             "out_of_focus, overline, ...) and the power if missing, then run:\n"
             f"  python main.py evaluate-test --dir \"{folder}\" --labels \"{path}\"")
        return {"template": path}
    paths = list(models) if models else [str(p) for p in list_models(cfg.paths.models)]
    res = evaluate_test_folder(folder, paths, cfg, rules, labels_csv=labels_csv)
    for name, v in res["independence"].items():
        ok = v["checked"] and not v["overlap"] and not v.get("possible_overlap")
        _say(f"{'OK   ' if ok else 'CHECK'} {name}: {v['note']}")
    _say("\n" + res["ranking"]["conclusion"])
    rt = pd.DataFrame(res["ranking"]["table"])
    if not rt.empty:
        cols = [c for c in ("rank", "model", "n_correct", "n_recordings", "recording_accuracy",
                            "ci95_low", "ci95_high", "recall_not_normal", "fpr_not_normal")
                if c in rt]
        _say(rt[cols].round(3).to_string(index=False))
    for e in res["errors"][:10]:
        _say(f"problem: {e['filename']}: {e['error']}")
    _say(f"\nsaved: {res['out_dir'] / 'summary.md'}")
    return res


def stage_power_model(cfg: Config) -> Dict[str, Any]:
    """Evaluate (leave one group out) and train the power-from-sound model."""
    from .power_model import evaluate_power_logo, train_power_model
    feats = load_features(cfg.paths.features_csv)
    ev = evaluate_power_logo(cfg, feats)
    o = ev["overall"]
    _say(f"Leave-one-group-out over {o['n_groups']} groups / {o['n_recordings']} recordings "
         f"(levels {o['levels_w']} W):")
    _say(f"  mean absolute error {o['mae_w_seen_levels']:.0f} W, nearest level right "
         f"{o['level_accuracy_seen_levels']:.0%} (folds whose power level was in training)")
    if o["n_unseen_level_folds"]:
        _say(f"  {o['n_unseen_level_folds']} group(s) had no other group at their power: not fair")
    _say(ev["per_group"].round(1).to_string(index=False))
    b = train_power_model(cfg, feats)
    _say(f"\nsaved: {b['path']}\nreport: {cfg.paths.reports / 'power_model_evaluation.md'}")
    return {"evaluation": ev, "bundle": b}


def stage_compare(cfg: Config) -> pd.DataFrame:
    df, csv, md = write_comparison(cfg.paths.reports)
    _say(f"comparison: {csv}, {md}")
    if not df.empty:
        cols = [c for c in ("model", "level", "n_test_welds", "accuracy", "balanced_accuracy",
                            "f1_macro", "recall_not_normal", "fnr_not_normal",
                            "fpr_not_normal", "roc_auc_not_normal", "pr_auc_not_normal",
                            "detection_rate", "median_latency_s") if c in df.columns]
        _say(df[cols].round(3).to_string(index=False))
    return df


def stage_all(cfg: Config, models: Sequence[str] = ALL_MODELS, overwrite: bool = False
              ) -> Dict[str, Any]:
    stage_init(cfg)
    stage_inspect(cfg)
    stage_clean(cfg, overwrite=overwrite)
    stage_window(cfg)
    stage_features(cfg)
    stage_spectrograms(cfg)
    a = stage_assess(cfg)
    res = stage_train(cfg, models)
    stage_explain(cfg)
    stage_compare(cfg)
    return {"assessment_supervised_ok": a.supervised_ok, "assessment_anomaly_ok": a.anomaly_ok,
            "models": res}


__all__: List[str] = [
    "ALL_MODELS", "stage_init", "stage_label_draft", "stage_synth", "stage_inspect", "stage_clean", "stage_window",
    "stage_features", "stage_spectrograms", "stage_assess", "stage_train", "stage_explain",
    "stage_compare", "stage_power_cv", "stage_power_model", "stage_train_final", "stage_evaluate_test", "stage_all", "feature_columns",
]
