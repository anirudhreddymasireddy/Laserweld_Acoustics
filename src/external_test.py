"""Evaluate trained models on a SEPARATE, labelled test folder.

Use
---
    python main.py evaluate-test --dir "C:\\...\\Laser_audio\\test" [--models models\\x.joblib ...]

The test folder is read in place; nothing is copied into ``data/raw`` and nothing from it is used
for training, tuning or thresholds. Labels, laser power, experiment group and the amplitude factor
are read from the file and folder names with the same rules as ``label-draft``.

Every recording goes through the same processing the models were trained with (the settings stored
in the first model: amplitude scaling, noise reduction, voice exclusion, windowing, features).

Independence check (read it first)
----------------------------------
A test set is only meaningful if its recordings come from experiments the model has not heard.
The test groups (experiment@power) are compared with the training groups stored in each model.
Any overlap is reported prominently; results on overlapping groups describe recognising a known
run series, not generalisation.

Outputs (``reports/external_test/``)
------------------------------------
``predictions.csv``  one row per window and model output
``summary.csv/.md``  per model: window and recording level metrics, per-power breakdown
``metrics.json``     everything above in full
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .config import NORMAL_LABEL, Config
from .evaluation import (
    EXPERIMENTAL_WARNING,
    SYNTHETIC_WARNING,
    aggregate_by_experiment,
    binary_defect_metrics,
    classification_metrics,
    df_to_markdown,
    save_json,
)
from .independence import independence_report
from .inference import analyse_recording, load_bundle
from .labelling import LabelRules, draft_metadata
from .model_compare import rank_models
from .data_loader import parse_labels
from .training_common import resolve_single_label

TEMPLATE_COLUMNS = ["filename", "labels", "laser_power_w", "group_id", "notes"]


def write_label_template(folder: Union[str, Path], path: Union[str, Path],
                         rules: Optional[LabelRules] = None) -> Path:
    """Write a CSV with one row per test file, pre-filled with what the names tell. Fill in the
    true condition (``labels``) where it is empty or wrong, then pass it with ``--labels``."""
    meta, _ = draft_metadata(folder, rules)
    if meta.empty:
        raise FileNotFoundError(f"no audio files found under {folder}")
    t = meta.reindex(columns=TEMPLATE_COLUMNS)
    t["notes"] = meta["notes"].str.replace("DRAFT - ", "", regex=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(path, index=False)
    return path


def apply_labels_file(meta: pd.DataFrame, labels_csv: Union[str, Path], cfg: Config
                      ) -> pd.DataFrame:
    """Override labels / power / group of ``meta`` with a user-made CSV (column ``filename``,
    matched by relative path or, if unique, by file name). Raises ``ValueError`` for unknown files
    or labels, so a typing mistake cannot silently change the evaluation."""
    lab = pd.read_csv(labels_csv, dtype={"filename": str, "labels": str, "group_id": str})
    if "filename" not in lab:
        raise ValueError(f"{labels_csv} needs a 'filename' column")
    out = meta.copy()
    rel = {str(f).replace("\\", "/"): i for i, f in zip(out.index, out["filename"])}
    base: Dict[str, List[Any]] = {}
    for i, f in zip(out.index, out["filename"]):
        base.setdefault(Path(str(f)).name, []).append(i)
    problems: List[str] = []
    for _, r in lab.iterrows():
        f = str(r["filename"]).replace("\\", "/")
        idx = rel.get(f)
        if idx is None:
            hits = base.get(Path(f).name, [])
            idx = hits[0] if len(hits) == 1 else None
        if idx is None:
            problems.append(f"{f}: not found in the test folder (or ambiguous)")
            continue
        if "labels" in lab and pd.notna(r.get("labels")) and str(r["labels"]).strip():
            labels = parse_labels(r["labels"])
            unknown = [x for x in labels if x not in cfg.labels]
            if unknown:
                problems.append(f"{f}: unknown label(s) {unknown}; allowed: {cfg.labels}")
                continue
            out.loc[idx, "labels"] = ";".join(labels)
            out.loc[idx, "label_source"] = "test labels file"
        if "laser_power_w" in lab and pd.notna(r.get("laser_power_w")):
            out.loc[idx, "laser_power_w"] = float(r["laser_power_w"])
        if "group_id" in lab and pd.notna(r.get("group_id")) and str(r["group_id"]).strip():
            out.loc[idx, "group_id"] = str(r["group_id"]).strip()
    if problems:
        raise ValueError("labels file problems:\n- " + "\n- ".join(problems))
    return out


def _ranking_input(name: str, res: Dict[str, Any], pred: pd.DataFrame) -> Dict[str, Any]:
    """Recording-level right/wrong counts for one model (``rank_models`` input)."""
    d = _usable(pred)
    d = d[d["y_true"].notna()]
    row: Dict[str, Any] = {"model": name, "n_recordings": 0, "n_correct": 0}
    if res["kind"] == "classifier":
        if f"{name}_pred" not in d:
            return row
        d = d[d[f"{name}_pred"].notna() & d["y_true"].isin(res["classes"])]
        if d.empty:
            return row
        pcols = [f"{name}_proba_{c}" for c in res["classes"]]
        mean = d.groupby("experiment_id")[pcols].mean()
        truth = d.groupby("experiment_id")["y_true"].first()
        verdict = mean.to_numpy().argmax(axis=1)
        pred_lab = [res["classes"][int(i)] for i in verdict]
        row["n_recordings"] = int(len(mean))
        row["n_correct"] = int(sum(p == t for p, t in zip(pred_lab, truth.reindex(mean.index))))
        w = res.get("window_level", {})
        row["window_accuracy"] = w.get("accuracy")
        row["balanced_accuracy"] = res.get("recording_level", {}).get("balanced_accuracy")
        nn = res.get("not_normal_window", {})
    else:
        if "anomaly_score" not in d:
            return row
        d = d[d["anomaly_score"].notna()]
        rec = d.groupby("experiment_id").agg(
            truth=("y_true", "first"),
            alarm=("anomaly_event", lambda s: bool(s.fillna(False).astype(bool).any())))
        right = (rec["alarm"] == (rec["truth"] != NORMAL_LABEL))
        row["n_recordings"] = int(len(rec))
        row["n_correct"] = int(right.sum())
        nn = res.get("not_normal_recording", {})
    row["recall_not_normal"] = nn.get("recall")
    row["fpr_not_normal"] = nn.get("fpr")
    return row

logger = logging.getLogger(__name__)


def _usable(w: pd.DataFrame) -> pd.DataFrame:
    m = w["phase"] == "weld"
    if "excluded" in w:
        m &= ~w["excluded"].fillna(False).astype(bool)
    return w[m]


def _classifier_metrics(w: pd.DataFrame, name: str, classes: List[str]) -> Dict[str, Any]:
    d = _usable(w)
    d = d[d["y_true"].notna() & d[f"{name}_pred"].notna()]     # model skipped for some files
    unknown = d.loc[~d["y_true"].isin(classes), "y_true"].value_counts().to_dict()
    d = d[d["y_true"].isin(classes)]
    res: Dict[str, Any] = {"kind": "classifier", "classes": classes,
                           "test_labels_unknown_to_model": unknown}
    if d.empty:
        res["note"] = "no test windows with a label this model knows"
        return res
    res["classes_in_test"] = sorted(d["y_true"].unique())
    proba = d[[f"{name}_proba_{c}" for c in classes]].to_numpy(dtype=float)
    res["window_level"] = classification_metrics(d["y_true"], d[f"{name}_pred"], classes, proba)
    rec = aggregate_by_experiment(d, proba, classes, "y_true")
    res["recording_level"] = classification_metrics(rec["y_true"], rec["y_pred"], classes,
                                                    rec[classes].to_numpy())
    if NORMAL_LABEL in classes:
        true_def = (d["y_true"] != NORMAL_LABEL).to_numpy()
        pred_def = (d[f"{name}_pred"] != NORMAL_LABEL).to_numpy()
        res["not_normal_window"] = binary_defect_metrics(
            true_def, pred_def, 1.0 - d[f"{name}_proba_{NORMAL_LABEL}"].to_numpy())
    per_power = []
    for p, g in d.groupby("laser_power_w", dropna=False):
        row = {"laser_power_w": p, "n_windows": int(len(g)),
               "n_recordings": int(g["experiment_id"].nunique()),
               "accuracy": float((g["y_true"] == g[f"{name}_pred"]).mean())}
        if NORMAL_LABEL in classes:
            m = binary_defect_metrics((g["y_true"] != NORMAL_LABEL).to_numpy(),
                                      (g[f"{name}_pred"] != NORMAL_LABEL).to_numpy())
            row.update(recall_not_normal=m["recall"], fpr_not_normal=m["fpr"])
        per_power.append(row)
    res["per_power"] = per_power
    return res


def _anomaly_metrics(w: pd.DataFrame) -> Dict[str, Any]:
    d = _usable(w)
    d = d[d["y_true"].notna() & d["anomaly_score"].notna()].copy()
    d["anomaly_event"] = d["anomaly_event"].fillna(False).astype(bool)   # NaN must not mean True
    res: Dict[str, Any] = {"kind": "anomaly"}
    if d.empty:
        res["note"] = "no labelled test windows"
        return res
    res["classes_in_test"] = sorted(d["y_true"].unique())
    true_def = (d["y_true"] != NORMAL_LABEL).to_numpy()
    res["not_normal_window"] = binary_defect_metrics(
        true_def, d["anomaly_event"].to_numpy(dtype=bool), d["anomaly_score"].to_numpy())
    rec = d.groupby("experiment_id").agg(truth=("y_true", "first"),
                                         alarm=("anomaly_event", "any"),
                                         score=("anomaly_score", "max"))
    res["not_normal_recording"] = binary_defect_metrics(
        (rec["truth"] != NORMAL_LABEL).to_numpy(), rec["alarm"].to_numpy(dtype=bool),
        rec["score"].to_numpy())
    per_power = []
    for p, g in d.groupby("laser_power_w", dropna=False):
        m = binary_defect_metrics((g["y_true"] != NORMAL_LABEL).to_numpy(),
                                  g["anomaly_event"].to_numpy(dtype=bool))
        per_power.append({"laser_power_w": p, "n_windows": int(len(g)),
                          "n_recordings": int(g["experiment_id"].nunique()),
                          "recall_not_normal": m["recall"], "fpr_not_normal": m["fpr"]})
    res["per_power"] = per_power
    return res


def _power_metrics(w: pd.DataFrame, name: str, levels: List[float]) -> Dict[str, Any]:
    from .model_compare import summarise_power
    col = f"{name}_power_w"
    d = _usable(w)
    d = d[d[col].notna() & d["laser_power_w"].notna()]
    res: Dict[str, Any] = {"kind": "power", "levels_w": levels}
    if d.empty:
        res["note"] = "no test recordings with a known laser power"
        return res
    rows = []
    for eid, g in d.groupby("experiment_id"):
        s = summarise_power(g[col].tolist(), levels)
        true = float(g["laser_power_w"].iloc[0])
        rows.append({"experiment_id": eid, "true_power_w": true, "estimate_w": s["estimate_w"],
                     "error_w": s["estimate_w"] - true, "nearest_level_w": s["nearest_level_w"],
                     "true_level_trained": any(abs(true - x) < 1e-6 for x in levels)})
    rec = pd.DataFrame(rows)
    seen = rec[rec["true_level_trained"]]
    res.update({
        "recordings": rec.to_dict(orient="records"), "n": int(len(rec)),
        "mae_w": float(rec["error_w"].abs().mean()),
        "level_accuracy": (float((seen["nearest_level_w"] == seen["true_power_w"]).mean())
                           if len(seen) else float("nan")),
        "n_untrained_levels": int((~rec["true_level_trained"]).sum())})
    return res


def _summary_rows(name: str, res: Dict[str, Any], indep: Dict[str, Any]) -> List[Dict[str, Any]]:
    clean = not indep.get("overlap") and not indep.get("possible_overlap")
    base = {"model": name, "independent": clean if indep.get("checked") else None}
    if res.get("kind") == "power":
        if not res.get("n"):
            return []
        return [{**base, "level": "recording (power)", "n": res["n"], "mae_w": res["mae_w"],
                 "accuracy": res["level_accuracy"]}]
    present = res.get("classes_in_test", [])
    base["classes_in_test"] = ",".join(present)
    rows = []
    for level in ("window_level", "recording_level"):
        m = res.get(level)
        if m:
            rows.append({**base, "level": level.split("_")[0], "n": m["n_samples"],
                         "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
                         "f1_macro": m["f1_macro"]})
    for key, level in (("not_normal_window", "window (not-normal)"),
                       ("not_normal_recording", "recording (not-normal)")):
        m = res.get(key)
        if m:
            rows.append({**base, "level": level, "n": m["n"], "accuracy": m["accuracy"],
                         "recall_not_normal": m["recall"], "fnr_not_normal": m["fnr"],
                         "fpr_not_normal": m["fpr"], "roc_auc": m["roc_auc"]})
    return rows


def evaluate_test_folder(folder: Union[str, Path], models: Sequence[Union[str, Path]],
                         cfg: Config, rules: Optional[LabelRules] = None,
                         out_dir: Optional[Path] = None,
                         labels_csv: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Run ``models`` on every recording below ``folder`` and score them against the labels in
    the names. Returns ``{"summary", "metrics", "independence", "errors", "predictions"}``."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"test folder not found: {folder}")
    if not models:
        raise ValueError("no models given (train some first, e.g. `main.py train-final`)")
    meta, review = draft_metadata(folder, rules)
    if meta.empty:
        raise FileNotFoundError(f"no audio files found under {folder}")
    if labels_csv is not None:
        meta = apply_labels_file(meta, labels_csv, cfg)
        labelled = set(meta.loc[meta["labels"] != "", "filename"])
        review = review[~review["filename"].isin(labelled)]
    bundles = [load_bundle(m) for m in models]
    indep = independence_report(meta["group_id"].replace("", np.nan).fillna(meta["experiment_id"]),
                                bundles)

    tables: List[pd.DataFrame] = []
    errors: List[Dict[str, str]] = []
    for _, r in meta.iterrows():
        row = r.to_dict()
        try:
            res = analyse_recording(folder / str(r["filename"]), bundles, cfg, row=row,
                                    experiment_id=str(r["experiment_id"]))
        except Exception as exc:                      # report and continue
            errors.append({"filename": str(r["filename"]), "error": f"{type(exc).__name__}: {exc}"})
            continue
        for wmsg in res.warnings:
            if "trained at" in wmsg or "failed" in wmsg or "different window" in wmsg:
                errors.append({"filename": str(r["filename"]), "error": wmsg})
        w = res.windows.copy()
        w["filename"] = str(r["filename"])
        tables.append(w)
    if not tables:
        raise RuntimeError("no test recording could be analysed: "
                           + "; ".join(e["error"] for e in errors[:5]))
    pred = pd.concat(tables, ignore_index=True)
    pred["y_true"] = pred["labels"].fillna("").astype(str).map(
        lambda s: resolve_single_label(s, cfg.split.multilabel_policy))

    metrics: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []
    for b in bundles:
        name = b["name"]
        if b["kind"] == "power":
            if f"{name}_power_w" not in pred:
                continue
            res = _power_metrics(pred, name, list(b.get("levels_w", [])))
        elif b["kind"] == "anomaly":
            if "anomaly_score" not in pred:
                continue
            res = _anomaly_metrics(pred)
        elif f"{name}_pred" in pred:
            res = _classifier_metrics(pred, name, list(b["classes"]))
        else:
            continue
        res["independence"] = indep.get(name)
        metrics[name] = res
        rows.extend(_summary_rows(name, res, indep.get(name, {})))
    summary = pd.DataFrame(rows)
    ranking = rank_models([_ranking_input(n, r, pred) for n, r in metrics.items()
                           if r["kind"] != "power"])
    rank_df = pd.DataFrame(ranking["table"])

    out_dir = Path(out_dir) if out_dir else cfg.paths.reports / "external_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = [c for c in pred.columns if not c.startswith(("td_", "fd_", "tf_", "tp_"))]
    pred[keep].to_csv(out_dir / "predictions.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    rank_df.to_csv(out_dir / "ranking.csv", index=False)
    payload = {"folder": str(folder), "n_files": int(len(meta)),
               "n_analysed": int(pred["experiment_id"].nunique()), "errors": errors,
               "label_review": review.to_dict(orient="records"), "independence": indep,
               "metrics": metrics, "ranking": ranking}
    save_json(payload, out_dir / "metrics.json")

    synthetic = any(bool(b.get("is_synthetic")) for b in bundles)
    lines = ["# Evaluation on the separate test folder", "", f"> {EXPERIMENTAL_WARNING}", ""]
    if synthetic:
        lines += [f"> **{SYNTHETIC_WARNING}**", ""]
    lines += [f"Folder: `{folder}`; {len(meta)} file(s), "
              f"{payload['n_analysed']} analysed, {len(errors)} problem(s).", "",
              "## Independence from the training data", ""]
    for name, v in indep.items():
        ok = v["checked"] and not v["overlap"] and not v.get("possible_overlap")
        flag = "" if ok else " **(check)**"
        lines.append(f"- {name}: {v['note']}{flag}")
    lines += ["", "## Which model did best (recording level)", "", ranking["conclusion"], ""]
    if not rank_df.empty:
        cols = [c for c in ("rank", "model", "n_correct", "n_recordings", "recording_accuracy",
                            "ci95_low", "ci95_high", "balanced_accuracy", "window_accuracy",
                            "recall_not_normal", "fpr_not_normal") if c in rank_df]
        lines += [df_to_markdown(rank_df[cols]), ""]
    lines += ["", "## Summary", ""]
    present = sorted({c for m in metrics.values() for c in m.get("classes_in_test", [])})
    if len(present) < 2:
        lines += [f"> **Only {present or 'no'} labelled windows in the test set.** Accuracy here only "
                  "says how often that one class was recognised (for 'normal': no false alarm); "
                  "it says nothing about detecting failures. f1_macro is averaged over all model "
                  "classes and is therefore low by construction.", ""]
    lines += [df_to_markdown(summary), ""]
    for name, res in metrics.items():
        if res.get("kind") == "power" and res.get("n"):
            lines += [f"### {name}: estimated laser power", "",
                      f"Mean absolute error {res['mae_w']:.0f} W over {res['n']} recording(s); "
                      f"nearest trained level right in {res['level_accuracy']:.0%} "
                      f"({res['n_untrained_levels']} recording(s) at a power the model was not "
                      "trained on).", "",
                      df_to_markdown(pd.DataFrame(res["recordings"])), ""]
        if res.get("per_power"):
            lines += [f"### {name}: per laser power", "",
                      df_to_markdown(pd.DataFrame(res["per_power"])), ""]
        if res.get("test_labels_unknown_to_model"):
            lines += [f"{name} cannot predict these test labels (windows left out): "
                      f"{res['test_labels_unknown_to_model']}", ""]
    if len(review):
        lines += ["## Files whose labels could not be read from the names", ""] + [
            f"- {r['filename']}: {r['problems']}" for _, r in review.iterrows()] + [""]
    if errors:
        lines += ["## Problems", ""] + [f"- {e['filename']}: {e['error']}" for e in errors[:30]]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return {"summary": summary, "metrics": metrics, "independence": indep, "errors": errors,
            "predictions": pred, "out_dir": out_dir, "ranking": ranking}
