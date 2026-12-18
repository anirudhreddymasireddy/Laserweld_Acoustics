"""Unsupervised anomaly detection (Isolation Forest baseline).

Question answered
-----------------
"Does this window differ markedly from the acoustic behaviour of NORMAL welds
seen in training?" It does **not** answer "is there a defect?". A flagged
window is an *acoustic anomaly*: it may reflect a weld defect, but also a
changed process setting, a microphone problem, a bump on the table or any
other disturbance. Anomalies must be confirmed by independent inspection
before they are called defects.

Protocol (leakage-safe, experiment-level)
-----------------------------------------
Welds labelled ``normal`` are split into
  * training welds   - the model learns "normal" from these,
  * calibration welds - held out; the alarm threshold is a high quantile
    (``anomaly.threshold_quantile``, default 0.99) of their window scores,
    which sets the expected window-level false-alarm rate on normal data,
  * test welds - held-out normal welds.
All welds with a non-normal label, and all unlabelled welds, are only SCORED.
Unlabelled welds are never used for training unless
``anomaly.use_unlabelled_for_training`` is set (they may contain defects).

Events
------
Consecutive flagged windows form an *event* (``min_consecutive_windows``
flagged windows, gaps up to ``max_gap_windows`` bridged). Each event has start
and end timestamps, duration and peak score.

CLI
---
python -m src.anomaly_detection [--root PATH] [--config FILE]
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .config import NORMAL_LABEL, Config
from .data_loader import parse_labels
from .evaluation import (
    EXPERIMENTAL_WARNING,
    binary_defect_metrics,
    detection_latency,
    plot_roc_pr,
    save_json,
    write_model_report,
)
from .feature_extraction import feature_columns
from .visualization import plot_event_timeline
from .training_common import (
    GROUP_COL,
    InsufficientDataError,
    assess_dataset,
    assert_no_leakage,
    build_pipeline,
    experiment_table,
    load_features,
    save_model_bundle,
    selected_feature_names,
    usable_windows,
    set_global_seed,
    with_group_col,
    write_assessment,
)

logger = logging.getLogger(__name__)
MODEL_NAME = "isolation_forest"


# --------------------------------------------------------------------------- #
# Events
# --------------------------------------------------------------------------- #
def detect_events(df: pd.DataFrame, flag_col: str = "anomaly_flag",
                  score_col: str = "anomaly_score", min_consecutive: int = 2,
                  max_gap: int = 0) -> List[Dict[str, Any]]:
    """Group flagged windows of ONE experiment into events.

    ``df`` must be in time order with ``start_s`` / ``end_s`` columns.
    A run of flagged windows is kept when it contains at least
    ``min_consecutive`` flagged windows; runs separated by at most ``max_gap``
    unflagged windows are merged.
    """
    d = df.sort_values("start_s").reset_index(drop=True)
    flags = d[flag_col].to_numpy(dtype=bool)
    if not flags.any():
        return []
    idx = np.flatnonzero(flags)
    groups: List[List[int]] = [[int(idx[0])]]
    for i in idx[1:]:
        if i - groups[-1][-1] - 1 <= max_gap:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    events: List[Dict[str, Any]] = []
    for g in groups:
        if len(g) < min_consecutive:
            continue
        sub = d.iloc[g[0]:g[-1] + 1]
        peak_row = sub.loc[sub[score_col].idxmax()]
        events.append({
            "experiment_id": str(d["experiment_id"].iloc[0]),
            "start_s": float(sub["start_s"].iloc[0]),
            "end_s": float(sub["end_s"].iloc[-1]),
            "duration_s": float(sub["end_s"].iloc[-1] - sub["start_s"].iloc[0]),
            "n_flagged_windows": len(g),
            "peak_score": float(peak_row[score_col]),
            "peak_time_s": float(0.5 * (peak_row["start_s"] + peak_row["end_s"])),
            "interpretation": "acoustic anomaly (unconfirmed; not a diagnosed defect)",
        })
    return events


def mark_events(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Add ``anomaly_event`` (window lies inside an event) and return events.

    Operates on a table with ``anomaly_flag`` per window; handles several
    experiments. Returns the table with the new column; events are available
    via :func:`collect_events`.
    """
    out = df.copy()
    out["anomaly_event"] = False
    ac = cfg.anomaly
    for eid, g in out.groupby("experiment_id"):
        for ev in detect_events(g, "anomaly_flag", "anomaly_score",
                                ac.min_consecutive_windows, ac.max_gap_windows):
            m = ((out["experiment_id"] == eid) & (out["start_s"] >= ev["start_s"] - 1e-9)
                 & (out["end_s"] <= ev["end_s"] + 1e-9))
            out.loc[m, "anomaly_event"] = True
    return out


def collect_events(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    ac = cfg.anomaly
    evs: List[Dict[str, Any]] = []
    for _, g in df.groupby("experiment_id"):
        evs += detect_events(g, "anomaly_flag", "anomaly_score",
                             ac.min_consecutive_windows, ac.max_gap_windows)
    return pd.DataFrame(evs)


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
@dataclass
class AnomalySplit:
    train: pd.DataFrame
    calib: pd.DataFrame
    test: pd.DataFrame          # held-out normal + defect-labelled + unlabelled


def split_for_anomaly(feat: pd.DataFrame, cfg: Config) -> AnomalySplit:
    """Group-level split described in the module docstring (a group is one experiment, or
    one recording when no ``group_id`` is given; recordings never straddle partitions)."""
    sc = cfg.split
    d = with_group_col(usable_windows(feat, cfg).copy())
    exp = experiment_table(d, cfg)
    is_normal = exp["labels"].map(lambda s: parse_labels(s) == [NORMAL_LABEL])
    is_unlab = exp["n_labels"] == 0
    normal_ids = sorted(exp.loc[is_normal, GROUP_COL])
    rng = np.random.default_rng(cfg.anomaly.seed)
    # Known-normal welds: test hold-out first, then threshold calibration.
    ids = list(normal_ids)
    rng.shuffle(ids)
    n_test = max(1, int(round(sc.test_size * len(ids))))
    test_norm, rest = ids[:n_test], ids[n_test:]
    n_cal = max(1, int(round(sc.val_size * len(rest))))
    calib_ids, train_ids = rest[:n_cal], rest[n_cal:]
    if cfg.anomaly.use_unlabelled_for_training:
        # Unlabelled welds may only ever be TRAINING data, never calibration/test.
        train_ids = train_ids + sorted(exp.loc[is_unlab, GROUP_COL])
    if len(train_ids) < 2:
        raise InsufficientDataError(
            f"only {len(train_ids)} normal weld(s) left for training after holding out "
            f"{len(test_norm)} for test and {len(calib_ids)} for threshold calibration")
    train_set, calib_set = set(train_ids), set(calib_ids)
    not_train = ~d[GROUP_COL].isin(train_set | calib_set)
    tr = d[d[GROUP_COL].isin(train_set)].copy()
    ca = d[d[GROUP_COL].isin(calib_set)].copy()
    te = d[not_train].copy()
    assert_no_leakage(tr, ca, te)
    return AnomalySplit(tr, ca, te)


# --------------------------------------------------------------------------- #
# Train / score
# --------------------------------------------------------------------------- #
def make_pipeline(cfg: Config, n_features: int):
    from sklearn.ensemble import IsolationForest
    ac = cfg.anomaly
    est = IsolationForest(n_estimators=ac.n_estimators, max_samples=ac.max_samples,
                          contamination=ac.contamination, random_state=ac.seed, n_jobs=1)
    return build_pipeline(est, cfg, n_features, scale=True, scaler="robust")


def score_windows(bundle: Dict[str, Any], feat: pd.DataFrame) -> pd.DataFrame:
    """Add ``anomaly_score`` (higher = more unusual), ``anomaly_flag`` and
    ``anomaly_event`` to a feature table using a trained bundle."""
    cols = bundle["feature_columns"]
    missing = [c for c in cols if c not in feat.columns]
    if missing:
        raise KeyError(f"feature table lacks {len(missing)} column(s) the model needs, "
                       f"e.g. {missing[:5]}")
    out = feat.copy()
    out["anomaly_score"] = -bundle["pipeline"].score_samples(out[cols])
    out["anomaly_flag"] = out["anomaly_score"] > bundle["threshold"]
    cfg = Config.from_dict({k: v for k, v in bundle["config"].items() if k == "anomaly"})
    return mark_events(out, cfg)


@dataclass
class AnomalyResult:
    bundle: Dict[str, Any]
    scored_test: pd.DataFrame
    events: pd.DataFrame
    payload: Dict[str, Any]
    model_path: Optional[Path] = None


def _truth(df: pd.DataFrame) -> pd.Series:
    """'normal' | 'defective' | 'unlabelled' per window (from weld labels)."""
    def f(s: str) -> str:
        labs = parse_labels(s)
        if not labs:
            return "unlabelled"
        return "normal" if labs == [NORMAL_LABEL] else "defective"
    return df["labels"].map(f)


def train_anomaly_detector(cfg: Config, features: Optional[pd.DataFrame] = None,
                           save: bool = True) -> AnomalyResult:
    """Train, calibrate, evaluate and (optionally) save the detector."""
    set_global_seed(cfg.anomaly.seed)
    if features is None:
        features = load_features(cfg.paths.features_csv)
    assessment = assess_dataset(features, cfg)
    write_assessment(assessment, cfg)
    if not assessment.anomaly_ok:
        raise InsufficientDataError(
            "Anomaly detection is not supported by this dataset:\n- "
            + "\n- ".join(assessment.anomaly_blockers))
    cols = feature_columns(features)
    sp = split_for_anomaly(features, cfg)
    pipe = make_pipeline(cfg, len(cols))
    pipe.fit(sp.train[cols])
    sel = selected_feature_names(pipe, cols)
    cal_scores = -pipe.score_samples(sp.calib[cols])
    q = cfg.anomaly.threshold_quantile
    threshold = float(np.quantile(cal_scores, q))
    bundle: Dict[str, Any] = {
        "kind": "anomaly", "name": MODEL_NAME, "pipeline": pipe, "threshold": threshold,
        "sample_rate_hz": float(features["sample_rate_hz"].iloc[0]),
        "threshold_quantile": q, "feature_columns": cols, "selected_features": sel,
        "train_experiments": sorted(sp.train["experiment_id"].unique().tolist()),
        "train_groups": sorted(with_group_col(sp.train)[GROUP_COL].astype(str).unique().tolist()),
        "calibration_groups": sorted(with_group_col(sp.calib)[GROUP_COL].astype(str).unique().tolist()),
        "calibration_experiments": sorted(sp.calib["experiment_id"].unique().tolist()),
        "is_synthetic": bool(features["is_synthetic"].all()) if "is_synthetic" in features else False,
        "config": cfg.to_dict(), "notice": EXPERIMENTAL_WARNING,
    }
    scored = score_windows(bundle, sp.test)
    scored["truth"] = _truth(scored).to_numpy()
    events = collect_events(scored, cfg)

    lab = scored[scored["truth"] != "unlabelled"]
    true_def = (lab["truth"] == "defective").to_numpy()
    win_mon = (binary_defect_metrics(true_def, lab["anomaly_flag"].to_numpy(),
                                     lab["anomaly_score"].to_numpy())
               if len(lab) else {})
    ev_mon = (binary_defect_metrics(true_def, lab["anomaly_event"].to_numpy(),
                                    lab["anomaly_score"].to_numpy())
              if len(lab) else {})
    weld_rows = []
    for eid, g in lab.groupby("experiment_id"):
        weld_rows.append({"experiment_id": eid, "defective": g["truth"].iloc[0] == "defective",
                          "alarm": bool(g["anomaly_event"].any()),
                          "max_score": float(g["anomaly_score"].max())})
    wdf = pd.DataFrame(weld_rows)
    weld_mon = (binary_defect_metrics(wdf["defective"].to_numpy(), wdf["alarm"].to_numpy(),
                                      wdf["max_score"].to_numpy()) if len(wdf) else {})
    lat_in = lab.assign(flag=lab["anomaly_event"], is_normal=(lab["truth"] == "normal"))
    lat = detection_latency(lat_in, "flag") if len(lab) else {}
    unl = scored[scored["truth"] == "unlabelled"]
    unl_summary = [{"experiment_id": eid, "n_windows": int(len(g)),
                    "n_event_windows": int(g["anomaly_event"].sum()),
                    "max_score": float(g["anomaly_score"].max())}
                   for eid, g in unl.groupby("experiment_id")]

    def row(level: str, m: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        r = {"model": MODEL_NAME, "level": level, "n": m.get("n"), "accuracy": m.get("accuracy"),
             "precision_not_normal": m.get("precision"), "recall_not_normal": m.get("recall"),
             "f1_not_normal": m.get("f1"), "fpr_not_normal": m.get("fpr"),
             "fnr_not_normal": m.get("fnr"), "roc_auc_not_normal": m.get("roc_auc"),
             "pr_auc_not_normal": m.get("pr_auc")}
        r.update(extra or {})
        return r

    lat_extra = {"detection_rate": lat.get("detection_rate"),
                 "median_latency_s": lat.get("median_latency_s"),
                 "normal_weld_false_alarm_rate": lat.get("normal_weld_false_alarm_rate"),
                 "n_test_welds": int(lab["experiment_id"].nunique()) if len(lab) else 0}
    payload: Dict[str, Any] = {
        "model": MODEL_NAME, "is_synthetic": bundle["is_synthetic"],
        "dataset": {"n_train_windows": len(sp.train), "n_calibration_windows": len(sp.calib),
                    "n_test_windows": len(sp.test), "n_features_used": len(sel),
                    "threshold": threshold, "threshold_quantile": q},
        "split": {"train": bundle["train_experiments"],
                  "calibration": bundle["calibration_experiments"],
                  "test": sorted(sp.test["experiment_id"].unique().tolist())},
        "hyperparameters": {"n_estimators": cfg.anomaly.n_estimators,
                            "max_samples": cfg.anomaly.max_samples,
                            "min_consecutive_windows": cfg.anomaly.min_consecutive_windows,
                            "max_gap_windows": cfg.anomaly.max_gap_windows},
        "defect_monitoring": {"window_flag": win_mon, "window_event": ev_mon},
        "weld_monitoring": weld_mon, "detection_latency": lat,
        "unlabelled_welds": unl_summary,
        "summary": [row("window", ev_mon or win_mon, lat_extra),
                    row("weld", weld_mon, {"n_test_welds": lat_extra["n_test_welds"]})],
        "notes": [
            "Positive class = 'not normal' (any non-normal label). Anomaly != confirmed defect.",
            "Threshold is the calibration-weld quantile; expected window false-alarm "
            f"rate on normal data is about {1 - q:.1%} before event filtering.",
            "Unlabelled welds are scored only; their alarms are unconfirmed.",
            EXPERIMENTAL_WARNING],
    }
    if len(cal_scores) < 100:
        payload["notes"].append(
            f"threshold calibrated on only {len(cal_scores)} windows: the quantile is "
            "a rough estimate")

    path: Optional[Path] = None
    if save:
        rd = cfg.paths.reports
        rd.mkdir(parents=True, exist_ok=True)
        cfg.paths.figures.mkdir(parents=True, exist_ok=True)
        scored[["experiment_id", "window_index", "start_s", "end_s", "labels", "truth",
                "anomaly_score", "anomaly_flag", "anomaly_event"]].to_csv(
            rd / f"{MODEL_NAME}_test_scores.csv", index=False)
        events.to_csv(rd / f"{MODEL_NAME}_events.csv", index=False)
        write_model_report(MODEL_NAME, payload, rd, "Isolation Forest anomaly detector",
                           bundle["is_synthetic"])
        if len(lab) and 0 < true_def.sum() < true_def.size:
            plot_roc_pr(true_def, lab["anomaly_score"].to_numpy(), "anomaly score").savefig(
                cfg.paths.figures / f"{MODEL_NAME}_roc_pr.png", dpi=130)
        for eid in list(scored["experiment_id"].drop_duplicates())[:8]:
            g = scored[scored["experiment_id"] == eid].sort_values("start_s")
            evs = [(e["start_s"], e["end_s"]) for e in
                   detect_events(g, "anomaly_flag", "anomaly_score",
                                 cfg.anomaly.min_consecutive_windows, cfg.anomaly.max_gap_windows)]
            title = f"{eid} [{g['truth'].iloc[0]}] - unconfirmed acoustic anomalies"
            plot_event_timeline(0.5 * (g["start_s"] + g["end_s"]).to_numpy(),
                                g["anomaly_score"].to_numpy(), threshold, evs, title).savefig(
                cfg.paths.figures / f"{MODEL_NAME}_timeline_{eid}.png", dpi=120)
        path = save_model_bundle(cfg.paths.models / f"{MODEL_NAME}.joblib", bundle)
        save_json({"train": bundle["train_experiments"],
                   "calibration": bundle["calibration_experiments"],
                   "test": payload["split"]["test"]}, rd / "anomaly_split_manifest.json")
    return AnomalyResult(bundle, scored, events, payload, path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Train the Isolation Forest anomaly detector")
    ap.add_argument("--root", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = Config.from_file(args.config)
    if args.root:
        cfg.paths.root = Path(args.root)
    res = train_anomaly_detector(cfg)
    print(f"model saved to {res.model_path}")
    print(f"events found: {len(res.events)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
