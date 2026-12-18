"""Estimate the laser power from the sound (random-forest regression).

Training data: every usable welding window whose recording has a known ``laser_power_w``, of any
condition (normal, out of focus, over line, unlabelled). The power is read from folder or file
names by ``label-draft``.

Evaluation: leave-one-group-out. Each experiment series (group, e.g. ``EXP-201@300W``) is held out
in turn; the model is trained on all OTHER groups and estimates the power of the held-out one.
The test series was therefore never heard. A held-out group whose power level has no other group in
training cannot be estimated fairly (the model has never heard that power): such folds are flagged.

Limits (read before trusting a number)
--------------------------------------
* A tree regressor only answers inside the range of trained powers and has seen only the trained
  levels; values in between are interpolations that were not tested.
* If every power was recorded in its own session, the model may learn the session (warm-up,
  room noise) instead of the power. Grouped evaluation cannot detect that; recordings at mixed
  powers in random order can.
* With peak-normalised files the overall loudness is gone; ``load.amplitude_scale`` can restore it.

Outputs: ``models/power_rf.joblib``, ``reports/power_model_evaluation.{csv,md}``.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import Config
from .evaluation import EXPERIMENTAL_WARNING, SYNTHETIC_WARNING, df_to_markdown
from .feature_extraction import feature_columns
from .model_compare import summarise_power
from .training_common import (
    GROUP_COL,
    InsufficientDataError,
    load_features,
    save_model_bundle,
    set_global_seed,
    usable_windows,
    with_group_col,
)

logger = logging.getLogger(__name__)
NAME = "power_rf"


def power_training_table(features: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Usable welding windows with a known laser power; raises with reasons if unusable."""
    d = usable_windows(with_group_col(features), cfg).copy()
    if "laser_power_w" not in d:
        raise InsufficientDataError("no laser_power_w column (run label-draft / fill metadata)")
    d = d[d["laser_power_w"].notna()].copy()
    if d.empty:
        raise InsufficientDataError("no usable windows with a known laser power")
    if d["sample_rate_hz"].nunique() > 1:
        raise InsufficientDataError(f"several sampling rates {sorted(d['sample_rate_hz'].unique())}")
    if "is_synthetic" in d and d["is_synthetic"].nunique() > 1 and not cfg.split.allow_mixed_synthetic:
        raise InsufficientDataError("synthetic and real recordings are mixed")
    d["power_level"] = d["laser_power_w"].round(0)
    if d["power_level"].nunique() < 2:
        raise InsufficientDataError("need recordings at two or more laser powers")
    if d[GROUP_COL].nunique() < 3:
        raise InsufficientDataError("need at least three independent groups")
    return d


def _pipeline(cfg: Config):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    rc = cfg.random_forest
    est = RandomForestRegressor(n_estimators=rc.n_estimators, max_depth=rc.max_depth,
                                min_samples_leaf=rc.min_samples_leaf, max_features=1.0,
                                n_jobs=rc.n_jobs, random_state=cfg.split.seed)
    return Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("variance", VarianceThreshold(cfg.selection.variance_threshold)),
                     ("reg", est)])


def evaluate_power_logo(cfg: Config, features: Optional[pd.DataFrame] = None,
                        save: bool = True) -> Dict[str, Any]:
    """Leave-one-group-out estimate of how well the power can be told from the sound."""
    set_global_seed(cfg.split.seed)
    if features is None:
        features = load_features(cfg.paths.features_csv)
    d = power_training_table(features, cfg)
    cols = feature_columns(d)
    levels = sorted(d["power_level"].unique().tolist())
    groups_per_level = d.groupby("power_level")[GROUP_COL].nunique().to_dict()
    rec_rows: List[Dict[str, Any]] = []
    for g in sorted(d[GROUP_COL].unique()):
        test = d[d[GROUP_COL] == g]
        train = d[d[GROUP_COL] != g]
        level = float(test["power_level"].iloc[0])
        seen = level in set(train["power_level"])
        pipe = _pipeline(cfg)
        pipe.fit(train[cols], train["laser_power_w"].to_numpy(dtype=float))
        t = test.assign(pred=pipe.predict(test[cols]))
        train_levels = sorted(train["power_level"].unique().tolist())
        for eid, r in t.groupby("experiment_id"):
            s = summarise_power(r["pred"].tolist(), train_levels)
            rec_rows.append({
                "group": g, "experiment_id": eid, "labels": r["labels"].iloc[0],
                "true_power_w": float(r["laser_power_w"].iloc[0]),
                "estimate_w": s["estimate_w"], "nearest_level_w": s["nearest_level_w"],
                "error_w": s["estimate_w"] - float(r["laser_power_w"].iloc[0]),
                "level_seen_in_training": seen})
    rec = pd.DataFrame(rec_rows)
    rec["level_correct"] = np.isclose(rec["nearest_level_w"], rec["true_power_w"])
    per_group = (rec.groupby(["group", "true_power_w", "level_seen_in_training"])
                 .agg(recordings=("experiment_id", "size"), median_estimate_w=("estimate_w", "median"),
                      mae_w=("error_w", lambda e: float(np.mean(np.abs(e)))),
                      level_accuracy=("level_correct", "mean"))
                 .reset_index())
    fair = rec[rec["level_seen_in_training"]]
    overall = {
        "n_recordings": int(len(rec)), "n_groups": int(rec["group"].nunique()),
        "levels_w": levels, "groups_per_level": {str(k): int(v) for k, v in groups_per_level.items()},
        "mae_w_all": float(np.mean(np.abs(rec["error_w"]))),
        "mae_w_seen_levels": float(np.mean(np.abs(fair["error_w"]))) if len(fair) else float("nan"),
        "level_accuracy_seen_levels": float(fair["level_correct"].mean()) if len(fair) else float("nan"),
        "n_unseen_level_folds": int((~per_group["level_seen_in_training"]).sum()),
    }
    if save:
        cfg.paths.reports.mkdir(parents=True, exist_ok=True)
        rec.to_csv(cfg.paths.reports / "power_model_evaluation.csv", index=False)
        lines = ["# Power from sound: leave-one-group-out", "", f"> {EXPERIMENTAL_WARNING}", ""]
        if "is_synthetic" in d and bool(d["is_synthetic"].all()):
            lines += [f"> **{SYNTHETIC_WARNING}**", ""]
        lines += [
            "Each experiment series is held out in turn; the power of its recordings is estimated by a "
            "model trained on all other series.", "",
            f"- recordings: {overall['n_recordings']}, groups: {overall['n_groups']}, trained power "
            f"levels: {levels}",
            f"- mean absolute error, folds whose power level was also in training: "
            f"**{overall['mae_w_seen_levels']:.0f} W**; nearest level right in "
            f"**{overall['level_accuracy_seen_levels']:.0%}** of recordings",
            f"- folds whose power level had no other group in training (cannot be fair): "
            f"{overall['n_unseen_level_folds']}", "",
            "Caution: if each power was recorded in its own session, the model may recognise the "
            "session instead of the power; this evaluation cannot tell the two apart.", "",
            df_to_markdown(per_group), ""]
        (cfg.paths.reports / "power_model_evaluation.md").write_text("\n".join(lines))
    return {"recordings": rec, "per_group": per_group, "overall": overall}


def train_power_model(cfg: Config, features: Optional[pd.DataFrame] = None,
                      save: bool = True) -> Dict[str, Any]:
    """Fit on every usable window with a known power; saves ``models/power_rf.joblib``."""
    set_global_seed(cfg.split.seed)
    if features is None:
        features = load_features(cfg.paths.features_csv)
    d = power_training_table(features, cfg)
    cols = feature_columns(d)
    pipe = _pipeline(cfg)
    pipe.fit(d[cols], d["laser_power_w"].to_numpy(dtype=float))
    bundle: Dict[str, Any] = {
        "kind": "power", "name": NAME, "pipeline": pipe, "feature_columns": cols,
        "levels_w": sorted(d["power_level"].unique().tolist()),
        "sample_rate_hz": float(d["sample_rate_hz"].iloc[0]),
        "train_experiments": sorted(d["experiment_id"].astype(str).unique().tolist()),
        "train_groups": sorted(d[GROUP_COL].astype(str).unique().tolist()),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "is_synthetic": bool(d["is_synthetic"].all()) if "is_synthetic" in d else False,
        "config": cfg.to_dict(),
        "notice": (EXPERIMENTAL_WARNING + " Power estimates are only defined inside the trained "
                   "range and were not tested between the trained levels."),
    }
    if save:
        bundle["path"] = str(save_model_bundle(cfg.paths.models / f"{NAME}.joblib", bundle))
    return bundle


def predict_power(bundle: Dict[str, Any], feats: pd.DataFrame) -> np.ndarray:
    cols = bundle["feature_columns"]
    missing = [c for c in cols if c not in feats.columns]
    if missing:
        raise KeyError(f"{len(missing)} feature column(s) missing, e.g. {missing[:3]}")
    return bundle["pipeline"].predict(feats[cols])
