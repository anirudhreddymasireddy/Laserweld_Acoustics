"""Leave-one-power-out evaluation: does a model work at a laser power it has never heard?

Why this exists
---------------
In the first dataset every condition (successful, out of focus, over line) was recorded at only
a few laser powers, so each class has only a handful of independent groups (one per power).
A random split would then test on a power the model has mostly seen. Here every laser power is
held out in turn:

    for each power P: train on all recordings made at the OTHER powers, test on power P

so the test recordings always come from a power (and therefore a run series) that played no
part in training. Nothing from the held-out power is used for imputation, scaling or fitting.

Reading the result
------------------
* One row per held-out power, plus a pooled row over all folds.
* A power where only normal welds exist (for example 250 W) cannot measure detection; its row
  shows only how often normal welds are wrongly called not-normal (false alarms).
* A class that occurs at a single power cannot be held out fairly: that fold is skipped and
  listed.
* With few powers (three, say) every fold trains on only the remaining two. Scores from this
  evaluation are exploratory; they say how much can be expected at a new power, not how a
  production system would perform.
* The labels are the logged process conditions (not post-weld inspection).

Outputs: ``reports/leave_one_power_out_<model>.csv`` and ``.md``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .config import NORMAL_LABEL, Config
from .evaluation import EXPERIMENTAL_WARNING, SYNTHETIC_WARNING, df_to_markdown
from .feature_extraction import feature_columns
from .training_common import (
    InsufficientDataError,
    build_pipeline,
    evaluate_predictions,
    resolve_single_label,
    usable_windows,
    with_group_col,
)

logger = logging.getLogger(__name__)
MODELS = ("random_forest", "decision_tree", "xgboost")


def _estimator(model: str, cfg: Config) -> Any:
    if model == "random_forest":
        from .train_random_forest import build_estimator_light
        return build_estimator_light(cfg)
    if model == "decision_tree":
        from .train_decision_tree import build_estimator
        return build_estimator(cfg)
    if model == "xgboost":
        from .train_xgboost import build_estimator as build_xgb
        return build_xgb(cfg)
    raise ValueError(f"unknown model {model!r}; choose from {MODELS}")


def _row(power: float, test: pd.DataFrame, payload: Dict[str, Any], classes: List[str]
         ) -> Dict[str, Any]:
    w, g = payload["window_level"], payload["weld_level"]
    mon = payload.get("defect_monitoring", {})
    row: Dict[str, Any] = {
        "held_out_power_w": power,
        "classes_in_test": ",".join(sorted(test["y_label"].unique())),
        "n_test_recordings": int(test["experiment_id"].nunique()),
        "n_test_groups": int(with_group_col(test)["group_id"].nunique()),
        "n_test_windows": int(len(test)),
        "window_accuracy": w["accuracy"],
        "recording_accuracy": g["accuracy"],
        "balanced_accuracy": w["balanced_accuracy"],
        "recall_not_normal": mon.get("recall", float("nan")),
        "fnr_not_normal": mon.get("fnr", float("nan")),
        "fpr_not_normal": mon.get("fpr", float("nan")),
    }
    for c in classes:
        stats = w["per_class"].get(c, {})
        row[f"recall_{c}"] = stats["recall"] if stats.get("support", 0) > 0 else float("nan")
    return row


def leave_one_power_out(cfg: Config, features: pd.DataFrame, model: str = "random_forest",
                        width_w: float = 10.0, save: bool = True) -> Dict[str, Any]:
    """Run the evaluation. Returns ``{"table", "pooled", "skipped", "classes"}``.

    Raises ``InsufficientDataError`` when ``laser_power_w`` is missing, fewer than two
    classes are labelled, or recordings exist at fewer than two powers.
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {MODELS}")
    d = usable_windows(with_group_col(features), cfg).copy()
    if "laser_power_w" not in d or d["laser_power_w"].isna().all():
        raise InsufficientDataError(
            "laser_power_w is missing for all recordings. It is read from folder or file names "
            "by `main.py label-draft`, or can be typed into metadata.csv.")
    d["y_label"] = d["labels"].map(lambda s: resolve_single_label(s, cfg.split.multilabel_policy))
    d = d[d["y_label"].notna() & d["laser_power_w"].notna()].copy()
    classes = sorted(d["y_label"].unique())
    if len(classes) < 2:
        raise InsufficientDataError(f"need at least two labelled classes, found {classes}")
    d["power_bin"] = (d["laser_power_w"] / width_w).round() * width_w
    powers = sorted(d["power_bin"].unique())
    if len(powers) < 2:
        raise InsufficientDataError("need recordings at two or more laser powers, found "
                                    f"{[f'{p:g} W' for p in powers]}")
    cols = feature_columns(d)
    to_int = {c: i for i, c in enumerate(classes)}

    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    tests: List[pd.DataFrame] = []
    probas: List[np.ndarray] = []
    for p in powers:
        test = d[d["power_bin"] == p]
        train = d[d["power_bin"] != p]
        missing = [c for c in classes if c not in set(train["y_label"])]
        if missing:
            skipped.append({"held_out_power_w": float(p),
                            "reason": f"class(es) {missing} occur only at this power"})
            continue
        pipe = build_pipeline(_estimator(model, cfg), cfg, len(cols))
        pipe.fit(train[cols], train["y_label"].map(to_int).to_numpy())
        proba = pipe.predict_proba(test[cols])
        payload = evaluate_predictions(f"power_cv_{model}_{p:g}W", test, proba, classes, cfg,
                                       write=False)
        rows.append(_row(float(p), test, payload, classes))
        tests.append(test)
        probas.append(proba)
    if not rows:
        raise InsufficientDataError("no fold could be evaluated: " + "; ".join(
            f"{s['held_out_power_w']:g} W: {s['reason']}" for s in skipped))

    pooled_test = pd.concat(tests)
    pooled = evaluate_predictions(f"power_cv_{model}_pooled", pooled_test, np.vstack(probas),
                                  classes, cfg, write=False)
    pooled_row = _row(float("nan"), pooled_test, pooled, classes)
    table = pd.DataFrame(rows + [pooled_row])

    if save:
        cfg.paths.reports.mkdir(parents=True, exist_ok=True)
        table.to_csv(cfg.paths.reports / f"leave_one_power_out_{model}.csv", index=False)
        lines = [f"# Leave-one-power-out: {model}", "", f"> {EXPERIMENTAL_WARNING}", ""]
        if "is_synthetic" in d and bool(d["is_synthetic"].all()):
            lines += [f"> **{SYNTHETIC_WARNING}**", ""]
        lines += [
            "Each row trains on all OTHER laser powers and tests on the power in the first column "
            "(the last row pools all folds). Labels are logged process conditions, not inspection "
            "results. With few powers this is exploratory.", "",
            df_to_markdown(table), ""]
        if skipped:
            lines += ["Skipped folds:", ""] + [
                f"- {s['held_out_power_w']:g} W: {s['reason']}" for s in skipped] + [""]
        (cfg.paths.reports / f"leave_one_power_out_{model}.md").write_text("\n".join(lines))
    return {"table": table, "pooled": pooled, "skipped": skipped, "classes": classes}


__all__ = ["MODELS", "leave_one_power_out", "NORMAL_LABEL"]
