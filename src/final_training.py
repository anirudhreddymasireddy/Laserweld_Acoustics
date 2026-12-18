"""Train "final" tree models on ALL usable labelled data (no internal test split).

When to use it
--------------
The standard trainers hold out whole groups (experiments) inside ``data/raw`` for testing and
refuse classes with fewer than ``split.min_experiments_per_class`` groups. If a SEPARATE test set
exists (recorded independently and never copied into ``data/raw``), that internal hold-out is not
needed: train on everything here, then measure on the separate set with ``external_test``.

* Classes need at least ``split.min_groups_final`` (default 2) independent groups and
  ``split.min_windows_per_class`` windows. Fewer groups means the model has seen a single run
  series of that class; that is refused.
* The usual guards still apply: one sampling rate, no mixing of synthetic and real data, no
  group with recordings of different labels.
* No hyper-parameter tuning (it would need group-wise cross-validation on the same few groups);
  the configured settings are used.
* The bundle is saved as ``models/<model>_final.joblib`` and lists its training groups, so the
  external evaluation can check that the test set is really separate.

Nothing in this module looks at the separate test set.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from .config import Config
from .evaluation import EXPERIMENTAL_WARNING, df_to_markdown
from .feature_extraction import feature_columns
from .training_common import (
    GROUP_COL,
    InsufficientDataError,
    build_pipeline,
    load_features,
    resolve_single_label,
    save_model_bundle,
    selected_feature_names,
    set_global_seed,
    usable_windows,
    with_group_col,
)

logger = logging.getLogger(__name__)
FINAL_MODELS = ("decision_tree", "random_forest", "xgboost")


def _estimator(model: str, cfg: Config) -> Any:
    if model == "decision_tree":
        from .train_decision_tree import build_estimator
        return build_estimator(cfg)
    if model == "random_forest":
        from .train_random_forest import build_estimator as build_rf
        est = build_rf(cfg)
        est.set_params(oob_score=False)          # OOB on correlated windows would mislead
        return est
    if model == "xgboost":
        from .train_xgboost import build_estimator as build_xgb
        return build_xgb(cfg)
    raise ValueError(f"unknown model {model!r}; choose from {FINAL_MODELS}")


def final_training_table(features: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Usable labelled windows with ``y_label``, after all guards. Raises
    ``InsufficientDataError`` with the reasons when training is not possible."""
    d = usable_windows(with_group_col(features), cfg).copy()
    d["y_label"] = d["labels"].map(lambda s: resolve_single_label(s, cfg.split.multilabel_policy))
    d = d[d["y_label"].notna()].copy()
    problems: List[str] = []
    if d.empty:
        raise InsufficientDataError("no labelled, usable welding windows")
    if d["sample_rate_hz"].nunique() > 1:
        problems.append(f"several sampling rates {sorted(d['sample_rate_hz'].unique())}")
    if "is_synthetic" in d and d["is_synthetic"].nunique() > 1 and not cfg.split.allow_mixed_synthetic:
        problems.append("synthetic and real recordings are mixed")
    mixed = d.groupby(GROUP_COL)["y_label"].nunique()
    if (mixed > 1).any():
        problems.append(f"groups with different labels: {mixed.index[mixed > 1].tolist()[:5]}")
    if problems:
        raise InsufficientDataError("final training refused:\n- " + "\n- ".join(problems))

    groups = d.groupby("y_label")[GROUP_COL].nunique()
    windows = d.groupby("y_label").size()
    keep = [c for c in groups.index if groups[c] >= cfg.split.min_groups_final
            and windows[c] >= cfg.split.min_windows_per_class]
    dropped = {c: f"{int(groups[c])} group(s), {int(windows[c])} windows"
               for c in groups.index if c not in keep}
    if dropped:
        logger.warning("classes left out of final training: %s", dropped)
    if len(keep) < 2:
        raise InsufficientDataError(
            f"final training needs >= 2 classes with >= {cfg.split.min_groups_final} groups and "
            f">= {cfg.split.min_windows_per_class} windows; have {dict(groups)} "
            f"(left out: {dropped})")
    d = d[d["y_label"].isin(keep)].copy()
    d.attrs["dropped_classes"] = dropped
    return d


def train_final(model: str, cfg: Config, features: Optional[pd.DataFrame] = None,
                save: bool = True) -> Dict[str, Any]:
    """Fit ``model`` on all usable labelled windows. Returns the bundle (and saves it)."""
    from sklearn.utils.class_weight import compute_sample_weight

    if model not in FINAL_MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {FINAL_MODELS}")
    set_global_seed(cfg.split.seed)
    if features is None:
        features = load_features(cfg.paths.features_csv)
    d = final_training_table(features, cfg)
    classes = sorted(d["y_label"].unique())
    cols = feature_columns(d)
    y = d["y_label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    pipe = build_pipeline(_estimator(model, cfg), cfg, len(cols))
    fit_kw: Dict[str, Any] = {}
    if model == "xgboost":
        fit_kw["clf__sample_weight"] = compute_sample_weight("balanced", y)
    pipe.fit(d[cols], y, **fit_kw)

    per_class = (d.groupby("y_label").agg(groups=(GROUP_COL, "nunique"),
                                          recordings=("experiment_id", "nunique"),
                                          windows=("experiment_id", "size")).reset_index())
    name = f"{model}_final"
    bundle: Dict[str, Any] = {
        "kind": "sklearn", "name": name, "pipeline": pipe, "classes": classes,
        "feature_columns": cols, "selected_features": selected_feature_names(pipe, cols),
        "sample_rate_hz": float(d["sample_rate_hz"].iloc[0]),
        "train_experiments": sorted(d["experiment_id"].astype(str).unique().tolist()),
        "train_groups": sorted(d[GROUP_COL].astype(str).unique().tolist()),
        "test_experiments": [], "final": True,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "is_synthetic": bool(d["is_synthetic"].all()) if "is_synthetic" in d else False,
        "config": cfg.to_dict(),
        "notice": (EXPERIMENTAL_WARNING + " Trained on all data without an internal test set: "
                   "evaluate it only on a separate test set."),
        "dropped_classes": d.attrs.get("dropped_classes", {}),
    }
    if save:
        path = save_model_bundle(cfg.paths.models / f"{name}.joblib", bundle)
        bundle["path"] = str(path)
        cfg.paths.reports.mkdir(parents=True, exist_ok=True)
        lines = [f"# {name}: trained on all data", "", f"> {bundle['notice']}", "",
                 df_to_markdown(per_class, floatfmt="{:.0f}"), ""]
        if bundle["dropped_classes"]:
            lines += ["Left out (too few groups or windows):", ""] + [
                f"- {c}: {why}" for c, why in bundle["dropped_classes"].items()] + [""]
        lines += [f"Training groups: {', '.join(bundle['train_groups'])}", ""]
        (cfg.paths.reports / f"{name}_training.md").write_text("\n".join(lines))
    return bundle


__all__ = ["FINAL_MODELS", "final_training_table", "train_final"]
