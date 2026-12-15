"""Random Forest classifier.

Inputs : ``data/processed/features.csv``
Outputs: ``models/random_forest.joblib``, ``reports/random_forest_*``,
         ``reports/figures/random_forest_*``

Features
--------
* configurable trees, depth, leaf size, ``max_features`` (``cfg.random_forest``),
* balanced class weights,
* group-aware hyper-parameter search (``StratifiedGroupKFold`` over training
  welds, scoring macro-F1) when ``tune`` is on and there are enough welds,
* out-of-bag (OOB) score. CAUTION: OOB resamples *windows*, and windows from
  one weld are correlated, so OOB is optimistic. Decisions must rely on the
  held-out test welds, never on OOB,
* impurity-based importance (permutation importance and SHAP: ``explainability``),
* ``compare_feature_groups``: grouped cross-validation of the same forest on
  different feature families (e.g. Mel-based MFCC vs linear-frequency LFCC),
  to test, not assume, which representation helps.

CLI: ``python -m src.train_random_forest [--no-tune] [--compare-groups]``
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .cli_utils import parse_with_config
from .config import Config
from .explainability import IMPORTANCE_CAVEAT, save_importance
from .feature_extraction import feature_columns
from .training_common import (
    InsufficientDataError,
    SupervisedResult,
    assess_dataset,
    build_pipeline,
    importance_table,
    load_features,
    make_group_cv,
    prepare_supervised_table,
    run_supervised_sklearn,
    set_global_seed,
)

logger = logging.getLogger(__name__)
NAME = "random_forest"


def build_estimator(cfg: Config):
    from sklearn.ensemble import RandomForestClassifier
    rc = cfg.random_forest
    return RandomForestClassifier(
        n_estimators=rc.n_estimators, max_depth=rc.max_depth,
        min_samples_leaf=rc.min_samples_leaf, max_features=rc.max_features,
        class_weight=rc.class_weight, oob_score=rc.oob_score, bootstrap=True,
        n_jobs=rc.n_jobs, random_state=cfg.split.seed)


def train(cfg: Config, features: Optional[pd.DataFrame] = None, tune: Optional[bool] = None,
          save: bool = True) -> SupervisedResult:
    if features is None:
        features = load_features(cfg.paths.features_csv)
    tune = cfg.random_forest.tune if tune is None else tune

    def post_fit(pipe: Any, sel: List[str], classes: List[str]) -> Dict[str, Any]:
        clf = pipe.named_steps["clf"]
        imp = importance_table(sel, clf.feature_importances_)
        info: Dict[str, Any] = {
            "feature_importance_top": imp.head(15).to_dict(orient="records"),
            "importance_caveat": IMPORTANCE_CAVEAT,
        }
        oob = getattr(clf, "oob_score_", None)
        if oob is not None:
            info["oob_accuracy"] = float(oob)
            info["oob_note"] = ("OOB accuracy is computed on windows and is optimistic "
                                "because windows of one weld are correlated; use the "
                                "held-out test welds for decisions.")
        if save:
            save_importance(imp, NAME, "feature_importance", cfg,
                            "Random forest: impurity-based importance")
        return info

    return run_supervised_sklearn(
        NAME, build_estimator(cfg), cfg, features, param_grid=cfg.random_forest.param_grid,
        tune=tune, scale=False, save=save, post_fit=post_fit)


def compare_feature_groups(cfg: Config, features: Optional[pd.DataFrame] = None,
                           groups: Optional[Dict[str, Sequence[str]]] = None,
                           save: bool = True) -> pd.DataFrame:
    """Grouped-CV macro-F1 of a Random Forest per feature-family subset.

    Uses only the TRAINING welds of the standard split (the test welds stay
    untouched) and group-wise folds. Default subsets compare Mel (MFCC) with
    linear-frequency (LFCC) cepstral features and the other families.
    """
    from sklearn.model_selection import cross_val_score
    from .training_common import grouped_split
    if features is None:
        features = load_features(cfg.paths.features_csv)
    set_global_seed(cfg.split.seed)
    table, _ = prepare_supervised_table(features, cfg, assess_dataset(features, cfg))
    split = grouped_split(table, cfg)
    train = split.train.reset_index(drop=True)
    folds = make_group_cv(train, cfg)
    if folds is None:
        raise InsufficientDataError("too few training welds per class for grouped CV")
    groups = groups or {
        "time": ["time"], "frequency": ["frequency"], "mfcc (Mel)": ["mfcc"],
        "lfcc (linear)": ["lfcc"], "wavelet": ["wavelet"], "flux": ["flux"],
        "temporal": ["temporal"], "time+frequency": ["time", "frequency"],
        "all": None,           # type: ignore[dict-item]
    }
    rows = []
    y = train["y_label"].to_numpy()
    for label, g in groups.items():
        cols = feature_columns(train, g)
        if not cols:
            continue
        pipe = build_pipeline(build_estimator_light(cfg), cfg, len(cols))
        scores = cross_val_score(pipe, train[cols], y, cv=folds, scoring="f1_macro",
                                 n_jobs=1, error_score=np.nan)
        rows.append({"feature_set": label, "n_features": len(cols),
                     "cv_f1_macro_mean": float(np.nanmean(scores)),
                     "cv_f1_macro_std": float(np.nanstd(scores)), "n_folds": len(folds)})
    out = pd.DataFrame(rows).sort_values("cv_f1_macro_mean", ascending=False)
    if save:
        cfg.paths.reports.mkdir(parents=True, exist_ok=True)
        out.to_csv(cfg.paths.reports / "feature_group_comparison.csv", index=False)
    return out


def build_estimator_light(cfg: Config):
    """Smaller forest for repeated cross-validation (no OOB)."""
    from sklearn.ensemble import RandomForestClassifier
    rc = cfg.random_forest
    return RandomForestClassifier(
        n_estimators=min(150, rc.n_estimators), max_depth=rc.max_depth,
        min_samples_leaf=rc.min_samples_leaf, max_features=rc.max_features,
        class_weight=rc.class_weight, n_jobs=rc.n_jobs, random_state=cfg.split.seed)


def main(argv: Optional[Sequence[str]] = None) -> int:
    def extra(ap):
        ap.add_argument("--no-tune", action="store_true")
        ap.add_argument("--compare-groups", action="store_true",
                        help="also compare feature families with grouped CV")
    args, cfg = parse_with_config("Train the Random Forest", argv, extra)
    res = train(cfg, tune=False if args.no_tune else None)
    print(f"{NAME}: window macro-F1 = {res.payload['window_level']['f1_macro']:.3f}, "
          f"weld macro-F1 = {res.payload['weld_level']['f1_macro']:.3f} "
          f"({res.payload['n_test_welds']} test welds); tuned={res.tuned}")
    if args.compare_groups:
        print(compare_feature_groups(cfg).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
