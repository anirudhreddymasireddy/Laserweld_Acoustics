"""XGBoost classifier.

Inputs : ``data/processed/features.csv``
Outputs: ``models/xgboost.joblib``, ``reports/xgboost_*``, ``reports/figures/xgboost_*``

Configurable (``cfg.xgboost``): learning rate, maximum depth, number of
estimators, row subsampling, column subsampling. Class imbalance is handled
with balanced sample weights. Hyper-parameter optimisation is a grid search
with group-wise folds over the TRAINING welds only.

XGBoost needs integer class labels 0..K-1 present in the training data; the
shared runner guarantees this (every class has at least one training weld).
Importance type is "gain" (average loss reduction per split using the feature).

CLI: ``python -m src.train_xgboost [--no-tune]``
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from .cli_utils import parse_with_config
from .config import Config
from .explainability import IMPORTANCE_CAVEAT, save_importance
from .training_common import (
    SupervisedResult,
    importance_table,
    load_features,
    run_supervised_sklearn,
)

logger = logging.getLogger(__name__)
NAME = "xgboost"


def build_estimator(cfg: Config):
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:        # pragma: no cover - environment dependent
        raise RuntimeError("xgboost is not installed: pip install xgboost") from exc
    xc = cfg.xgboost
    return XGBClassifier(
        learning_rate=xc.learning_rate, max_depth=xc.max_depth,
        n_estimators=xc.n_estimators, subsample=xc.subsample,
        colsample_bytree=xc.colsample_bytree, importance_type="gain",
        tree_method="hist", n_jobs=xc.n_jobs, random_state=cfg.split.seed,
        verbosity=0)


def train(cfg: Config, features: Optional[pd.DataFrame] = None, tune: Optional[bool] = None,
          save: bool = True) -> SupervisedResult:
    if features is None:
        features = load_features(cfg.paths.features_csv)
    tune = cfg.xgboost.tune if tune is None else tune

    def post_fit(pipe: Any, sel: List[str], classes: List[str]) -> Dict[str, Any]:
        clf = pipe.named_steps["clf"]
        imp = importance_table(sel, clf.feature_importances_)
        if save:
            save_importance(imp, NAME, "feature_importance", cfg,
                            "XGBoost: gain importance")
        return {"feature_importance_top": imp.head(15).to_dict(orient="records"),
                "importance_caveat": IMPORTANCE_CAVEAT}

    return run_supervised_sklearn(
        NAME, build_estimator(cfg), cfg, features, param_grid=cfg.xgboost.param_grid,
        tune=tune, scale=False, use_sample_weight=True, save=save, post_fit=post_fit)


def main(argv: Optional[Sequence[str]] = None) -> int:
    def extra(ap):
        ap.add_argument("--no-tune", action="store_true")
    args, cfg = parse_with_config("Train the XGBoost classifier", argv, extra)
    res = train(cfg, tune=False if args.no_tune else None)
    print(f"{NAME}: window macro-F1 = {res.payload['window_level']['f1_macro']:.3f}, "
          f"weld macro-F1 = {res.payload['weld_level']['f1_macro']:.3f} "
          f"({res.payload['n_test_welds']} test welds); tuned={res.tuned}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
