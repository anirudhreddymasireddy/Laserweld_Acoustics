"""Decision Tree classifier - the interpretable baseline.

Inputs : ``data/processed/features.csv`` (from the feature-extraction stage)
Outputs: ``models/decision_tree.joblib``,
         ``reports/decision_tree_{metrics.json,report.md,test_predictions.csv}``,
         ``reports/decision_tree_{feature_importance.csv,rules.txt}``,
         ``reports/figures/decision_tree_{tree,feature_importance,
         confusion_window,confusion_weld}.png``

Configuration (``cfg.decision_tree``): max_depth, min_samples_split,
min_samples_leaf, criterion, class_weight.

The split is by complete welding experiment; class imbalance is handled with
balanced class weights. If the dataset cannot support supervised training
(for example only normal welds), ``InsufficientDataError`` explains why.

CLI: ``python -m src.train_decision_tree [--root PATH] [--set decision_tree.max_depth=4]``
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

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
NAME = "decision_tree"


def build_estimator(cfg: Config):
    from sklearn.tree import DecisionTreeClassifier
    dc = cfg.decision_tree
    return DecisionTreeClassifier(
        max_depth=dc.max_depth, min_samples_split=dc.min_samples_split,
        min_samples_leaf=dc.min_samples_leaf, criterion=dc.criterion,
        class_weight=dc.class_weight, random_state=cfg.split.seed)


def train(cfg: Config, features: Optional[pd.DataFrame] = None, save: bool = True
          ) -> SupervisedResult:
    """Train and evaluate the Decision Tree; see module docstring."""
    from sklearn.tree import export_text, plot_tree
    if features is None:
        features = load_features(cfg.paths.features_csv)

    def post_fit(pipe: Any, sel: List[str], classes: List[str]) -> Dict[str, Any]:
        clf = pipe.named_steps["clf"]
        imp = importance_table(sel, clf.feature_importances_)
        info: Dict[str, Any] = {
            "feature_importance_top": imp.head(15).to_dict(orient="records"),
            "tree": {"depth": int(clf.get_depth()), "n_leaves": int(clf.get_n_leaves())},
            "importance_caveat": IMPORTANCE_CAVEAT,
        }
        if save:
            save_importance(imp, NAME, "feature_importance", cfg,
                            "Decision tree: impurity-based importance")
            rules = export_text(clf, feature_names=list(sel), max_depth=8)
            (cfg.paths.reports / f"{NAME}_rules.txt").write_text(rules)
            fig = Figure(figsize=(18, 8), constrained_layout=True)
            FigureCanvasAgg(fig)          # sklearn's plot_tree asks the canvas for a renderer
            ax = fig.subplots()
            plot_tree(clf, feature_names=list(sel), class_names=list(classes), filled=True,
                      rounded=True, max_depth=4, fontsize=7, ax=ax, impurity=False)
            ax.set_title("Decision tree (top 4 levels shown; thresholds in original units)",
                         fontsize=10)
            fig.savefig(cfg.paths.figures / f"{NAME}_tree.png", dpi=130)
        return info

    return run_supervised_sklearn(NAME, build_estimator(cfg), cfg, features, scale=False,
                                  tune=False, save=save, post_fit=post_fit)


def main(argv: Optional[Sequence[str]] = None) -> int:
    _, cfg = parse_with_config("Train the Decision Tree baseline", argv)
    res = train(cfg)
    m = res.payload["window_level"]
    print(f"{NAME}: window macro-F1 = {m['f1_macro']:.3f}, "
          f"weld macro-F1 = {res.payload['weld_level']['f1_macro']:.3f} "
          f"({res.payload['n_test_welds']} test welds)")
    print(f"model: {res.model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
