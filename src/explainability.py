"""Feature importance and explanations.

Provided
--------
* built-in importances (Decision Tree / Random Forest / XGBoost) as tables
  and bar charts, coloured by feature family,
* permutation importance on the HELD-OUT test welds (model-agnostic; permutes
  the original feature columns through the whole pipeline),
* SHAP values for the tree models (``shap.TreeExplainer``) on a sample of the
  test windows: mean |SHAP| per feature, overall and per class.

How to read the results
-----------------------
Importance says which features the *model* used to separate the *available
labels*. It is **not** evidence that a feature physically causes or indicates a
defect. Highly correlated features (e.g. neighbouring MFCCs, band energies)
split importance between them; individual values can be unstable with few
welds. Treat rankings as hypotheses for follow-up experiments, not as findings.

``explain_bundle`` re-creates the test partition from the experiment IDs stored
in the saved model, so no information about the test welds was used in training.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .config import Config
from .feature_extraction import feature_group_of
from .training_common import resolve_single_label

logger = logging.getLogger(__name__)

IMPORTANCE_CAVEAT = (
    "Feature importance describes what the model used to separate the available labels. "
    "It does not prove that a feature is physically linked to a defect, and correlated "
    "features share importance.")

_GROUP_COLOURS = {
    "time": "tab:blue", "frequency": "tab:orange", "mfcc": "tab:green",
    "lfcc": "tab:olive", "flux": "tab:red", "wavelet": "tab:purple",
    "temporal": "tab:brown", "other": "tab:gray",
}


# --------------------------------------------------------------------------- #
# Tables and plots
# --------------------------------------------------------------------------- #
def importance_frame(names: Sequence[str], values: Sequence[float],
                     std: Optional[Sequence[float]] = None) -> pd.DataFrame:
    df = pd.DataFrame({"feature": list(names), "importance": np.asarray(values, dtype=float)})
    if std is not None:
        df["std"] = np.asarray(std, dtype=float)
    df["group"] = df["feature"].map(feature_group_of)
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def plot_importance_bar(df: pd.DataFrame, title: str, top: int = 20,
                        xlabel: str = "importance") -> Figure:
    d = df.head(top).iloc[::-1]
    fig = Figure(figsize=(7.5, max(3.0, 0.28 * len(d) + 1.2)), constrained_layout=True)
    ax = fig.subplots()
    colours = [_GROUP_COLOURS.get(g, "tab:gray") for g in d["group"]]
    xerr = d["std"].to_numpy() if "std" in d else None
    ax.barh(d["feature"], d["importance"], color=colours, xerr=xerr)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10)
    from matplotlib.patches import Patch
    seen: List[str] = []
    for g in d["group"]:
        if g not in seen:
            seen.append(g)
    ax.legend(handles=[Patch(color=_GROUP_COLOURS.get(g, "tab:gray"), label=g) for g in seen],
              fontsize=7, loc="lower right", title="feature family")
    ax.grid(alpha=0.3, axis="x")
    return fig


def group_importance(df: pd.DataFrame) -> pd.DataFrame:
    """Importance summed per feature family (fraction of the total)."""
    g = df.groupby("group")["importance"].sum()
    total = float(g.sum())
    out = (g / total if total > 0 else g).rename("share").reset_index()
    return out.sort_values("share", ascending=False).reset_index(drop=True)


def save_importance(df: pd.DataFrame, name: str, kind: str, cfg: Config,
                    title: Optional[str] = None) -> Dict[str, Path]:
    """Write ``reports/<name>_<kind>.csv`` and ``figures/<name>_<kind>.png``."""
    cfg.paths.reports.mkdir(parents=True, exist_ok=True)
    cfg.paths.figures.mkdir(parents=True, exist_ok=True)
    csv = cfg.paths.reports / f"{name}_{kind}.csv"
    png = cfg.paths.figures / f"{name}_{kind}.png"
    df.to_csv(csv, index=False)
    plot_importance_bar(df, title or f"{name}: {kind}").savefig(png, dpi=130)
    return {"csv": csv, "png": png}


# --------------------------------------------------------------------------- #
# Permutation importance
# --------------------------------------------------------------------------- #
def permutation_importance_report(pipe: Any, X: pd.DataFrame, y: np.ndarray,
                                  n_repeats: int = 10, seed: int = 0,
                                  scoring: str = "f1_macro") -> pd.DataFrame:
    """Drop in ``scoring`` when one ORIGINAL feature column is shuffled.

    Should be computed on held-out data (the test welds). Columns that the
    pipeline discards (constant features) get importance 0.
    """
    from sklearn.inspection import permutation_importance
    res = permutation_importance(pipe, X, y, scoring=scoring, n_repeats=n_repeats,
                                 random_state=seed, n_jobs=1)
    return importance_frame(list(X.columns), res.importances_mean, res.importances_std)


# --------------------------------------------------------------------------- #
# SHAP
# --------------------------------------------------------------------------- #
def _shap_to_array(sv: Any) -> np.ndarray:
    """Normalise SHAP output to shape (samples, features, classes)."""
    if isinstance(sv, list):                       # older SHAP: list per class
        return np.stack([np.asarray(s) for s in sv], axis=-1)
    arr = np.asarray(sv)
    if arr.ndim == 2:                              # binary / regression
        return arr[:, :, None]
    return arr


def shap_report(pipe: Any, X: pd.DataFrame, feature_names: Sequence[str],
                class_names: Sequence[str], max_samples: int = 300, seed: int = 0
                ) -> Dict[str, Any]:
    """Mean |SHAP| overall and per class for a fitted tree-model pipeline.

    ``X`` holds the ORIGINAL feature columns (the pipeline's preprocessing is
    applied first); ``feature_names`` are the names after preprocessing.
    Returns ``{"overall": DataFrame, "per_class": DataFrame, "values": array,
    "X": array}``.
    """
    import shap
    clf = pipe.named_steps["clf"]
    if len(X) > max_samples:
        X = X.sample(max_samples, random_state=seed)
    Xt = np.asarray(pipe[:-1].transform(X), dtype=float)
    explainer = shap.TreeExplainer(clf)
    arr = _shap_to_array(explainer.shap_values(Xt))
    if arr.shape[1] != len(feature_names):
        raise ValueError(f"SHAP returned {arr.shape[1]} features, expected {len(feature_names)}")
    overall = importance_frame(feature_names, np.abs(arr).mean(axis=(0, 2)))
    per_class = pd.DataFrame(np.abs(arr).mean(axis=0), index=list(feature_names),
                             columns=list(class_names)[:arr.shape[2]])
    per_class.index.name = "feature"
    return {"overall": overall, "per_class": per_class.reset_index(), "values": arr, "X": Xt}


def save_shap_summary(res: Dict[str, Any], feature_names: Sequence[str],
                      class_names: Sequence[str], path: Path) -> Optional[Path]:
    """Beeswarm-style SHAP summary (uses pyplot internally). Best effort."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap
        arr = res["values"]
        k = int(np.argmax(np.abs(arr).mean(axis=(0, 1))))     # most influential class
        shap.summary_plot(arr[:, :, k], res["X"], feature_names=list(feature_names),
                          show=False, max_display=15)
        plt.title(f"SHAP summary (class '{list(class_names)[k]}')", fontsize=9)
        plt.gcf().savefig(path, dpi=130, bbox_inches="tight")
        plt.close("all")
        return path
    except Exception as exc:       # plotting must never break a training run
        logger.warning("SHAP summary plot skipped: %s", exc)
        return None


# --------------------------------------------------------------------------- #
# Orchestration from a saved model
# --------------------------------------------------------------------------- #
def _is_tree_model(clf: Any) -> bool:
    mod = type(clf).__module__
    return mod.startswith(("sklearn.tree", "sklearn.ensemble", "xgboost"))


def explain_bundle(bundle_path: Path, features: pd.DataFrame, cfg: Config,
                   do_permutation: bool = True, do_shap: bool = True) -> Dict[str, Any]:
    """Permutation importance and SHAP for a saved supervised sklearn bundle.

    The test partition is rebuilt from the experiment IDs stored in the bundle.
    """
    import joblib
    bundle = joblib.load(bundle_path)
    if bundle.get("kind") != "sklearn":
        raise ValueError("explain_bundle supports sklearn bundles only")
    name, pipe = bundle["name"], bundle["pipeline"]
    classes, cols = bundle["classes"], bundle["feature_columns"]
    test_ids = set(bundle.get("test_experiments", []))
    if not test_ids:
        raise ValueError("bundle has no stored test experiments; retrain the model")
    d = features[features["experiment_id"].isin(test_ids)].copy()
    if "phase" in d:
        d = d[d["phase"] == cfg.split.phase]
    d["y_label"] = d["labels"].map(lambda s: resolve_single_label(s, cfg.split.multilabel_policy))
    d = d[d["y_label"].isin(classes)]
    if d.empty:
        raise ValueError("no labelled test windows found for this bundle")
    X = d[cols]
    y = d["y_label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    out: Dict[str, Any] = {"model": name, "caveat": IMPORTANCE_CAVEAT,
                           "n_test_windows": int(len(d)),
                           "n_test_welds": int(d["experiment_id"].nunique())}
    if do_permutation:
        perm = permutation_importance_report(pipe, X, y, cfg.explain.permutation_repeats,
                                             cfg.split.seed)
        save_importance(perm, name, "permutation_importance", cfg,
                        f"{name}: permutation importance (test welds, drop in macro-F1)")
        group_importance(perm[perm["importance"] > 0]).to_csv(
            cfg.paths.reports / f"{name}_permutation_by_family.csv", index=False)
        out["permutation_top"] = perm.head(15).to_dict(orient="records")
    clf = pipe.named_steps["clf"]
    if do_shap and _is_tree_model(clf):
        try:
            res = shap_report(pipe, X, bundle["selected_features"], classes,
                              cfg.explain.shap_max_samples, cfg.split.seed)
            save_importance(res["overall"], name, "shap_importance", cfg,
                            f"{name}: mean |SHAP| (test windows)")
            res["per_class"].to_csv(cfg.paths.reports / f"{name}_shap_per_class.csv", index=False)
            save_shap_summary(res, bundle["selected_features"], classes,
                              cfg.paths.figures / f"{name}_shap_summary.png")
            out["shap_top"] = res["overall"].head(15).to_dict(orient="records")
        except Exception as exc:
            logger.warning("SHAP failed for %s: %s", name, exc)
            out["shap_error"] = str(exc)
    elif do_shap:
        out["shap_error"] = "SHAP TreeExplainer applies to tree models only"
    return out
