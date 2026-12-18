"""Model evaluation shared by all models.

Metrics
-------
accuracy, balanced accuracy, precision / recall / F1 (macro, weighted and per
class), confusion matrix, per-class false-positive and false-negative rate,
ROC-AUC and precision-recall AUC (one-vs-rest, macro over classes that have
both positive and negative examples), detection latency.

Two levels
----------
* window level: each window is one prediction. Windows inherit the weld's
  label, so this level is only a weak proxy and neighbouring windows are
  correlated.
* weld (experiment) level: window probabilities are averaged per experiment.
  With few welds these numbers have wide uncertainty; the number of test
  welds is always reported next to them.

Defect monitoring view
----------------------
``binary_defect_metrics`` collapses all non-normal classes into "not normal".
False negatives (missed non-normal windows) are reported prominently.
``detection_latency`` measures how long after a *known* defect onset the first
flag appears (time to the END of the first flagged window, since a window can
only be assessed once it is complete) and how often normal welds raise alarms.

All functions are pure (no global state) and return JSON-serialisable dicts.
"""

from __future__ import annotations

import json
import logging
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)

SYNTHETIC_WARNING = (
    "SYNTHETIC DATA: these numbers test the software only and say nothing about "
    "real weld-defect detection.")
EXPERIMENTAL_WARNING = (
    "EXPERIMENTAL and unvalidated. Acoustic anomalies are not confirmed weld "
    "defects. Do not connect these outputs to machine control or safety circuits.")


# --------------------------------------------------------------------------- #
# JSON helpers
# --------------------------------------------------------------------------- #
def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy/pandas objects; NaN/Inf become ``None``."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, Path)):
        return str(obj)
    return obj


def save_json(obj: Any, path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(to_jsonable(obj), indent=2))
    return p


# --------------------------------------------------------------------------- #
# Multi-class metrics
# --------------------------------------------------------------------------- #
def per_class_error_rates(cm: np.ndarray, classes: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """One-vs-rest false-positive and false-negative rates from a confusion matrix
    (rows = true class, columns = predicted)."""
    total = cm.sum()
    out: Dict[str, Dict[str, float]] = {}
    for i, c in enumerate(classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        out[c] = {
            "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan"),
            "fnr": float(fn / (fn + tp)) if (fn + tp) > 0 else float("nan"),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        }
    return out


def _ovr_curves(y_idx: np.ndarray, proba: np.ndarray) -> Tuple[Dict[int, float], Dict[int, float]]:
    aucs: Dict[int, float] = {}
    aps: Dict[int, float] = {}
    for k in range(proba.shape[1]):
        yk = (y_idx == k)
        if yk.sum() == 0 or yk.sum() == yk.size:
            continue
        aucs[k] = float(roc_auc_score(yk, proba[:, k]))
        aps[k] = float(average_precision_score(yk, proba[:, k]))
    return aucs, aps


def _balanced_accuracy(yt: np.ndarray, yp: np.ndarray) -> float:
    """Balanced accuracy over the classes present in ``yt`` (a single-class fold is valid; the
    library warns about it, which is not useful here)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return float(balanced_accuracy_score(yt, yp))


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str],
                           classes: Sequence[str],
                           proba: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Full multi-class evaluation. ``proba`` columns must follow ``classes``."""
    classes = list(classes)
    yt, yp = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    if yt.size == 0:
        raise ValueError("no samples to evaluate")
    cm = confusion_matrix(yt, yp, labels=classes)
    p, r, f1, support = precision_recall_fscore_support(
        yt, yp, labels=classes, average=None, zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(
        yt, yp, labels=classes, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(
        yt, yp, labels=classes, average="weighted", zero_division=0)
    out: Dict[str, Any] = {
        "n_samples": int(yt.size),
        "classes": classes,
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": _balanced_accuracy(yt, yp),
        "precision_macro": float(pm), "recall_macro": float(rm), "f1_macro": float(fm),
        "precision_weighted": float(pw), "recall_weighted": float(rw), "f1_weighted": float(fw),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f1[i]), "support": int(support[i])}
                      for i, c in enumerate(classes)},
        "confusion_matrix": cm.tolist(),
        "error_rates": per_class_error_rates(cm, classes),
        "classification_report": classification_report(
            yt, yp, labels=classes, zero_division=0),
        "roc_auc_macro_ovr": float("nan"),
        "pr_auc_macro_ovr": float("nan"),
    }
    if proba is not None:
        proba = np.asarray(proba, dtype=float)
        if proba.shape != (yt.size, len(classes)):
            raise ValueError(f"proba has shape {proba.shape}, expected "
                             f"{(yt.size, len(classes))}")
        idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([idx[c] for c in yt])
        aucs, aps = _ovr_curves(y_idx, proba)
        if aucs:
            out["roc_auc_macro_ovr"] = float(np.mean(list(aucs.values())))
            out["pr_auc_macro_ovr"] = float(np.mean(list(aps.values())))
            out["roc_auc_per_class"] = {classes[k]: v for k, v in aucs.items()}
            out["pr_auc_per_class"] = {classes[k]: v for k, v in aps.items()}
    return out


# --------------------------------------------------------------------------- #
# Binary "not normal" monitoring view
# --------------------------------------------------------------------------- #
def binary_defect_metrics(is_defect_true: Sequence[bool], is_defect_pred: Sequence[bool],
                          score: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """Not-normal (positive) vs normal. ``score``: higher = more anomalous."""
    yt = np.asarray(is_defect_true, dtype=bool)
    yp = np.asarray(is_defect_pred, dtype=bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum(~yt & yp))
    fn = int(np.sum(yt & ~yp))
    tn = int(np.sum(~yt & ~yp))
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * prec * rec / (prec + rec)
          if (not math.isnan(prec) and not math.isnan(rec) and (prec + rec) > 0)
          else float("nan"))
    out: Dict[str, Any] = {
        "n": int(yt.size), "n_positive": int(yt.sum()), "n_negative": int((~yt).sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": prec, "recall": rec, "f1": f1,
        "fpr": fp / (fp + tn) if (fp + tn) else float("nan"),
        "fnr": fn / (fn + tp) if (fn + tp) else float("nan"),
        "accuracy": (tp + tn) / yt.size if yt.size else float("nan"),
        "prevalence": float(yt.mean()) if yt.size else float("nan"),
        "roc_auc": float("nan"), "pr_auc": float("nan"),
    }
    if score is not None and 0 < yt.sum() < yt.size:
        s = np.asarray(score, dtype=float)
        out["roc_auc"] = float(roc_auc_score(yt, s))
        out["pr_auc"] = float(average_precision_score(yt, s))
    return out


def aggregate_by_experiment(df: pd.DataFrame, proba: np.ndarray, classes: Sequence[str],
                            true_col: str = "y_true") -> pd.DataFrame:
    """Average window probabilities per experiment -> weld-level prediction."""
    classes = list(classes)
    tmp = pd.DataFrame(proba, columns=classes, index=df.index)
    tmp["experiment_id"] = df["experiment_id"].to_numpy()
    mean = tmp.groupby("experiment_id")[classes].mean()
    truth = df.groupby("experiment_id")[true_col].first()
    out = mean.copy()
    out["y_true"] = truth.reindex(mean.index)
    out["y_pred"] = mean.idxmax(axis=1)
    out["n_windows"] = df.groupby("experiment_id").size().reindex(mean.index)
    return out.reset_index()


# --------------------------------------------------------------------------- #
# Detection latency
# --------------------------------------------------------------------------- #
def detection_latency(df: pd.DataFrame, flag_col: str = "flag") -> Dict[str, Any]:
    """Latency of flags relative to KNOWN defect onsets.

    ``df`` needs: ``experiment_id, start_s, end_s, <flag_col>, defect_onset_s``
    (NaN when no timed defect) and ``is_normal`` (bool, weld labelled normal).

    * defective weld with a timed onset: ``detected`` if any window with
      ``end_s > onset`` is flagged; latency = (end_s of first such window) -
      onset. Flags that finish before the onset count as early flags.
    * normal weld: counted as false-alarm weld if any window is flagged.

    Latency includes the window duration (a window cannot be judged before it
    ends) and does not include computation or acquisition delays.
    """
    rows: List[Dict[str, Any]] = []
    for eid, g in df.sort_values("start_s").groupby("experiment_id"):
        flags = g[flag_col].to_numpy(dtype=bool)
        onset = g["defect_onset_s"].iloc[0]
        if pd.notna(onset):
            after = g["end_s"].to_numpy() > onset
            hit = np.flatnonzero(flags & after)
            early = int(np.sum(flags & ~after))
            rows.append({
                "experiment_id": eid, "kind": "defective", "onset_s": float(onset),
                "detected": bool(hit.size),
                "first_flag_end_s": float(g["end_s"].to_numpy()[hit[0]]) if hit.size else np.nan,
                "latency_s": (float(g["end_s"].to_numpy()[hit[0]] - onset)
                              if hit.size else np.nan),
                "early_flag_windows": early})
        elif bool(g["is_normal"].iloc[0]):
            rows.append({"experiment_id": eid, "kind": "normal", "onset_s": np.nan,
                         "detected": bool(flags.any()), "first_flag_end_s": np.nan,
                         "latency_s": np.nan, "early_flag_windows": int(flags.sum())})
    per = pd.DataFrame(rows)
    out: Dict[str, Any] = {"per_experiment": per.to_dict(orient="records"),
                           "n_defective_timed": 0, "n_normal": 0}
    if per.empty:
        return out
    d = per[per["kind"] == "defective"]
    n = per[per["kind"] == "normal"]
    out.update({
        "n_defective_timed": int(len(d)),
        "n_defective_detected": int(d["detected"].sum()) if len(d) else 0,
        "detection_rate": float(d["detected"].mean()) if len(d) else float("nan"),
        "median_latency_s": float(d["latency_s"].median()) if d["latency_s"].notna().any() else float("nan"),
        "mean_latency_s": float(d["latency_s"].mean()) if d["latency_s"].notna().any() else float("nan"),
        "max_latency_s": float(d["latency_s"].max()) if d["latency_s"].notna().any() else float("nan"),
        "n_normal": int(len(n)),
        "normal_welds_with_alarm": int(n["detected"].sum()) if len(n) else 0,
        "normal_weld_false_alarm_rate": float(n["detected"].mean()) if len(n) else float("nan"),
        "early_flag_windows_defective": int(d["early_flag_windows"].sum()) if len(d) else 0,
    })
    return out


# --------------------------------------------------------------------------- #
# Plots (Matplotlib Figure objects, no pyplot state)
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(cm: np.ndarray, classes: Sequence[str], title: str = "Confusion matrix",
                          normalize: bool = False) -> Figure:
    cm = np.asarray(cm, dtype=float)
    shown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    n = len(classes)
    fig = Figure(figsize=(max(4.0, 0.9 * n + 2), max(3.5, 0.8 * n + 1.8)), constrained_layout=True)
    ax = fig.subplots()
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(n), labels=list(classes), rotation=45, ha="right")
    ax.set_yticks(range(n), labels=list(classes))
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    thresh = shown.max() / 2 if shown.size else 0
    for i in range(n):
        for j in range(n):
            txt = f"{shown[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if shown[i, j] > thresh else "black", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return fig


def plot_roc_pr(is_defect_true: Sequence[bool], score: Sequence[float],
                title: str = "Not-normal vs normal") -> Figure:
    yt = np.asarray(is_defect_true, dtype=bool)
    s = np.asarray(score, dtype=float)
    fig = Figure(figsize=(9, 3.6), constrained_layout=True)
    a1, a2 = fig.subplots(1, 2)
    if 0 < yt.sum() < yt.size:
        fpr, tpr, _ = roc_curve(yt, s)
        a1.plot(fpr, tpr, label=f"AUC={roc_auc_score(yt, s):.3f}")
        pr, rc, _ = precision_recall_curve(yt, s)
        a2.plot(rc, pr, label=f"AP={average_precision_score(yt, s):.3f}")
        a2.axhline(yt.mean(), color="gray", ls=":", label="prevalence")
    a1.plot([0, 1], [0, 1], color="gray", ls=":")
    a1.set_xlabel("False-positive rate")
    a1.set_ylabel("True-positive rate")
    a1.set_title(f"ROC - {title}", fontsize=9)
    a2.set_xlabel("Recall")
    a2.set_ylabel("Precision")
    a2.set_title(f"Precision-recall - {title}", fontsize=9)
    for a in (a1, a2):
        a.grid(alpha=0.3)
        if a.get_legend_handles_labels()[0]:          # nothing to label when only one class exists
            a.legend(fontsize=8)
    return fig


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
def df_to_markdown(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """Minimal Markdown table (avoids the optional ``tabulate`` dependency)."""
    if df.empty:
        return "_(empty)_"

    def fmt(v: Any) -> str:
        if isinstance(v, (float, np.floating)):
            return "n/a" if not math.isfinite(float(v)) else floatfmt.format(float(v))
        return str(v)

    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


def metrics_summary_row(model: str, level: str, m: Dict[str, Any],
                        extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Flat row for the comparison table from a ``classification_metrics`` dict."""
    row: Dict[str, Any] = {
        "model": model, "level": level, "n": m.get("n_samples"),
        "accuracy": m.get("accuracy"), "balanced_accuracy": m.get("balanced_accuracy"),
        "precision_macro": m.get("precision_macro"), "recall_macro": m.get("recall_macro"),
        "f1_macro": m.get("f1_macro"), "roc_auc": m.get("roc_auc_macro_ovr"),
        "pr_auc": m.get("pr_auc_macro_ovr"),
    }
    if extra:
        row.update(extra)
    return row


def write_model_report(name: str, payload: Dict[str, Any], reports_dir: Path,
                       title: Optional[str] = None, is_synthetic: bool = False) -> Tuple[Path, Path]:
    """Write ``<name>_metrics.json`` and ``<name>_report.md``."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    jpath = save_json(payload, reports_dir / f"{name}_metrics.json")
    lines = [f"# {title or name}", ""]
    if is_synthetic:
        lines += [f"> **{SYNTHETIC_WARNING}**", ""]
    lines += [f"> {EXPERIMENTAL_WARNING}", ""]
    for key in ("dataset", "split", "hyperparameters", "notes"):
        if key in payload:
            lines += [f"## {key.capitalize()}", "", "```json",
                      json.dumps(to_jsonable(payload[key]), indent=2), "```", ""]
    for level in ("window_level", "weld_level"):
        m = payload.get(level)
        if not m:
            continue
        lines += [f"## {level.replace('_', ' ').capitalize()} metrics", ""]
        flat = {k: v for k, v in m.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)}
        lines += [df_to_markdown(pd.DataFrame([flat])), ""]
        if "confusion_matrix" in m:
            cm = pd.DataFrame(m["confusion_matrix"], index=m["classes"], columns=m["classes"])
            lines += ["Confusion matrix (rows = true, columns = predicted):", "",
                      df_to_markdown(cm.reset_index().rename(columns={"index": "true"}),
                                     floatfmt="{:.0f}"), ""]
        if "classification_report" in m:
            lines += ["```", m["classification_report"], "```", ""]
        if "error_rates" in m:
            er = pd.DataFrame(m["error_rates"]).T.reset_index().rename(columns={"index": "class"})
            lines += ["One-vs-rest error rates:", "", df_to_markdown(er), ""]
    for key in ("defect_monitoring", "weld_monitoring", "detection_latency"):
        sec = payload.get(key)
        if sec:
            simple = {k: v for k, v in sec.items() if k != "per_experiment"}
            lines += [f"## {key.replace('_', ' ').capitalize()}", "", "```json",
                      json.dumps(to_jsonable(simple), indent=2), "```", ""]
    mpath = reports_dir / f"{name}_report.md"
    mpath.write_text("\n".join(lines))
    return jpath, mpath


def build_comparison(reports_dir: Path) -> pd.DataFrame:
    """Read every ``*_metrics.json`` with a ``summary`` list and tabulate."""
    rows: List[Dict[str, Any]] = []
    for p in sorted(Path(reports_dir).glob("*_metrics.json")):
        try:
            data = json.loads(p.read_text())
        except json.JSONDecodeError:
            logger.warning("unreadable report %s", p)
            continue
        for r in data.get("summary", []):
            r = dict(r)
            r.setdefault("is_synthetic", data.get("is_synthetic"))
            rows.append(r)
    return pd.DataFrame(rows)


def write_comparison(reports_dir: Path) -> Tuple[pd.DataFrame, Path, Path]:
    """Create ``model_comparison.csv`` and ``model_comparison.md``."""
    reports_dir = Path(reports_dir)
    df = build_comparison(reports_dir)
    csv = reports_dir / "model_comparison.csv"
    md = reports_dir / "model_comparison.md"
    df.to_csv(csv, index=False)
    header = ["# Model comparison", "", f"> {EXPERIMENTAL_WARNING}", ""]
    if not df.empty and bool(df.get("is_synthetic", pd.Series(dtype=bool)).fillna(False).any()):
        header += [f"> **{SYNTHETIC_WARNING}**", ""]
    md.write_text("\n".join(header + [df_to_markdown(df)]))
    return df, csv, md
