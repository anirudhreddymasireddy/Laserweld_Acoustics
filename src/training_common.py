"""Shared machinery for all supervised trainers (leakage-safe by design).

What lives here
---------------
``assess_dataset``        inspect labels / sample counts and EXPLAIN whether the
                          proposed supervised and anomaly experiments are
                          supported. Training is refused when they are not.
``grouped_split``         split by complete welding experiment (never by
                          window) with per-class stratification; train / val /
                          test never share an ``experiment_id``.
``build_pipeline``        imputation, zero-variance removal, optional scaling and
                          optional k-best selection - all fitted on training
                          data only because they live inside the Pipeline.
``run_supervised_sklearn`` fit, (group-aware) tune, evaluate at window and weld
                          level, write reports and save the model bundle.

Scientific guard-rails
----------------------
* Labels are taken from ``metadata.csv`` (independent inspection records);
  nothing here infers a defect label from sound.
* Welds with several labels follow ``split.multilabel_policy``
  ("exclude" by default, because single-label training would misrepresent them).
* Synthetic and real data are never mixed unless explicitly allowed.
* If the data contain only normal welds, supervised training raises
  :class:`InsufficientDataError` and only anomaly detection is offered.
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import NORMAL_LABEL, Config, default_config
from .data_loader import parse_labels
from .evaluation import (
    EXPERIMENTAL_WARNING,
    SYNTHETIC_WARNING,
    aggregate_by_experiment,
    binary_defect_metrics,
    classification_metrics,
    detection_latency,
    metrics_summary_row,
    plot_confusion_matrix,
    plot_roc_pr,
    save_json,
    write_model_report,
)
from .feature_extraction import feature_columns

logger = logging.getLogger(__name__)


class InsufficientDataError(RuntimeError):
    """The dataset cannot support the requested experiment."""


# --------------------------------------------------------------------------- #
# Loading and basic helpers
# --------------------------------------------------------------------------- #
GROUP_COL = "group_id"


def usable_windows(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Windows of the configured phase (welding) that are not flagged as voice / manual
    exclusion. Used for training, evaluation and the dataset assessment."""
    d = df[df["phase"] == cfg.split.phase] if "phase" in df else df
    if "excluded" in d and cfg.interference.exclude_flagged_windows:
        d = d[~d["excluded"].fillna(False).astype(bool)]
    return d


def with_group_col(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a ``group_id`` column (the independent unit for all splits). A table
    without one treats every recording as its own group."""
    if GROUP_COL in df.columns and df[GROUP_COL].notna().all():
        return df
    out = df.copy()
    base = out["experiment_id"] if GROUP_COL not in out else out[GROUP_COL].fillna(out["experiment_id"])
    out[GROUP_COL] = base.astype(str)
    return out


def load_features(path: Path) -> pd.DataFrame:
    """Read ``features.csv`` with sane dtypes."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the feature-extraction stage first.")
    df = pd.read_csv(path)
    df["experiment_id"] = df["experiment_id"].astype(str)
    df = with_group_col(df)
    df[GROUP_COL] = df[GROUP_COL].astype(str)
    df["labels"] = df["labels"].fillna("").astype(str)
    df["excluded"] = df["excluded"].fillna(False).astype(bool) if "excluded" in df else False
    df["exclusion_reason"] = (df["exclusion_reason"].fillna("").astype(str)
                              if "exclusion_reason" in df else "")
    if "is_synthetic" in df:
        df["is_synthetic"] = df["is_synthetic"].astype(bool)
    return df


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def resolve_single_label(labels: str, policy: str = "exclude") -> Optional[str]:
    """Single training label of a weld, or ``None`` if unlabelled / excluded.

    A weld with several labels is excluded (``policy='exclude'``) or takes its
    first label (``'first'``). Multi-label modelling is a future extension; the
    metadata schema already supports it.
    """
    labs = parse_labels(labels)
    if not labs:
        return None
    if len(labs) == 1:
        return labs[0]
    return labs[0] if policy == "first" else None


def experiment_table(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per independent group (``group_id``; by default one recording each):
    labels, resolved label, window count, flags."""
    df = with_group_col(df)
    g = df.groupby(GROUP_COL, sort=True)
    exp = pd.DataFrame({
        "labels": g["labels"].first(),
        "n_recordings": g["experiment_id"].nunique(),
        "n_windows": g.size(),
        "is_synthetic": g["is_synthetic"].first() if "is_synthetic" in df else False,
        "sample_rate_hz": g["sample_rate_hz"].first(),
        "laser_power_w": (g["laser_power_w"].first() if "laser_power_w" in df else np.nan),
    }).reset_index()
    exp["n_labels"] = exp["labels"].map(lambda s: len(parse_labels(s)))
    exp["y_label"] = exp["labels"].map(
        lambda s: resolve_single_label(s, cfg.split.multilabel_policy))
    return exp


# --------------------------------------------------------------------------- #
# Dataset assessment
# --------------------------------------------------------------------------- #
@dataclass
class DatasetAssessment:
    n_windows: int = 0
    n_experiments: int = 0          # independent groups (the unit of every split)
    n_recordings: int = 0
    experiments_per_class: Dict[str, int] = field(default_factory=dict)
    windows_per_class: Dict[str, int] = field(default_factory=dict)
    n_unlabelled: int = 0
    n_multilabel: int = 0
    eligible_classes: List[str] = field(default_factory=list)
    excluded_classes: Dict[str, str] = field(default_factory=dict)
    imbalance_ratio: float = float("nan")
    n_synthetic: int = 0
    n_real: int = 0
    sample_rates_hz: List[float] = field(default_factory=list)
    supervised_ok: bool = False
    anomaly_ok: bool = False
    supervised_blockers: List[str] = field(default_factory=list)
    anomaly_blockers: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    power_table: Dict[str, Dict[str, int]] = field(default_factory=dict)   # class -> power -> welds

    @property
    def is_synthetic_only(self) -> bool:
        return self.n_synthetic > 0 and self.n_real == 0

    def to_markdown(self) -> str:
        L = ["# Dataset assessment", ""]
        if self.is_synthetic_only:
            L += [f"> **{SYNTHETIC_WARNING}**", ""]
        L += [f"- windows: **{self.n_windows}**, recordings: **{self.n_recordings}**, "
              f"independent groups (the unit of every split): **{self.n_experiments}** "
              f"({self.n_real} real, {self.n_synthetic} synthetic)",
              f"- unlabelled welds: {self.n_unlabelled}; multi-label welds: {self.n_multilabel}",
              f"- sampling rate(s): {self.sample_rates_hz} Hz", "",
              "| class | welds | windows | eligible |", "|---|---|---|---|"]
        for c in sorted(self.experiments_per_class):
            L.append(f"| {c} | {self.experiments_per_class[c]} | "
                     f"{self.windows_per_class.get(c, 0)} | "
                     f"{'yes' if c in self.eligible_classes else 'no: ' + self.excluded_classes.get(c, '')} |")
        if self.power_table:
            powers = sorted({p for row in self.power_table.values() for p in row},
                            key=lambda s: float(s.split()[0]))
            L += ["", "Welds per class and laser power (check that classes share powers):", "",
                  "| class | " + " | ".join(powers) + " |", "|---|" + "---|" * len(powers)]
            for c in sorted(self.power_table):
                L.append(f"| {c} | " + " | ".join(
                    str(self.power_table[c].get(p, 0)) for p in powers) + " |")
        L += ["", "## Supervised classification (Decision Tree, Random Forest, XGBoost, CNNs)",
              f"**{'SUPPORTED' if self.supervised_ok else 'NOT SUPPORTED'}**"]
        L += [f"- {b}" for b in self.supervised_blockers]
        L += ["", "## Anomaly detection (Isolation Forest)",
              f"**{'SUPPORTED' if self.anomaly_ok else 'NOT SUPPORTED'}**"]
        L += [f"- {b}" for b in self.anomaly_blockers]
        if self.notes:
            L += ["", "## Notes and cautions"] + [f"- {n}" for n in self.notes]
        return "\n".join(L) + "\n"


def power_balance(lab: pd.DataFrame, classes: Sequence[str], width_w: float = 10.0
                  ) -> Tuple[Dict[str, Dict[str, int]], List[str]]:
    """Welds per (class, laser power bin) and warnings about power confounding.

    ``lab`` has one row per weld with ``y_label`` and ``laser_power_w``. If two classes
    share no laser power, a model can separate them through power-related acoustics
    without learning anything about the condition itself.
    """
    if "laser_power_w" not in lab or lab["laser_power_w"].isna().all():
        return {}, ["laser_power_w is missing for all welds: cannot check whether laser "
                    "power is confounded with the class."]
    notes: List[str] = []
    n_missing = int(lab["laser_power_w"].isna().sum())
    if n_missing:
        notes.append(f"laser_power_w is missing for {n_missing} labelled weld(s); they are "
                     "left out of the power-balance check.")
    d = lab[lab["laser_power_w"].notna()].copy()
    d["power_bin"] = (d["laser_power_w"] / width_w).round() * width_w
    table: Dict[str, Dict[str, int]] = {}
    sets: Dict[str, set] = {}
    for c, g in d.groupby("y_label"):
        counts = g["power_bin"].value_counts().sort_index()
        table[str(c)] = {f"{int(p)} W": int(n) for p, n in counts.items()}
        sets[str(c)] = set(g["power_bin"])
    cls = [c for c in classes if c in sets]
    disjoint = [(a, b) for i, a in enumerate(cls) for b in cls[i + 1:] if not (sets[a] & sets[b])]
    if disjoint:
        pairs = ", ".join(f"{a} vs {b}" for a, b in disjoint[:5])
        notes.append(f"CONFOUNDING: these class pairs share no laser power: {pairs}. A model "
                     "can separate them by power-related sound alone. Record every class at "
                     "the same power(s) before trusting any result.")
    return table, notes


def assess_dataset(df: pd.DataFrame, cfg: Optional[Config] = None) -> DatasetAssessment:
    """Decide, with reasons, which experiments the available data can support."""
    cfg = cfg or default_config()
    sc = cfg.split
    a = DatasetAssessment()
    if df.empty:
        a.supervised_blockers.append("feature table is empty")
        a.anomaly_blockers.append("feature table is empty")
        return a
    d = usable_windows(df, cfg)
    a.n_windows = int(len(d))
    in_phase = df[df["phase"] == sc.phase] if "phase" in df else df
    if "excluded" in in_phase and in_phase["excluded"].fillna(False).astype(bool).any():
        ex = in_phase[in_phase["excluded"].fillna(False).astype(bool)]
        why = ex["exclusion_reason"].value_counts().to_dict()
        a.notes.append(f"{len(ex)} of {len(in_phase)} welding windows are excluded (voices or "
                       f"manual marks: {why}); they are not used for training or evaluation.")
    exp = experiment_table(d, cfg)
    a.n_experiments = int(len(exp))
    a.n_recordings = int(d["experiment_id"].nunique())
    mixed_groups = d.groupby(GROUP_COL)["labels"].nunique() if GROUP_COL in d else None
    if mixed_groups is not None and (mixed_groups > 1).any():
        msg = ("some groups contain recordings with different labels: "
               f"{mixed_groups.index[mixed_groups > 1].tolist()[:5]}")
        a.supervised_blockers.append(msg)
        a.anomaly_blockers.append(msg)
    a.n_unlabelled = int((exp["n_labels"] == 0).sum())
    a.n_multilabel = int((exp["n_labels"] > 1).sum())
    a.n_synthetic = int(exp["is_synthetic"].sum())
    a.n_real = a.n_experiments - a.n_synthetic
    a.sample_rates_hz = sorted({round(float(r), 1) for r in exp["sample_rate_hz"]})

    lab = exp[exp["y_label"].notna()]
    a.experiments_per_class = {k: int(v) for k, v in lab.groupby("y_label").size().items()}
    a.windows_per_class = {k: int(v) for k, v in lab.groupby("y_label")["n_windows"].sum().items()}
    for c, n in a.experiments_per_class.items():
        nw = a.windows_per_class[c]
        if n < sc.min_experiments_per_class:
            a.excluded_classes[c] = f"{n} weld(s) < {sc.min_experiments_per_class} required"
        elif nw < sc.min_windows_per_class:
            a.excluded_classes[c] = f"{nw} windows < {sc.min_windows_per_class} required"
        else:
            a.eligible_classes.append(c)

    labelled_classes = sorted(a.experiments_per_class)
    a.power_table, power_notes = power_balance(lab, labelled_classes)
    a.notes.extend(power_notes)

    if a.n_multilabel:
        a.notes.append(
            f"{a.n_multilabel} weld(s) carry several labels; policy "
            f"'{sc.multilabel_policy}' is applied for single-label training.")
    if len(a.sample_rates_hz) > 1:
        msg = f"recordings use different sampling rates {a.sample_rates_hz}"
        a.supervised_blockers.append(msg)
        a.anomaly_blockers.append(msg)
    if a.n_synthetic and a.n_real and not sc.allow_mixed_synthetic:
        msg = "synthetic and real recordings are mixed (set split.allow_mixed_synthetic to override)"
        a.supervised_blockers.append(msg)
        a.anomaly_blockers.append(msg)

    # ---- supervised
    if not a.experiments_per_class:
        a.supervised_blockers.append("no labelled welds. Labels must come from inspection records.")
    for c, why in a.excluded_classes.items():
        a.supervised_blockers.append(f"class '{c}' excluded from training: {why}")
    if len(a.eligible_classes) < sc.min_classes:
        a.supervised_blockers.append(
            f"only {len(a.eligible_classes)} eligible class(es) {a.eligible_classes}; "
            f"at least {sc.min_classes} are required")
    if a.eligible_classes == [NORMAL_LABEL]:
        others = [c for c in a.experiments_per_class if c != NORMAL_LABEL]
        if others:
            a.supervised_blockers.append(
                f"only 'normal' has enough independent groups; {others} have too few for a "
                "train/test split. Use `main.py power-cv` (leave one laser power out) for these "
                "classes, and the anomaly detector.")
        else:
            a.supervised_blockers.append(
                "only normal welds are available: a supervised defect classifier would be "
                "meaningless. Use anomaly detection only.")
    elif a.eligible_classes and NORMAL_LABEL not in a.eligible_classes:
        a.notes.append("no eligible 'normal' class: the classifier would only separate "
                       "defect types and cannot say whether a weld is normal.")
    blocking = [b for b in a.supervised_blockers if not b.startswith("class '")]
    a.supervised_ok = bool(a.eligible_classes) and not blocking
    if a.supervised_ok:
        elig_w = [a.windows_per_class[c] for c in a.eligible_classes]
        a.imbalance_ratio = float(max(elig_w) / max(min(elig_w), 1))
        if a.imbalance_ratio > 3:
            a.notes.append(f"class imbalance (largest/smallest = {a.imbalance_ratio:.1f}): "
                           "class weights are used; judge models by recall / balanced "
                           "accuracy, not accuracy.")
        smallest = min(a.experiments_per_class[c] for c in a.eligible_classes)
        n_test = max(1, int(round(sc.test_size * smallest)))
        a.notes.append(
            f"smallest eligible class has {smallest} welds -> about {n_test} held-out "
            "weld(s) in the test set. Weld-level metrics therefore have very coarse "
            "resolution and wide uncertainty; treat results as exploratory.")
    a.notes.append("Window-level labels are inherited from the whole weld; a defective weld "
                   "can contain many windows that sound normal.")

    # ---- anomaly detection
    n_norm = a.experiments_per_class.get(NORMAL_LABEL, 0)
    if cfg.anomaly.use_unlabelled_for_training:
        n_norm += a.n_unlabelled
        a.notes.append("unlabelled welds are used as 'normal' training data; they may "
                       "contain defects (contaminated training set).")
    if n_norm < sc.min_normal_experiments_for_anomaly:
        a.anomaly_blockers.append(
            f"{n_norm} normal weld(s) < {sc.min_normal_experiments_for_anomaly} required "
            "(needs training, threshold-calibration and held-out normal welds)")
    a.anomaly_ok = not a.anomaly_blockers
    return a


def write_assessment(a: DatasetAssessment, cfg: Config) -> Path:
    cfg.paths.reports.mkdir(parents=True, exist_ok=True)
    p = cfg.paths.reports / "dataset_assessment.md"
    p.write_text(a.to_markdown())
    return p


# --------------------------------------------------------------------------- #
# Group-wise splitting
# --------------------------------------------------------------------------- #
@dataclass
class SplitResult:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    classes: List[str]
    seed: int

    def ids(self) -> Dict[str, List[str]]:
        """Recording IDs per partition."""
        return {k: sorted(getattr(self, k)["experiment_id"].unique().tolist())
                for k in ("train", "val", "test")}

    def group_ids(self) -> Dict[str, List[str]]:
        """Group IDs (the unit that was split) per partition."""
        return {k: sorted(with_group_col(getattr(self, k))[GROUP_COL].unique().tolist())
                for k in ("train", "val", "test")}


def assert_no_leakage(*parts: pd.DataFrame) -> None:
    """Raise if any recording (``experiment_id``) or group (``group_id``) appears in more
    than one partition."""
    for col in ("experiment_id", GROUP_COL):
        if not all(col in p.columns for p in parts):
            continue
        seen: Dict[str, int] = {}
        for i, p in enumerate(parts):
            for eid in p[col].unique():
                if eid in seen and seen[eid] != i:
                    raise AssertionError(
                        f"DATA LEAKAGE: {col} {eid!r} appears in partitions "
                        f"{seen[eid]} and {i}")
                seen[eid] = i


def _hold_out(labels_by_exp: pd.Series, frac: float, rng: np.random.Generator,
              require_each_class: bool) -> Tuple[List[str], List[str]]:
    """Stratified experiment-level hold-out. Returns (rest_ids, held_ids)."""
    rest: List[str] = []
    held: List[str] = []
    for cls in sorted(labels_by_exp.unique()):
        ids = sorted(labels_by_exp.index[labels_by_exp == cls].tolist())
        rng.shuffle(ids)
        if len(ids) < 2:
            if require_each_class:
                raise InsufficientDataError(
                    f"class '{cls}' has {len(ids)} weld(s): cannot hold one out and keep "
                    "one for training")
            rest += ids
            continue
        n_hold = min(max(1, int(round(frac * len(ids)))), len(ids) - 1)
        held += ids[:n_hold]
        rest += ids[n_hold:]
    return rest, held


def grouped_split(df: pd.DataFrame, cfg: Config, y_col: str = "y_label",
                  need_val: bool = False) -> SplitResult:
    """Stratified train / (val) / test split by complete experiment.

    ``df`` must contain ``y_col`` and ``group_id`` (else each recording is its own
    group). All windows of a group, hence of every recording in it, go to the same
    partition, and all recordings of a group must share one label.
    """
    sc = cfg.split
    df = with_group_col(df)
    n_labels = df.groupby(GROUP_COL)[y_col].nunique()
    if (n_labels > 1).any():
        raise ValueError("groups with recordings of different labels cannot be split as one "
                         f"unit: {n_labels.index[n_labels > 1].tolist()[:5]}")
    per_exp = df.groupby(GROUP_COL)[y_col].first()
    rng = np.random.default_rng(sc.seed)
    train_ids, test_ids = _hold_out(per_exp, sc.test_size, rng, require_each_class=True)
    val_ids: List[str] = []
    if need_val:
        sub = per_exp.loc[train_ids]
        train_ids, val_ids = _hold_out(sub, sc.val_size, rng, require_each_class=False)
        if not val_ids:
            raise InsufficientDataError(
                "not enough welds per class to build a validation set "
                "(need >= 2 training welds in at least one class)")
    tr = df[df[GROUP_COL].isin(train_ids)].copy()
    va = df[df[GROUP_COL].isin(val_ids)].copy()
    te = df[df[GROUP_COL].isin(test_ids)].copy()
    assert_no_leakage(tr, va, te)
    return SplitResult(tr, va, te, sorted(per_exp.unique().tolist()), sc.seed)


def prepare_supervised_table(df: pd.DataFrame, cfg: Config,
                             assessment: Optional[DatasetAssessment] = None
                             ) -> Tuple[pd.DataFrame, List[str]]:
    """Weld-phase windows of labelled welds in eligible classes.

    Adds ``y_label``. Raises :class:`InsufficientDataError` with the full
    explanation when the assessment does not support supervised training.
    """
    assessment = assessment or assess_dataset(df, cfg)
    if not assessment.supervised_ok:
        raise InsufficientDataError(
            "Supervised training is not supported by this dataset:\n- "
            + "\n- ".join(assessment.supervised_blockers))
    d = usable_windows(df, cfg).copy()
    d["y_label"] = d["labels"].map(lambda s: resolve_single_label(s, cfg.split.multilabel_policy))
    d = d[d["y_label"].isin(assessment.eligible_classes)].copy()
    return d, list(assessment.eligible_classes)


def make_group_cv(train: pd.DataFrame, cfg: Config, y_col: str = "y_label"
                  ) -> Optional[List[Tuple[np.ndarray, np.ndarray]]]:
    """Group-aware, stratified CV folds (lists of index arrays), or ``None`` if
    there are too few welds per class for >= 2 folds."""
    from sklearn.model_selection import StratifiedGroupKFold
    train = with_group_col(train)
    per_class = train.groupby(y_col)[GROUP_COL].nunique()
    n_splits = min(cfg.split.cv_folds, int(per_class.min()))
    if n_splits < 2:
        return None
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cfg.split.seed)
    return list(cv.split(train, train[y_col], train[GROUP_COL]))


# --------------------------------------------------------------------------- #
# Sklearn pipeline construction
# --------------------------------------------------------------------------- #
def build_pipeline(estimator: Any, cfg: Config, n_features: int,
                   scale: bool = False, scaler: str = "standard"):
    """Pipeline: median imputation -> zero-variance removal -> (scaler) ->
    (k-best) -> estimator. Every fitted statistic comes from training data only.
    """
    from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler, StandardScaler

    steps: List[Tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("variance", VarianceThreshold(cfg.selection.variance_threshold)),
    ]
    if scale:
        steps.append(("scaler", RobustScaler() if scaler == "robust" else StandardScaler()))
    if cfg.selection.k_best:
        steps.append(("kbest", SelectKBest(f_classif, k=min(cfg.selection.k_best, n_features))))
    steps.append(("clf", estimator))
    return Pipeline(steps)


def selected_feature_names(pipe: Any, columns: Sequence[str]) -> List[str]:
    """Feature names that reach the final estimator."""
    return [str(n) for n in pipe[:-1].get_feature_names_out(np.asarray(columns, dtype=object))]


# --------------------------------------------------------------------------- #
# Evaluation of predictions (shared by sklearn and deep-learning models)
# --------------------------------------------------------------------------- #
def evaluate_predictions(name: str, test: pd.DataFrame, proba: np.ndarray,
                         classes: Sequence[str], cfg: Config,
                         extra_payload: Optional[Dict[str, Any]] = None,
                         write: bool = True) -> Dict[str, Any]:
    """Window-level, weld-level and defect-monitoring evaluation + files.

    ``test`` needs ``experiment_id, y_label, start_s, end_s, defect_onset_s``
    (``y_label`` = true label). ``proba`` columns follow ``classes``.
    Returns the payload that is also written to ``reports/<name>_metrics.json``.
    """
    classes = list(classes)
    proba = np.asarray(proba, dtype=float)
    t = test.reset_index(drop=True).copy()
    pred_idx = proba.argmax(axis=1)
    t["y_true"] = t["y_label"].to_numpy()
    t["y_pred"] = [classes[i] for i in pred_idx]
    t["confidence"] = proba.max(axis=1)
    for i, c in enumerate(classes):
        t[f"proba_{c}"] = proba[:, i]

    window = classification_metrics(t["y_true"], t["y_pred"], classes, proba)
    weld_df = aggregate_by_experiment(t, proba, classes, "y_true")
    weld_proba = weld_df[classes].to_numpy()
    weld = classification_metrics(weld_df["y_true"], weld_df["y_pred"], classes, weld_proba)

    payload: Dict[str, Any] = {
        "model": name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "is_synthetic": bool(t["is_synthetic"].all()) if "is_synthetic" in t else False,
        "window_level": window, "weld_level": weld,
        "weld_level_predictions": weld_df.to_dict(orient="records"),
        "n_test_welds": int(t["experiment_id"].nunique()),
        "n_test_groups": int(with_group_col(t)[GROUP_COL].nunique()),
        "notes": ["Window labels are inherited from the weld.",
                  "Weld-level metrics rest on very few test welds; wide uncertainty."],
    }
    figures: Dict[str, Any] = {}
    summary = [metrics_summary_row(name, "window", window),
               metrics_summary_row(name, "weld", weld)]
    if NORMAL_LABEL in classes and len(classes) > 1:
        i_norm = classes.index(NORMAL_LABEL)
        true_def = (t["y_true"] != NORMAL_LABEL).to_numpy()
        pred_def = (t["y_pred"] != NORMAL_LABEL).to_numpy()
        score = 1.0 - proba[:, i_norm]
        mon = binary_defect_metrics(true_def, pred_def, score)
        t["flag"] = pred_def
        t["is_normal"] = ~true_def
        lat = detection_latency(t, "flag")
        payload["defect_monitoring"] = mon
        payload["detection_latency"] = lat
        extra = {"fnr_not_normal": mon["fnr"], "fpr_not_normal": mon["fpr"],
                 "recall_not_normal": mon["recall"],
                 "precision_not_normal": mon["precision"], "f1_not_normal": mon["f1"],
                 "roc_auc_not_normal": mon["roc_auc"], "pr_auc_not_normal": mon["pr_auc"],
                 "detection_rate": lat.get("detection_rate"),
                 "median_latency_s": lat.get("median_latency_s"),
                 "normal_weld_false_alarm_rate": lat.get("normal_weld_false_alarm_rate"),
                 "n_test_welds": payload["n_test_welds"],
                 "n_test_groups": payload["n_test_groups"]}
        summary[0].update(extra)
        figures["roc_pr_not_normal"] = plot_roc_pr(true_def, score, "not-normal vs normal")
    payload["summary"] = summary
    if extra_payload:
        payload.update(extra_payload)

    if write:
        rd = cfg.paths.reports
        rd.mkdir(parents=True, exist_ok=True)
        cfg.paths.figures.mkdir(parents=True, exist_ok=True)
        figures["confusion_window"] = plot_confusion_matrix(
            np.array(window["confusion_matrix"]), classes, f"{name}: windows (test)")
        figures["confusion_weld"] = plot_confusion_matrix(
            np.array(weld["confusion_matrix"]), classes, f"{name}: welds (test)")
        for key, fig in figures.items():
            fig.savefig(cfg.paths.figures / f"{name}_{key}.png", dpi=130)
        keep = ["experiment_id", "window_index", "start_s", "end_s", "y_true", "y_pred",
                "confidence"] + [f"proba_{c}" for c in classes]
        t[[c for c in keep if c in t.columns]].to_csv(rd / f"{name}_test_predictions.csv", index=False)
        write_model_report(name, payload, rd, title=f"{name} - test evaluation",
                           is_synthetic=payload["is_synthetic"])
    return payload


# --------------------------------------------------------------------------- #
# Generic sklearn runner
# --------------------------------------------------------------------------- #
@dataclass
class SupervisedResult:
    name: str
    pipeline: Any
    classes: List[str]
    feature_columns: List[str]
    selected_features: List[str]
    split: SplitResult
    payload: Dict[str, Any]
    test_proba: np.ndarray
    best_params: Dict[str, Any] = field(default_factory=dict)
    tuned: bool = False
    model_path: Optional[Path] = None


def save_model_bundle(path: Path, bundle: Dict[str, Any]) -> Path:
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def run_supervised_sklearn(
        name: str, estimator: Any, cfg: Config, features: pd.DataFrame, *,
        param_grid: Optional[Dict[str, List[Any]]] = None, tune: bool = False,
        scale: bool = False, use_sample_weight: bool = False,
        scoring: str = "f1_macro", feature_groups: Optional[Sequence[str]] = None,
        save: bool = True, extra_payload: Optional[Dict[str, Any]] = None,
        post_fit: Optional[Callable[[Any, List[str], List[str]], Dict[str, Any]]] = None
) -> SupervisedResult:
    """Fit ``estimator`` inside a leakage-safe pipeline and evaluate it.

    Steps: assess -> eligible windows -> experiment-level split -> optional
    group-aware grid search on the TRAINING welds -> fit -> evaluate on the
    held-out TEST welds -> save reports and model bundle.

    ``post_fit(pipeline, selected_feature_names, class_names)`` may return extra payload
    entries (feature importances, OOB score, ...).
    """
    from sklearn.model_selection import GridSearchCV
    from sklearn.utils.class_weight import compute_sample_weight

    set_global_seed(cfg.split.seed)
    assessment = assess_dataset(features, cfg)
    write_assessment(assessment, cfg)
    table, classes = prepare_supervised_table(features, cfg, assessment)
    cols = feature_columns(table, feature_groups)
    if not cols:
        raise InsufficientDataError("no feature columns found")
    split = grouped_split(table, cfg)
    cls_to_int = {c: i for i, c in enumerate(classes)}
    X_tr, X_te = split.train[cols], split.test[cols]
    y_tr = split.train["y_label"].map(cls_to_int).to_numpy()
    fit_params: Dict[str, Any] = {}
    if use_sample_weight:
        fit_params["clf__sample_weight"] = compute_sample_weight("balanced", y_tr)

    pipe = build_pipeline(estimator, cfg, len(cols), scale=scale)
    best_params: Dict[str, Any] = {}
    tuned = False
    notes: List[str] = []
    if tune and param_grid:
        folds = make_group_cv(split.train, cfg)
        if folds is None:
            notes.append("hyper-parameter tuning skipped: too few training welds per class "
                         "for grouped cross-validation")
        else:
            gs = GridSearchCV(pipe, param_grid, scoring=scoring, cv=folds, refit=True,
                              n_jobs=1, error_score=np.nan)
            gs.fit(X_tr, y_tr, **fit_params)
            if np.isfinite(gs.best_score_):
                pipe, best_params, tuned = gs.best_estimator_, dict(gs.best_params_), True
                cv_path = cfg.paths.reports / f"{name}_tuning_cv.csv"
                cv_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(gs.cv_results_).drop(columns=["params"]).to_csv(cv_path, index=False)
                notes.append(f"tuned with {len(folds)}-fold group-wise CV on training welds "
                             f"(scoring={scoring}); best CV score {gs.best_score_:.3f}")
            else:
                notes.append("all tuning fits failed; using default hyper-parameters")
    if not tuned:
        pipe.fit(X_tr, y_tr, **fit_params)

    proba = pipe.predict_proba(X_te)
    model_classes = [classes[int(i)] for i in pipe.classes_]
    sel = selected_feature_names(pipe, cols)
    extra: Dict[str, Any] = {
        "dataset": {"n_train_windows": len(split.train), "n_test_windows": len(split.test),
                    "n_features_in": len(cols), "n_features_used": len(sel),
                    "classes": classes, "feature_groups": list(feature_groups) if feature_groups else "all"},
        "split": split.ids(),
        "hyperparameters": best_params or _estimator_params(pipe),
        "notes": notes + [EXPERIMENTAL_WARNING],
        "tuned": tuned,
    }
    if post_fit is not None:
        extra.update(post_fit(pipe, sel, model_classes))
    if extra_payload:
        extra.update(extra_payload)
    payload = evaluate_predictions(name, split.test, proba, model_classes, cfg, extra, write=save)

    path: Optional[Path] = None
    if save:
        path = save_model_bundle(cfg.paths.models / f"{name}.joblib", {
            "kind": "sklearn", "name": name, "pipeline": pipe, "classes": model_classes,
            "sample_rate_hz": float(table["sample_rate_hz"].iloc[0]),
            "feature_columns": cols, "selected_features": sel,
            "created_utc": payload["created_utc"], "is_synthetic": payload["is_synthetic"],
            "train_experiments": split.ids()["train"],
            "train_groups": split.group_ids()["train"],
            "test_experiments": split.ids()["test"], "config": cfg.to_dict(),
            "notice": EXPERIMENTAL_WARNING,
        })
        split_path = cfg.paths.reports / "split_manifest.json"
        save_json({"seed": split.seed, **split.ids()}, split_path)
    return SupervisedResult(name, pipe, model_classes, cols, sel, split, payload, proba,
                            best_params, tuned, path)


def _estimator_params(pipe: Any) -> Dict[str, Any]:
    try:
        return {k: v for k, v in pipe.named_steps["clf"].get_params().items()
                if isinstance(v, (int, float, str, bool, type(None)))}
    except Exception:
        return {}


def importance_table(names: Sequence[str], values: Sequence[float]) -> pd.DataFrame:
    df = pd.DataFrame({"feature": list(names), "importance": np.asarray(values, dtype=float)})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    df["group"] = df["feature"].map(_group_of)
    return df


def _group_of(col: str) -> str:
    from .feature_extraction import feature_group_of
    return feature_group_of(col)


def finite_or_none(v: float) -> Optional[float]:
    return float(v) if v is not None and math.isfinite(float(v)) else None
