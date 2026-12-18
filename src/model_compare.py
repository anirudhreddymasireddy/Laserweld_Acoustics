"""Compare model verdicts with the true condition, and rank models honestly.

Standard library only.

* ``compare_verdicts``: one recording, true condition known -> right / wrong per model.
* ``wilson_interval``: 95 % interval for a proportion such as "6 of 7 recordings correct".
* ``rank_models``: order models by recording-level results and say whether the test set is large
  enough to tell the best one from the next (non-overlapping intervals) or not.

With few test recordings the intervals are wide: 7 of 7 correct still allows a true accuracy of
about 65 %. A ranking is only a statement about THIS test set unless the intervals separate.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

UNUSUAL = "acoustically unusual (unconfirmed)"


def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for k successes out of n (``(nan, nan)`` when n == 0)."""
    if n <= 0:
        return float("nan"), float("nan")
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def compare_verdicts(verdicts: Sequence[Dict[str, Any]], true_label: str,
                     normal: str = "normal") -> List[Dict[str, Any]]:
    """Right / wrong per model for one recording whose true condition is ``true_label``.

    Classifier: right when its verdict equals the true condition; ``agreement`` is the share of
    windows that voted for the true condition. A classifier that was not trained on the true
    condition cannot be right (``known_label`` False).
    Anomaly model: right when it calls a non-normal recording unusual, or a normal one normal;
    ``agreement`` is not defined for it.
    """
    rows: List[Dict[str, Any]] = []
    for v in verdicts:
        if v.get("kind") == "classifier":
            classes = list(v.get("mean_probabilities", {}))
            rows.append({
                "model": v["model"], "kind": "classifier", "prediction": v["verdict"],
                "true_label": true_label, "correct": v["verdict"] == true_label,
                "known_label": true_label in classes,
                "agreement": float(v.get("window_votes", {}).get(true_label, 0.0)),
                "probability_of_true_label": float(
                    v.get("mean_probabilities", {}).get(true_label, 0.0))})
        elif v.get("kind") == "anomaly":
            unusual = v["verdict"] == UNUSUAL
            rows.append({
                "model": v["model"], "kind": "anomaly", "prediction": v["verdict"],
                "true_label": true_label, "correct": unusual == (true_label != normal),
                "known_label": True, "agreement": None, "probability_of_true_label": None})
    return rows


def rank_models(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Rank models.

    ``results``: one dict per model with ``model``, ``n_recordings``, ``n_correct`` and optionally
    ``balanced_accuracy``, ``window_accuracy``, ``recall_not_normal``, ``fpr_not_normal``.
    Returns ``{"table": [...], "conclusion": str}``. Sorted by recording accuracy, then balanced
    accuracy, then window accuracy.
    """
    table: List[Dict[str, Any]] = []
    for r in results:
        n, k = int(r.get("n_recordings", 0)), int(r.get("n_correct", 0))
        lo, hi = wilson_interval(k, n)
        table.append({**r, "recording_accuracy": (k / n) if n else float("nan"),
                      "ci95_low": lo, "ci95_high": hi})

    def key(r: Dict[str, Any]):
        def val(x: Optional[float]) -> float:
            return -1.0 if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)
        return (-val(r["recording_accuracy"]), -val(r.get("balanced_accuracy")),
                -val(r.get("window_accuracy")))

    table.sort(key=key)
    for i, r in enumerate(table, 1):
        r["rank"] = i
    usable = [r for r in table if r["n_recordings"] > 0]
    if not usable:
        return {"table": table, "conclusion": "no labelled test recordings: nothing to compare"}
    best = usable[0]
    msg = (f"Best on this test set: {best['model']} ({best['n_correct']}/{best['n_recordings']} "
           f"recordings, 95 % interval {best['ci95_low']:.0%}-{best['ci95_high']:.0%}).")
    if len(usable) > 1:
        second = usable[1]
        if best["ci95_low"] > second["ci95_high"]:
            msg += f" It is clearly better than {second['model']} (the intervals do not overlap)."
        else:
            msg += (f" Its interval overlaps that of {second['model']} "
                    f"({second['n_correct']}/{second['n_recordings']}), so this test set is too small "
                    "to say which of them is better.")
    if best["n_recordings"] < 20:
        msg += (f" With only {best['n_recordings']} test recording(s) every estimate is very "
                "uncertain.")
    return {"table": table, "conclusion": msg}
