"""Is a test set independent of a model's training data? (standard library only)

Groups look like ``EXP-201@500W`` (experiment at one laser power) or, when the power could not be
read, ``EXP-201``. Two groups overlap when they are equal, and also when either of them lacks the
power and the experiment parts are equal: an unknown power must never hide a possible overlap.
Plain recording IDs (no ``EXP``-style group) only overlap when equal.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence, Set


def _split(group: str):
    base, _, power = str(group).partition("@")
    return base, (power or None)


def overlapping(test_groups: Iterable[str], known_groups: Iterable[str]) -> Dict[str, List[str]]:
    """``{"exact": [...], "possible": [...]}``: test groups equal to a known group, and test groups
    that share the experiment with a known group while one of the two has no power."""
    known: Set[str] = set(map(str, known_groups))
    by_base: Dict[str, Set[str]] = {}
    for k in known:
        b, _ = _split(k)
        by_base.setdefault(b, set()).add(k)
    exact, possible = [], []
    for g in sorted(set(map(str, test_groups))):
        if g in known:
            exact.append(g)
            continue
        base, power = _split(g)
        partners = by_base.get(base, set())
        if any(power is None or _split(k)[1] is None for k in partners):
            possible.append(g)
    return {"exact": exact, "possible": possible}


def independence_report(test_groups: Sequence[str], bundles: Sequence[Dict[str, Any]]
                        ) -> Dict[str, Any]:
    """Overlap of the test groups with each model's training (and calibration) groups."""
    out: Dict[str, Any] = {}
    for b in bundles:
        train = b.get("train_groups")
        if train is None:
            out[b["name"]] = {"checked": False, "overlap": [], "possible_overlap": [],
                              "note": "model stores no training groups (trained with an older "
                                      "version); independence cannot be checked"}
            continue
        known = list(map(str, train)) + list(map(str, b.get("calibration_groups") or []))
        ov = overlapping(test_groups, known)
        notes = []
        if ov["exact"]:
            notes.append(f"{len(ov['exact'])} test group(s) were also used for training: "
                         f"{ov['exact']}")
        if ov["possible"]:
            notes.append(f"{len(ov['possible'])} test group(s) share an experiment number with "
                         f"the training data but the laser power is unknown on one side: "
                         f"{ov['possible']}")
        out[b["name"]] = {"checked": True, "overlap": ov["exact"],
                          "possible_overlap": ov["possible"],
                          "note": "; ".join(notes) or "no overlap with the training groups"}
    return out
