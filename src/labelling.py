"""Draft ``metadata.csv`` from file and folder names, using explicit, reviewable rules.

Why
---
With dozens of recordings, typing every row by hand invites mistakes. If the recordings
are named or filed by condition (``500W_out_of_focus_03.wav`` or ``400W/overline/run2.wav``),
the label and the laser power can be read from the names. The result is only a **draft**:

* ``data/metadata_draft.csv``  proposed metadata. It never replaces ``metadata.csv``.
* ``data/label_review.csv``    every file the rules could not settle, with the reason.

Nothing is guessed. A file with no keyword, with keywords that point to different labels,
or with conflicting power values keeps an EMPTY field and appears in the review list.

What a label from a name means
------------------------------
The label records the condition the experimenter set (for example a deliberate focus offset).
It is a *process-condition* label from the experiment record, not the result of post-weld
inspection. A model trained on it learns to recognise the condition; whether that weld is
physically defective is a separate question that needs inspection. ``label_source`` in the
draft says so. Check the draft against the experiment log before using it.

Pure-Python core
----------------
Parsing (``LabelRules``, ``parse_path``, ``find_recordings``, ``parse_directory``) needs only the
standard library. pandas and soundfile are imported inside ``draft_metadata``.

CLI
---
python -m src.labelling data/raw --out data [--rules configs/label_rules.yaml]
python main.py label-draft [--rules configs/label_rules.yaml]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

AUDIO_EXTENSIONS = {".wav", ".flac", ".aif", ".aiff", ".ogg"}
DEFAULT_LABEL_SOURCE = ("experiment record: condition parsed from file/folder name "
                        "(process condition, not an inspection result; verify)")


def _default_keywords() -> Dict[str, List[str]]:
    # Keywords are compared after lower-casing and removing everything but letters, so
    # "Out-Of-Focus", "out_of_focus" and "OutOfFocus" all become "outoffocus".
    return {
        "normal": ["normal", "good", "ok", "success", "successful"],
        "out_of_focus": ["defocus", "defocused", "outoffocus", "unfocused"],
        "overline": ["overline"],
    }


def _squash(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


@dataclass
class LabelRules:
    """How to read the condition, laser power and focus offset from a path.

    ``keywords``: label -> keywords. A keyword matches a whole word (or 2-3 adjacent words
    joined) of one path part, never a fragment: ``ok`` does not match ``book``.
    ``power_patterns`` / ``focus_patterns``: regular expressions with ONE capture group.
    Focus is read as a magnitude (no sign): ``-`` is also a common separator in names.
    """

    keywords: Dict[str, List[str]] = field(default_factory=_default_keywords)
    power_patterns: List[str] = field(default_factory=lambda: [
        r"(?<![0-9.])(\d{2,4})\s*[wW](?![A-Za-z])",        # 500W, 500 w, 500W_
        r"(?<![A-Za-z0-9])[pP](\d{2,4})(?![0-9A-Za-z])",   # P500
        # number right after the condition word: "success_250_003", "fail_300_006"
        r"(?i)(?:success(?:ful)?|fail(?:ed|ure)?)[-_ ]([1-9]\d{1,3})(?![0-9])",
        r"(?i)(?<![0-9])([1-9]\d{1,3})[-_ ]?power(?![a-z])",     # 350-power, 350power
    ])
    focus_patterns: List[str] = field(default_factory=lambda: [
        r"(?<![0-9.])(\d+(?:\.\d+)?)\s*mm(?![A-Za-z])",   # 2mm, 0.5mm
    ])
    power_range_w: Tuple[float, float] = (50.0, 6000.0)
    focus_range_mm: Tuple[float, float] = (0.0, 50.0)
    label_source: str = DEFAULT_LABEL_SOURCE
    # Words that say "this weld failed" without naming the type. They are not labels: they
    # only catch contradictions (a 'fail' path that also says 'successful') and files filed
    # under 'fail' with no failure type.
    failure_markers: List[str] = field(default_factory=lambda: ["fail", "failed", "failure"])
    # Experiment ID read from the path (one capture group). All recordings of one experiment
    # form ONE group that is never split between training and test data.
    group_patterns: List[str] = field(
        default_factory=lambda: [r"(?i)(EXP(?:ID)?[-_ ]?\d+)"])    # EXP-201, ExpID009, exp_7
    # The same experiment number can be repeated at several laser powers (EXP-201 at 300, 400
    # and 500 W). Each power is a separate series, so by default the group is "EXP-201@500W".
    group_include_power: bool = True
    # Per-file amplitude factor written into the file name by the export, e.g. "..._(9.09081).wav"
    # (one capture group, searched in the file name only). Stored as ``amplitude_scale``; it is
    # only APPLIED when ``load.amplitude_scale = "from_metadata"``.
    scale_patterns: List[str] = field(default_factory=lambda: [
        r"\(\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*\)\s*$"])

    def __post_init__(self) -> None:
        self.validate()

    def marker_lookup(self) -> Dict[str, str]:
        return {_squash(m): "failure" for m in self.failure_markers}

    def lookup(self) -> Dict[str, str]:
        """Squashed keyword -> label."""
        out: Dict[str, str] = {}
        for label, kws in self.keywords.items():
            for kw in kws:
                out[_squash(kw)] = label
        return out

    def validate(self) -> None:
        seen: Dict[str, str] = {}
        for label, kws in self.keywords.items():
            if not isinstance(kws, (list, tuple)) or not kws:
                raise ValueError(f"keywords for label {label!r} must be a non-empty list")
            for kw in kws:
                key = _squash(str(kw))
                if not key:
                    raise ValueError(f"keyword {kw!r} for label {label!r} has no letters")
                if key in seen and seen[key] != label:
                    raise ValueError(f"keyword {kw!r} maps to both {seen[key]!r} and {label!r}")
                seen[key] = label
        keys = {_squash(k) for kws in self.keywords.values() for k in kws}
        for m in self.failure_markers:
            if not _squash(m):
                raise ValueError(f"failure marker {m!r} has no letters")
            if _squash(m) in keys:
                raise ValueError(f"failure marker {m!r} is also a label keyword")
        for pat in [*self.power_patterns, *self.focus_patterns, *self.group_patterns,
                    *self.scale_patterns]:
            if re.compile(pat).groups != 1:
                raise ValueError(f"pattern {pat!r} must have exactly one capture group")
        for name in ("power_range_w", "focus_range_mm"):
            lo, hi = getattr(self, name)
            if not lo < hi:
                raise ValueError(f"{name} must be (low, high) with low < high")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LabelRules":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise KeyError(f"unknown label-rule key(s) {unknown}; allowed: {sorted(known)}")
        kw = dict(data)
        for k in ("power_range_w", "focus_range_mm"):
            if k in kw:
                kw[k] = tuple(float(v) for v in kw[k])
        return cls(**kw)

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "LabelRules":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"label rules file not found: {p}")
        if p.suffix.lower() == ".json":
            data = json.loads(p.read_text())
        else:
            import yaml
            data = yaml.safe_load(p.read_text()) or {}
        return cls.from_dict(data)


@dataclass
class FileParse:
    rel_path: str                      # path relative to the recordings folder (posix style)
    experiment_id: str
    labels: List[str]
    matched_keywords: List[str]
    power_w: Optional[float]
    focus_mm: Optional[float]
    group_id: Optional[str]
    amplitude_scale: Optional[float]
    status: str                        # "ok" | "no_label" | "label_conflict"
    problems: List[str] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return bool(self.problems)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def short_id(stem: str) -> str:
    """Readable recording ID. Some exporters repeat the base name (``A_007A_007_<date>_...``);
    the repeated part and everything after it is dropped. Names without such a repeat are
    returned unchanged."""
    for n in range(8, len(stem) // 2 + 1):
        if stem[:n] == stem[n:2 * n]:
            return stem[:n]
    return stem


def _normalise_group(text: str) -> str:
    m = re.fullmatch(r"(?i)exp(?:id)?[-_ ]?(\d+)", text.strip())
    if m:
        return f"EXP-{int(m.group(1))}"                 # ExpID009 and EXP-9 are the same id
    return re.sub(r"[-_ ]+", "-", text.strip()).upper()


def keyword_hits(part: str, lookup: Dict[str, str]) -> List[Tuple[str, str]]:
    """(label, keyword) for every keyword found in one path part."""
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", part)]
    hits: List[Tuple[str, str]] = []
    for i in range(len(words)):
        for n in (1, 2, 3):
            if i + n > len(words):
                break
            cand = "".join(words[i:i + n])
            if cand in lookup:
                hits.append((lookup[cand], cand))
    return hits


def _strings(parts: Sequence[str], patterns: Sequence[str]) -> List[str]:
    out: List[str] = []
    for part in parts:
        for pat in patterns:
            out += [m.group(1) for m in re.finditer(pat, part)]
    return out


def _numbers(parts: Sequence[str], patterns: Sequence[str]) -> List[float]:
    vals: List[float] = []
    for part in parts:
        for pat in patterns:
            for m in re.finditer(pat, part):
                try:
                    vals.append(float(m.group(1)))
                except ValueError:
                    continue
    return vals


def _split_range(values: Sequence[float], lo: float, hi: float
                 ) -> Tuple[List[float], List[float]]:
    inside = sorted({round(v, 3) for v in values if lo <= v <= hi})
    outside = sorted({round(v, 3) for v in values if not lo <= v <= hi})
    return inside, outside


def parse_path(rel_path: str, rules: LabelRules) -> FileParse:
    """Read condition, power and focus offset from the folders and the file name."""
    rel = PurePosixPath(str(rel_path).replace("\\", "/"))
    parts = list(rel.parts[:-1]) + [rel.stem]
    problems: List[str] = []

    hits = [h for p in parts for h in keyword_hits(p, rules.lookup())]
    labels = list(dict.fromkeys(label for label, _ in hits))
    kws = list(dict.fromkeys(kw for _, kw in hits))
    if not labels:
        status = "no_label"
        problems.append("no condition keyword found in file or folder names")
    elif len(labels) > 1:
        status = "label_conflict"
        problems.append(f"conflicting keywords {kws} point to labels {labels}; label left empty")
        labels = []
    else:
        status = "ok"

    marker_lookup = rules.marker_lookup()
    marked_fail = any(keyword_hits(part, marker_lookup) for part in parts)
    if marked_fail and labels == ["normal"]:
        status = "label_conflict"
        problems.append("path contains a failure marker (e.g. 'fail') and a normal keyword; "
                        "label left empty")
        labels = []
    elif marked_fail and not labels and status == "no_label":
        problems[:] = ["marked as a failure, but no failure type keyword found "
                       "(add the type to the folder or file name, or to the rules)"]

    groups = sorted({_normalise_group(g) for g in _strings(parts, rules.group_patterns)})
    group: Optional[str] = None
    if len(groups) == 1:
        group = groups[0]
    elif len(groups) > 1:
        problems.append(f"conflicting experiment ids {groups}; group left empty "
                        "(each recording becomes its own group)")
    elif rules.group_patterns:
        problems.append("no experiment id found: this recording is treated as its own group "
                        "(recordings of one experiment would then be split apart)")

    lo, hi = rules.power_range_w
    inside, outside = _split_range(_numbers(parts, rules.power_patterns), lo, hi)
    power: Optional[float] = None
    if outside:
        problems.append(f"power value(s) {outside} W outside {lo:g}-{hi:g} W: ignored")
    if len(inside) == 1:
        power = inside[0]
    elif len(inside) > 1:
        problems.append(f"conflicting power values {inside} W; left empty")
    elif not outside:
        problems.append("laser power not found in file or folder names")

    flo, fhi = rules.focus_range_mm
    f_in, f_out = _split_range(_numbers(parts, rules.focus_patterns), flo, fhi)
    focus: Optional[float] = None
    if f_out:
        problems.append(f"focus value(s) {f_out} mm outside {flo:g}-{fhi:g} mm: ignored")
    if len(f_in) == 1:
        focus = f_in[0]
    elif len(f_in) > 1:
        problems.append(f"conflicting focus values {f_in} mm; left empty")

    scales = sorted({float(v) for v in _strings([rel.stem], rules.scale_patterns)})
    scale: Optional[float] = scales[0] if len(scales) == 1 and scales[0] > 0 else None
    if group is not None and rules.group_include_power and power is not None:
        group = f"{group}@{power:g}W"
    return FileParse(rel_path=str(rel), experiment_id=short_id(rel.stem), labels=labels,
                     matched_keywords=kws, power_w=power, focus_mm=focus, group_id=group,
                     amplitude_scale=scale, status=status, problems=problems)


def find_recordings(directory: Union[str, Path]) -> List[str]:
    """Audio files below ``directory`` (recursive), as sorted relative posix paths.
    Hidden files and folders (leading dot) are skipped."""
    d = Path(directory)
    if not d.exists():
        return []
    out: List[str] = []
    for p in d.rglob("*"):
        rel = p.relative_to(d)
        if (p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
                and not any(part.startswith(".") for part in rel.parts)):
            out.append(rel.as_posix())
    return sorted(out)


def parse_directory(directory: Union[str, Path], rules: LabelRules) -> List[FileParse]:
    """Parse every recording; make ``experiment_id`` unique."""
    parses = [parse_path(r, rules) for r in find_recordings(directory)]
    for transform in (
            lambda fp: "__".join(PurePosixPath(fp.rel_path).with_suffix("").parts),
            lambda fp: fp.rel_path.replace("/", "__").replace(".", "_")):
        counts = Counter(fp.experiment_id for fp in parses)
        dup = {k for k, v in counts.items() if v > 1}
        if not dup:
            break
        for fp in parses:
            if fp.experiment_id in dup:
                fp.experiment_id = transform(fp)
    return parses


# --------------------------------------------------------------------------- #
# Draft tables (pandas / soundfile are imported lazily)
# --------------------------------------------------------------------------- #
def draft_metadata(directory: Union[str, Path], rules: Optional[LabelRules] = None
                   ) -> Tuple[Any, Any]:
    """Return ``(metadata_draft, review)`` as DataFrames.

    The sampling rate is read from each file header; unreadable files are listed in the
    review table instead of being dropped.
    """
    import pandas as pd
    import soundfile as sf
    from .data_loader import OPTIONAL_METADATA_COLUMNS, REQUIRED_METADATA_COLUMNS

    rules = rules or LabelRules()
    cols = REQUIRED_METADATA_COLUMNS + OPTIONAL_METADATA_COLUMNS
    base = Path(directory)
    rows: List[Dict[str, Any]] = []
    review: List[Dict[str, Any]] = []
    for fp in parse_directory(base, rules):
        sr: Optional[float] = None
        try:
            sr = float(sf.info(str(base / fp.rel_path)).samplerate)
        except Exception as exc:                      # reported, never silently dropped
            fp.problems.append(f"audio file not readable: {exc}")
        row: Dict[str, Any] = {c: None for c in cols}
        row.update({
            "experiment_id": fp.experiment_id,
            "filename": fp.rel_path,
            "group_id": fp.group_id or "",
            "labels": ";".join(fp.labels),
            "label_source": (f"{rules.label_source} ['{fp.matched_keywords[0]}']"
                             if fp.labels else ""),
            "laser_power_w": fp.power_w,
            "amplitude_scale": fp.amplitude_scale,
            "focus_position_mm": fp.focus_mm,
            "sample_rate_hz": sr,
            "is_synthetic": False,
            "notes": ("DRAFT - " + ("; ".join(fp.problems) if fp.problems
                                    else "parsed from names; verify against the experiment log")),
        })
        rows.append(row)
        if fp.problems:
            review.append({"experiment_id": fp.experiment_id, "filename": fp.rel_path,
                           "status": fp.status, "problems": "; ".join(fp.problems)})
    meta = pd.DataFrame(rows, columns=cols)
    rev = pd.DataFrame(review, columns=["experiment_id", "filename", "status", "problems"])
    return meta, rev


def _group_series(meta: Any) -> Any:
    g = meta["group_id"].fillna("").astype(str) if "group_id" in meta else None
    if g is None:
        return meta["experiment_id"].astype(str)
    return g.where(g != "", meta["experiment_id"].astype(str))


def class_power_table(meta: Any, width_w: float = 10.0, unit: str = "recording") -> Any:
    """Count per label and laser-power bin (a quick look at confounding).

    ``unit="recording"`` counts files; ``unit="group"`` counts independent groups
    (experiments), which is what limits training and testing."""
    import pandas as pd
    lab = meta["labels"].fillna("").astype(str).replace("", "unlabelled")
    p = pd.to_numeric(meta["laser_power_w"], errors="coerce")
    binned = ((p / width_w).round() * width_w).map(
        lambda v: f"{int(v)} W" if pd.notna(v) else "unknown")
    if unit == "group":
        return pd.crosstab(lab, binned, values=_group_series(meta),
                           aggfunc="nunique").fillna(0).astype(int)
    return pd.crosstab(lab, binned)


def summary_text(meta: Any, review: Any) -> str:
    lines = [f"{len(meta)} recording(s) found; {len(review)} need review.", ""]
    lines += ["Recordings per label and laser power:", class_power_table(meta).to_string(), "",
              "INDEPENDENT GROUPS (experiments) per label and laser power; this is what limits "
              "training and testing, because a group is never split:",
              class_power_table(meta, unit="group").to_string(), ""]
    if len(review):
        lines += ["Needs review (see label_review.csv):"]
        for _, r in review.head(15).iterrows():
            lines.append(f"  {r['filename']}: {r['problems']}")
        if len(review) > 15:
            lines.append(f"  ... and {len(review) - 15} more")
    if "amplitude_scale" in meta and meta["amplitude_scale"].notna().any():
        import pandas as pd
        s = pd.to_numeric(meta["amplitude_scale"], errors="coerce")
        med = float(s.median())
        lines += [f"Amplitude factor in file names: {int(s.notna().sum())} of {len(meta)} files, "
                  f"min {s.min():.4g}, median {med:.4g}, max {s.max():.4g}. It is stored as "
                  "amplitude_scale and only applied with load.amplitude_scale=from_metadata."]
        quiet = meta[s < med / 100]
        if len(quiet):
            lines += [f"{len(quiet)} file(s) have a factor below 1/100 of the median, i.e. were "
                      "recorded much more quietly than the rest. Listen to them: they may contain "
                      "no weld or come from a different gain setting:"]
            lines += [f"  {f}" for f in quiet["filename"].head(10)]
            if len(quiet) > 10:
                lines.append(f"  ... and {len(quiet) - 10} more")
        lines.append("")
    lines += ["", "This is a DRAFT. Compare it with the experiment log, fix the review list, then "
                  "save it as data/metadata.csv."]
    return "\n".join(lines)


def write_draft(directory: Union[str, Path], out_dir: Union[str, Path],
                rules: Optional[LabelRules] = None) -> Dict[str, Any]:
    """Write ``metadata_draft.csv`` and ``label_review.csv`` into ``out_dir``.
    ``metadata.csv`` is never touched."""
    meta, review = draft_metadata(directory, rules)
    if len(meta) == 0:
        raise FileNotFoundError(f"no audio files found under {directory}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    draft, rev = out / "metadata_draft.csv", out / "label_review.csv"
    meta.to_csv(draft, index=False)
    review.to_csv(rev, index=False)
    return {"draft": draft, "review": rev, "n_files": int(len(meta)),
            "n_review": int(len(review)), "table": class_power_table(meta),
            "summary": summary_text(meta, review)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Draft metadata.csv from file/folder names")
    ap.add_argument("directory", help="folder with the recordings (searched recursively)")
    ap.add_argument("--out", default="data", help="where to write the draft files")
    ap.add_argument("--rules", default=None, help="YAML/JSON label rules")
    args = ap.parse_args(argv)
    rules = LabelRules.from_file(args.rules) if args.rules else LabelRules()
    res = write_draft(args.directory, args.out, rules)
    print(res["summary"])
    print(f"\nwritten: {res['draft']}\n         {res['review']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
