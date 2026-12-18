"""Inventory of a folder of recordings: what is in it, in what format?

Run it on the computer that holds the data. It only READS file names, sizes and the first
bytes of WAV headers; it changes nothing and uploads nothing. It needs only the Python
standard library (no ``pip install``).

    python -m src.inventory "C:\\path\\to\\data"            # Windows
    python -m src.inventory /path/to/data                  # macOS / Linux
    python -m src.inventory /path/to/data --peek           # also show the first lines of text files

The report is printed and saved as ``inventory_report.txt`` in the current folder. Read it
before sharing: it contains file and folder names (and, with ``--peek``, the first lines of
small text files).

It reports: file types and counts, total size, folder layout, example file names, and for
WAV files the sampling rate, channels, bit depth, format (PCM / float) and duration.
"""

from __future__ import annotations

import argparse
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

TEXT_EXTENSIONS = {".txt", ".csv", ".tsv", ".dat", ".log", ".json", ".xml", ".ini", ".asc"}
FORMAT_NAMES = {1: "PCM", 3: "IEEE float", 0xFFFE: "extensible (PCM or float)", 6: "A-law", 7: "mu-law"}


def read_wav_header(path: Path) -> Dict[str, Any]:
    """Parse a RIFF/WAVE header without decoding audio. Returns ``{"error": ...}`` on failure."""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
                return {"error": "not a RIFF/WAVE file"}
            fmt: Optional[Dict[str, Any]] = None
            data_bytes: Optional[int] = None
            while True:
                chunk = f.read(8)
                if len(chunk) < 8:
                    break
                cid, size = chunk[:4], struct.unpack("<I", chunk[4:])[0]
                if cid == b"fmt ":
                    body = f.read(size)
                    if len(body) < 16:
                        return {"error": "truncated fmt chunk"}
                    tag, ch, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
                    if tag == 0xFFFE and len(body) >= 26:
                        tag = struct.unpack("<H", body[24:26])[0]       # real format in the GUID
                    fmt = {"format": FORMAT_NAMES.get(tag, f"tag {tag}"), "channels": ch,
                           "sample_rate_hz": rate, "bits": bits}
                elif cid == b"data":
                    data_bytes = size
                    break
                else:
                    f.seek(size + (size & 1), 1)
                if size & 1 and cid == b"fmt ":
                    f.seek(1, 1)
            if fmt is None:
                return {"error": "no fmt chunk"}
            if data_bytes is not None and fmt["channels"] and fmt["bits"] and fmt["sample_rate_hz"]:
                frames = data_bytes // (fmt["channels"] * (fmt["bits"] // 8))
                fmt["duration_s"] = round(frames / fmt["sample_rate_hz"], 3)
            return fmt
    except OSError as exc:
        return {"error": str(exc)}


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def scan(root: Path) -> List[Path]:
    """All files below ``root`` (hidden files and folders skipped), sorted."""
    out = []
    for p in root.rglob("*"):
        try:
            rel = p.relative_to(root)
            if p.is_file() and not any(part.startswith(".") for part in rel.parts):
                out.append(p)
        except OSError:
            continue
    return sorted(out)


def evenly(items: Sequence[Any], n: int) -> List[Any]:
    """Up to ``n`` items spread across the sequence."""
    if len(items) <= n:
        return list(items)
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def build_report(root: Path, max_samples: int = 25, peek: bool = False,
                 max_headers: int = 40) -> str:
    files = scan(root)
    lines: List[str] = [f"Inventory of: {root}", f"files: {len(files)}", ""]
    if not files:
        return "\n".join(lines + ["No files found. Check the path."])

    by_ext: Dict[str, List[Path]] = defaultdict(list)
    for p in files:
        by_ext[p.suffix.lower() or "(no extension)"].append(p)
    total = 0
    sizes: Dict[str, int] = {}
    for ext, ps in by_ext.items():
        s = 0
        for p in ps:
            try:
                s += p.stat().st_size
            except OSError:
                pass
        sizes[ext] = s
        total += s
    lines += [f"total size: {human_size(total)}", "", "File types (extension: count, size):"]
    for ext, ps in sorted(by_ext.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"  {ext:16s} {len(ps):6d}  {human_size(sizes[ext])}")

    folders: Counter = Counter(str(p.parent.relative_to(root)) for p in files)
    lines += ["", f"Folders containing files ({len(folders)}; first 40):"]
    for folder, n in sorted(folders.items())[:40]:
        lines.append(f"  {folder if folder != '.' else '(top level)'}: {n} file(s)")

    lines += ["", f"Example file names (up to {max_samples}, spread over the whole set):"]
    for p in evenly(files, max_samples):
        lines.append(f"  {p.relative_to(root).as_posix()}")

    wavs = by_ext.get(".wav", [])
    if wavs:
        lines += ["", f"WAV headers (up to {max_headers} of {len(wavs)} files):"]
        rates: Counter = Counter()
        for p in evenly(wavs, max_headers):
            h = read_wav_header(p)
            if "error" in h:
                lines.append(f"  {p.relative_to(root).as_posix()}: ERROR {h['error']}")
                continue
            rates[(h["sample_rate_hz"], h["channels"], h["bits"], h["format"])] += 1
            lines.append(f"  {p.relative_to(root).as_posix()}: {h['sample_rate_hz']} Hz, "
                         f"{h['channels']} ch, {h['bits']} bit {h['format']}, "
                         f"{h.get('duration_s', '?')} s")
        lines += ["", "WAV settings seen (rate, channels, bits, format): count"]
        for k, v in rates.most_common():
            lines.append(f"  {k}: {v}")

    if peek:
        lines += ["", "First lines of small text files (--peek):"]
        shown = 0
        for p in files:
            if p.suffix.lower() in TEXT_EXTENSIONS and shown < 5:
                try:
                    if p.stat().st_size > 5_000_000:
                        continue
                    with open(p, "r", errors="replace") as f:
                        head = [next(f, "").rstrip()[:160] for _ in range(4)]
                    lines.append(f"  --- {p.relative_to(root).as_posix()}")
                    lines += [f"  {h}" for h in head if h]
                    shown += 1
                except OSError:
                    continue
        if shown == 0:
            lines.append("  (no small text files found)")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only inventory of a recordings folder")
    ap.add_argument("folder", help="folder that holds the recordings")
    ap.add_argument("--peek", action="store_true", help="show the first lines of small text files")
    ap.add_argument("--samples", type=int, default=25, help="number of example file names")
    ap.add_argument("--out", default="inventory_report.txt", help="report file to write")
    args = ap.parse_args(argv)
    root = Path(args.folder).expanduser()
    if not root.is_dir():
        print(f"ERROR: {root} is not a folder")
        return 1
    report = build_report(root.resolve(), args.samples, args.peek)
    print(report)
    Path(args.out).write_text(report + "\n", encoding="utf-8")
    print(f"\nsaved: {Path(args.out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
