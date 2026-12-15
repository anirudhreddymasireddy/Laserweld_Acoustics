"""Small helpers shared by all command-line entry points."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import yaml

from .config import Config


def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--root", default=None,
                    help="project root (default: this project; use synthetic_demo for the "
                         "synthetic test dataset)")
    ap.add_argument("--config", default=None, help="YAML/JSON file overriding defaults")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="SECTION.KEY=VALUE",
                    help="override one setting, e.g. --set segmentation.window_s=0.25 "
                         "(repeatable; the value is parsed as YAML)")
    return ap


def config_from_args(args: argparse.Namespace) -> Config:
    cfg = Config.from_file(args.config)
    if getattr(args, "root", None):
        cfg.paths.root = Path(args.root)
    for item in getattr(args, "overrides", []) or []:
        if "=" not in item:
            raise SystemExit(f"--set expects SECTION.KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        cfg.set(key.strip(), yaml.safe_load(value))
    cfg.validate()
    return cfg


def parse_with_config(description: str, argv: Optional[Sequence[str]] = None,
                      extra=None):
    """Build a parser with the common arguments; ``extra(ap)`` may add more."""
    ap = argparse.ArgumentParser(description=description)
    add_common_args(ap)
    if extra:
        extra(ap)
    args = ap.parse_args(argv)
    return args, config_from_args(args)
